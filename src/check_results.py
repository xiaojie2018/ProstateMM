"""Check public aggregates or rebuild point estimates and intervals from controlled data."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def rows(filename):
    with (DATA / filename).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def compare(a, b, tol=0.00005001):
    np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=tol)


def public():
    grade = rows("grade_counts.csv")
    perf = rows("table2.csv")
    for s in range(0, 12, 4):
        group = grade[s : s + 4]
        cm = np.array(
            [[int(row["pred_" + name]) for name in ["GG1", "GG2", "GG3", "GG45"]] for row in group]
        )
        t = cm.sum(axis=1)
        p = cm.sum(axis=0)
        assert list(t) == [8, 23, 18, 30]
        loss = (np.arange(4)[:, None] - np.arange(4)) ** 2
        qwk = 1 - (loss * cm).sum() * cm.sum() / (loss * np.outer(t, p)).sum()
        compare(qwk, group[0]["overall_QWK"])
        if s == 8:
            z = np.column_stack([cm.diagonal() / p, cm.diagonal() / t, 2 * cm.diagonal() / (p + t)])
            compare(
                np.vstack([z, z.mean(0)]),
                [[x[k] for k in ("precision", "recall", "F1")] for x in perf],
            )
        print(group[0]["model"], f"QWK={qwk:.4f}", cm.trace(), "/79")
    roc = rows("figure5_roc.csv")
    for r in rows("table3.csv"):
        pts = np.array([[q["FPR"], q["TPR"]] for q in roc if q["panel_key"] == r["panel"]], float)
        assert 2 <= len(pts) <= 69 and (np.diff(pts, axis=0) >= 0).all()
        compare(pts[[0, -1]], [[0, 0], [1, 1]])
        fpr, tpr = pts.T
        compare(np.trapz(tpr, fpr), r["AUROC"])
        tp = tpr[1:] * 8
        compare((np.diff(tpr) * tp / (tp + fpr[1:] * 60)).sum(), r["AP"])
        if r["panel"] == "F":
            m = json.loads((DATA / "figure5_top20.json").read_text())
            (j,) = np.flatnonzero(np.isclose(tp + 60 * fpr[1:], 20))
            compare(
                [tp[j], 8 - tp[j], 60 * fpr[j + 1], 60 - 60 * fpr[j + 1]],
                [m[k] for k in ("TP", "FN", "FP", "TN")],
            )
    print("Table 2, all six ROC curves, average precision and Figure 5B verified")


def rna(directory, patients):
    genes = json.loads((directory / "background.json").read_text())
    assert len(genes) == len(set(genes)) == 19939
    with np.load(directory / "expression.npz") as f:
        x = f["log2_tpm"]
    scores = ssgsea(x, genes)
    compare(scores, [q["arne"] for q in patients if q["bcr"] in [0, 1]], 1e-8)
    print("AR and NE enrichment verified for all 337 patients")


def ssgsea(x, genes):
    ix = np.array([genes.index(g["matrix_symbol"]) for g in rows("tableS1.csv")]).reshape(2, 10)
    scores = []
    for row in x:
        ranks = rankdata(row, method="average").astype(int)
        n = len(row)
        pos = np.empty(n, int)
        pos[np.argsort(-ranks, kind="stable")] = np.arange(n)
        s = []
        for jj in ix:
            w = ranks[jj] ** 0.25
            v = n - pos[jj]
            s.append(w @ v / w.sum() - (n * (n + 1) / 2 - v.sum()) / (n - len(jj)))
        scores.append(s)
    return np.array(scores)


def bootstrap(y, p, seed):
    # Resample patients separately by outcome and preserve tied thresholds.
    rng = np.random.default_rng(seed)
    m = int(sum(y))
    n = len(y) - m
    weights = np.empty((50000, len(y)), dtype=np.int16)
    for label, size in [(1, m), (0, n)]:
        weights[:, y == label] = rng.multinomial(size, np.full(size, 1 / size), size=len(weights))
    idx = np.argsort(-p, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(p[idx])), len(y) - 1]
    simulations = []
    for w in np.array_split(weights, 55):
        tp = (w[:, idx] * y[idx]).cumsum(axis=1)[:, ends]
        fp = w[:, idx].cumsum(axis=1)[:, ends] - tp
        dt = np.diff(tp, axis=1, prepend=0)
        df = np.diff(fp, axis=1, prepend=0)
        auc = (dt * (n - fp + df * 0.5)).sum(1) / (m * n)
        ap = (dt * tp / np.maximum(1, fp + tp)).sum(1) / m
        brier = w @ ((p - y) ** 2) / len(y)
        simulations.append(np.c_[auc, ap, brier, 1 - brier / (m * n / len(y) ** 2)])
    return np.percentile(np.vstack(simulations), [2.5, 97.5], axis=0)


def controlled(directory, ci):
    from analysis import appendix_b5

    appendix_b5(directory)
    print("Figure B5 verified with the Table 4 model")
    patients = json.loads((directory / "patients.json").read_text())
    assert len(patients) == 395
    for split, sizes in [
        ("fit", ([30, 96, 71, 119], [236, 33])),
        ("evaluation", ([8, 23, 18, 30], [60, 8])),
    ]:
        bucket = [v for v in patients if v["split"] == split]
        for field, expected in zip(["gg", "bcr"], sizes):
            assert list(np.bincount([q[field] for q in bucket if q[field] >= 0])) == expected
    if (directory / "expression.npz").is_file():
        rna(directory, patients)
    metrics = ["AUROC", "AP", "Brier", "BSS"]
    roc = rows("figure5_roc.csv")
    for row in rows("table3.csv") + rows("table4.csv"):
        site, k = row["cohort"], row["panel"]
        if site == "TCGA":
            with np.load(directory / "bcr_eval.npz") as r:
                y, p = r["y"], r[k]
                if k == "D":
                    y, p = y[r["d_order"]], p[r["d_order"]]
            if k == "F":
                offset = json.loads((ROOT / "models/bcr/F_offset.json").read_text())["offset"]
                p = np.clip(p + offset, 0, 1)
            f, t, _ = roc_curve(y, p, drop_intermediate=False)
            compare(np.c_[f, t], [[q["FPR"], q["TPR"]] for q in roc if q["panel_key"] == k], 1e-12)
        else:
            with np.load(directory / (site + ".npz")) as r:
                ok = r["y"] >= 0
                y, p = r["y"][ok], r["probability"][ok]
        assert len(y) == int(row["n"]) and int(y.sum()) == int(row["events"])
        brier = np.mean((y - p) ** 2)
        estimate = [
            roc_auc_score(y, p),
            average_precision_score(y, p),
            brier,
            1 - brier / np.var(y),
        ]
        for name, value in zip(metrics, estimate):
            if name in row:
                compare(value, row[name])
        if ci:
            seed = (
                20261205
                if k != "D"
                else {"Cambridge": 20261318, "Stockholm": 20261218, "TCGA": 20261418}[site]
            )
            interval = bootstrap(y, p, seed)
            for j, name in enumerate(metrics):
                if name + "_lo" in row:
                    compare(interval[:, j], [row[name + "_lo"], row[name + "_hi"]])
        print(site, k, "verified", "including 50,000 stratified bootstrap draws" if ci else "")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--ci", action="store_true")
    args = parser.parse_args()
    if args.ci and not args.inputs:
        parser.error("Confidence limits require --inputs")
    with threadpool_limits(limits=1):
        public()
        if args.inputs:
            controlled(args.inputs, args.ci)
