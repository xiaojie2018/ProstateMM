"""Rebuild performance tables and figures from group counts or model output."""

import csv
import shutil
import hashlib
import json
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from check_results import DATA, ROOT, bootstrap, compare, rows
from analysis import obj
from engine import save


def split_check(records):
    # Only cohort totals, joint cell counts are not released.
    numeric = []
    for k in ("fit", "evaluation"):
        subset = [r for r in records if r["split"] == k]
        numeric.append(
            [
                len(subset),
                sum(len(r["slides"]) for r in subset),
                *np.bincount([r["gg"] for r in subset], minlength=4).tolist(),
                *np.bincount([r["bcr"] for r in subset if r["bcr"] >= 0], minlength=2).tolist(),
            ]
        )
    return hashlib.sha256(json.dumps(numeric, separators=(",", ":")).encode()).hexdigest()


def integrity():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    print("Release checksums verified")


def write(out, name, records):
    with (out / name).open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def metrics(y, p, seed):
    assert p.shape == y.shape and ((p >= 0) & (p <= 1)).all()
    brier = float(np.mean((p - y) ** 2))
    estimate = dict(
        AUROC=roc_auc_score(y, p),
        AP=average_precision_score(y, p),
        Brier=brier,
        BSS=1 - brier / np.var(y),
    )
    ci = bootstrap(y, p, seed)
    result = dict(n=len(y), events=int(y.sum()))
    for j, (k, v) in enumerate(estimate.items()):
        result.update({k: v, k + "_lo": ci[0, j], k + "_hi": ci[1, j]})
    return result


def summaries(out):
    result = []
    for r in rows("error_sums.csv"):
        n, m = int(r["n"]), int(r["events"])
        b = float(r["sum_squared_error"]) / n
        skill = 1 - b / (m * (n - m) / n**2)
        if r["panel"] != "F_raw":
            row = next(
                a
                for a in rows("table3.csv") + rows("table4.csv")
                if (a["cohort"], a["panel"]) == (r["cohort"], r["panel"])
            )
            compare([n, m, b], [row["n"], row["events"], row["Brier"]])
            if "BSS" in row:
                compare(skill, row["BSS"])
        else:
            compare([b, skill], [0.2245, -1.1631])
        result.append(dict(**r, Brier=b, BSS=skill))
    write(out, "probability_metrics.csv", result)


def table1(records):
    report = []
    for key, name, tags, order in (
        ("gg", "ISUP", range(4), "GG1/GG2/GG3/GG4-5"),
        ("bcr", "Recorded BCR", [1, 0], "YES/NO"),
    ):
        counts = [
            [sum(r["split"] == s and r[key] == i for r in records) for i in tags]
            for s in ("fit", "evaluation")
        ]
        a, b = map(sum, counts)
        report.append(
            dict(
                task=name,
                total=a + b,
                train=a,
                validation=b,
                train_counts="/".join(map(str, counts[0])),
                validation_counts="/".join(map(str, counts[1])),
                order=order,
            )
        )
    return report


def grading(out, matrices):
    import plots

    scores = []
    for k, cm in zip(
        ("Histology", "Histology + age + pT", "Histology + age + pT + pN"), matrices, strict=True
    ):
        n = cm.sum(1)
        m = cm.sum(0)
        loss = np.subtract.outer(np.arange(4), np.arange(4)) ** 2
        q = 1 - (loss * cm).sum() * cm.sum() / (loss * np.outer(n, m)).sum()
        scores.append(dict(model=k, QWK=q, correct=int(cm.trace()), n=int(cm.sum())))
    write(out, "grading.csv", scores)
    cm = matrices[2]
    d = cm.diagonal()
    values = np.column_stack([d / m, d / n, 2 * d / (m + n)])
    result = [
        dict(grade=name, n=int(count), precision=p, recall=r, F1=f)
        for name, count, (p, r, f) in zip(
            ["GG1", "GG2", "GG3", "GG4/5", "All four grades"],
            [*n, n.sum()],
            np.vstack([values, values.mean(0)]),
            strict=True,
        )
    ]
    write(out, "table2.csv", result)
    plots.grading(out, matrices)


def aggregate(out):
    import plots
    from calibration import derive

    summaries(out)
    save(out / "F_offset.json", derive())
    grade = np.array(
        [
            [int(x["pred_" + g]) for g in ("GG1", "GG2", "GG3", "GG45")]
            for x in rows("grade_counts.csv")
        ]
    ).reshape(3, 4, 4)
    grading(out, grade)
    table = []
    curves = {}
    for k in "ABCDEF":
        f, t = np.array(
            [[r["FPR"], r["TPR"]] for r in rows("figure5_roc.csv") if r["panel_key"] == k], float
        ).T
        curves[k] = f, t
        ap = np.diff(t) @ (8 * t[1:] / (8 * t[1:] + 60 * f[1:]))
        table.append(dict(panel=k, AUROC=np.trapz(t, f), AP=ap))
    write(out, "table3_ranking.csv", table)
    plots.recurrence(out, curves, obj(DATA / "figure5_top20.json"))
    plots.diagrams(out)
    for name in ("table1.csv", "tableA1.csv", "tableS1.csv"):
        shutil.copyfile(DATA / name, out / name)


def evaluated(out, records, cm, y, result, reference=None):
    import plots

    write(out, "table1.csv", table1(records))
    grading(out, cm)
    curves = {}
    records3 = []
    for k in "ABCDEF":
        p = result[k]
        order = np.arange(len(y))
        if reference is not None:
            order = reference["permutation"]
            if k == "D":
                order = order[reference["d_order"]]
        v = metrics(y[order], p[order], 20261418 if k == "D" else 20261205)
        records3.append(dict(cohort="TCGA", panel=k, **v))
        curves[k] = roc_curve(y, p, drop_intermediate=False)[:2]
        if reference is not None:
            row = next(r for r in rows("table3.csv") if r["panel"] == k)
            for name, value in v.items():
                compare(value, row[name])
    write(out, "table3.csv", records3)
    write(
        out,
        "roc.csv",
        [dict(panel=k, FPR=x, TPR=y0) for k, (f, t) in curves.items() for x, y0 in zip(f, t)],
    )
    order = np.argsort(-result["F"], kind="stable")
    if result["F"][order[19]] == result["F"][order[20]]:
        raise ValueError("Review boundary tied")
    tp = int(y[order[:20]].sum())
    fn = int(y.sum()) - tp
    matrix = dict(TP=tp, FN=fn, FP=20 - tp, TN=len(y) - 20 - fn)
    save(out / "top20.json", matrix)
    plots.recurrence(out, curves, matrix)
