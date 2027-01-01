"""Independent, aggregate-only reproduction. Run with Python 3.10 + NumPy.
Example: python src/rank_intervals.py path/to/ProstateMM > audited.csv
No patient identifiers, trained weights, network or private files are required.
The ROC resampling is unpaired. Intervals can differ slightly in the last digits.
"""

from pathlib import Path
import argparse
import csv
import json
import sys
import numpy as np


def read(folder, name):
    with (folder / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(x, y):
    np.testing.assert_allclose(x, np.asarray(y, float), rtol=0, atol=0.00005001)


def metrics(pos, neg):
    tp = pos.cumsum(-1)
    fp = neg.cumsum(-1)
    m = tp[..., -1]
    n = fp[..., -1]
    auc = (pos * (n[..., None] - fp + 0.5 * neg)).sum(-1) / (m * n)
    ap = (pos * tp / np.maximum(1, tp + fp)).sum(-1) / m
    return np.stack([auc, ap], axis=-1)


def verify(folder):
    if not __debug__:
        raise ValueError("Do not run with -O")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "input",
            "metric",
            "estimate",
            "rank_boot_low",
            "rank_boot_high",
            "paper_lo",
            "paper_hi",
            "notes",
        ]
    )
    rows = read(folder, "grade_counts.csv")
    for i in (0, 4, 8):
        key = rows[i]["model"]
        mat = np.array(
            [[int(r["pred_" + k]) for k in ["GG1", "GG2", "GG3", "GG45"]] for r in rows[i : i + 4]],
            dtype=float,
        )
        observed = mat.sum(1)
        preds = mat.sum(0)
        assert list(observed) == [8, 23, 18, 30]
        loss = (np.arange(4)[:, None] - np.arange(4)) ** 2
        qwk = 1 - (loss * mat).sum() * mat.sum() / (loss * np.outer(observed, preds)).sum()
        check(qwk, rows[i]["overall_QWK"])
        writer.writerow([key, "QWK", f"{qwk:.4f}", "", "", "", "", f"{int(mat.trace())} of 79"])
        if i == 8:
            perf = read(folder, "table2.csv")
            diag = np.diag(mat)
            for name, v in zip(
                ["precision", "recall", "F1"],
                [diag / preds, diag / observed, 2 * diag / (preds + observed)],
            ):
                check(np.r_[v, v.mean()], [r[name] for r in perf])
                writer.writerow(
                    [
                        key,
                        "macro " + name,
                        f"{v.mean():.4f}",
                        "",
                        "",
                        "",
                        "",
                        "Table 2 checked by class",
                    ]
                )
    allpts = read(folder, "figure5_roc.csv")
    for i, r in enumerate(read(folder, "table3.csv")):
        k = r["panel"]
        pts = np.array([[x["TPR"], x["FPR"]] for x in allpts if x["panel_key"] == k], float)
        assert np.all(pts[0] == 0) and np.all(pts[-1] == 1)
        count = pts * np.array([8, 60])
        np.testing.assert_allclose(count, np.rint(count), atol=1e-8, rtol=0)
        hits = np.diff(np.rint(count).astype(int), axis=0)
        assert (hits >= 0).all() and (hits.sum(1) > 0).all()
        pos, neg = hits.T
        values = metrics(pos, neg)
        check(values, [r["AUROC"], r["AP"]])
        # Bootstrap case and control counts at each rank block; keep tied scores tied.
        rng = np.random.default_rng(270101 + i)
        stats = []
        for _ in range(50):
            pp = rng.multinomial(8, pos / 8, size=1000)
            nn = rng.multinomial(60, neg / 60, size=1000)
            stats.append(metrics(pp, nn))
        lo, hi = np.percentile(np.concatenate(stats), [2.5, 97.5], axis=0)
        for j, metric in enumerate(["AUROC", "AP"]):
            writer.writerow(
                [
                    k,
                    metric,
                    f"{values[j]:.4f}",
                    f"{lo[j]:.4f}",
                    f"{hi[j]:.4f}",
                    r[metric + "_lo"],
                    r[metric + "_hi"],
                    "50k unpaired rank-block resamples",
                ]
            )
        if k == "F":
            ref = json.loads((folder / "figure5_top20.json").read_text())
            [[tp, fp]] = np.rint(count[np.isclose(count.sum(1), 20)]).astype(int)
            top = [tp, 8 - tp, fp, 60 - fp]
            assert top == [ref[tag] for tag in ["TP", "FN", "FP", "TN"]]
            writer.writerow(
                [
                    k,
                    "TP/FN/FP/TN",
                    "/".join(map(str, top)),
                    "",
                    "",
                    "",
                    "",
                    "Top 20, not a fixed probability cut-off",
                ]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    verify(parser.parse_args().repository / "data")
