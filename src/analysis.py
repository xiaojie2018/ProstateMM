"""Grading fusion, risk prediction and patient-level checks for the manuscript."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax, ndtri
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from regression import fit_D, fit_timed

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models"
PT = ["T2a", "T2b", "T2c", "T3a", "T3b", "T4", "UNKNOWN"]
PN = ["N0", "N1", "UNKNOWN"]


def obj(path):
    return (
        path.read_text(encoding="utf-8") if path.suffix != ".json" else json.loads(path.read_text())
    )


def arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def check(p, q, atol=2e-10):
    np.testing.assert_allclose(p, q, atol=atol, rtol=0)


def grade_features(rows, with_pn):
    def one_hot(v, c):
        return [float((v if v in c else "UNKNOWN") == x) for x in c]

    return np.asarray(
        [[r["age"], *one_hot(r["pT"], PT), *one_hot(r["pN"], PN)] for r in rows], float
    )[:, : 11 if with_pn else 8]


def grade_fusion(grade_members, clinical, prior):
    """Correct the class prior once in each member before averaging."""
    return np.mean(
        [
            softmax(
                np.log(np.maximum(g, 1e-15)) + np.log(np.maximum(clinical, 1e-15)) - np.log(prior),
                axis=1,
            )
            for g in grade_members
        ],
        axis=0,
    )


def grading(rows, raw, refit=False):
    y = np.array([r["gg"] for r in rows])
    members = raw["members"] / raw["members"].sum(axis=2, keepdims=True)
    predictions = {"WSI": members.mean(0)}
    for key, file in [("pT", "age_pT"), ("pTN", "age_pT_pN")]:
        x = grade_features(rows, key == "pTN")
        model = obj(WEIGHTS / "grade" / (file + ".json"))
        x[:, 0] = (x[:, 0] - model["age_mean"]) / model["age_sd"]
        prior = np.asarray(model["prior"])
        post = softmax(x[316:] @ np.asarray(model["coef"]).T + model["intercept"], axis=1)
        predictions[key] = grade_fusion(members, post, prior)
        if refit:
            train = grade_features(rows[:316], key == "pTN")
            check([model["age_mean"], model["age_sd"]], [train[:, 0].mean(), train[:, 0].std()])
            check(np.bincount(y[:316]) / 316, prior)
            fit = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, tol=1e-9).fit(
                x[:316], y[:316]
            )
            check(fit.predict_proba(x[316:]), post, 2e-6)
    matrices = []
    for name, p in predictions.items():
        check(p, raw[name], 1e-7)
        matrices.append(confusion_matrix(y[316:], p.argmax(axis=1), labels=[0, 1, 2, 3]))
    return matrices


def descriptors(h):
    """Pool slide-by-region descriptors into the eight histology inputs used by B and E."""
    a, b = [], []
    for i in range(395):
        take = np.where(h["patient"] == i)[0]
        c = h["count"][take].reshape(-1)
        m = h["mass"][take].reshape(-1)
        v = h["dino"][take].reshape(-1, 2, 768).astype(float)
        mean = (c @ v[:, 0]) / c.sum()
        tumor = (m @ v[:, 1]) / m.sum()
        a.append(np.r_[mean, tumor])
        b.append(np.sqrt(m @ ((v[:, 1] - tumor) ** 2) / m.sum()))
    return np.stack(a), np.stack(b)


def histology(h, t):
    projected = []
    for i, u in enumerate(descriptors(h)):
        k = "block" + str(i) + "_"
        v = (np.stack(u) - t[k + "input_mean"]) / t[k + "input_sd"]
        projected.append((v - t[k + "centre"]) @ t[k + "components"].T)
    return np.clip((np.column_stack(projected) - t["output_mean"]) / t["output_sd"], -4, 4)


def d_probability(model, c, x, ref=None):
    if ref is None:
        q = (rankdata(x, axis=0, method="average") - 0.5) / len(x)
    else:
        q = np.array(
            [
                0.5 * (a.searchsorted(b, "left") + a.searchsorted(b, "right")) / len(a)
                for a, b in zip(ref.T, x.T)
            ]
        ).T
        q = np.clip(q, 0.5 / len(ref), 1 - 0.5 / len(ref))
    return expit(np.c_[c, ndtri(q)] @ model["coef"] + model["intercept"])


def d_external(model, raw):
    """Apply array ranks within each site before excluding unknown outcomes."""
    params = model["preprocessing"]
    result = []
    for age, g, t, n, m in raw["raw_clinical"]:
        stage = PT[int(t)]
        dummy = np.array(params["grade_missing"]) if g < 0 else np.eye(4)[int(g)]
        result.append(
            [
                np.clip((age - params["age_mean"]) / params["age_sd"], -4, 4),
                *dummy,
                *np.eye(len(PT))[int(t)],
                *np.eye(len(PN))[int(n)],
                0.0,
                0.0,
                dummy @ np.arange(4) / 3.0,
                float(stage in ("T3a", "T3b", "T4")),
                float(m == 1),
                float(m < 0),
            ]
        )
    return d_probability(model, np.asarray(result), raw["x"])


def bcr(d, refit=False):
    """Predict from frozen parameters, optionally refitting the tabular models on TCGA."""
    folder = WEIGHTS / "bcr"
    box = arrays(d / "clinical.npz")
    c, y, t = box["C"], box["Y"], box["train_times"]
    x = arrays(d / "rna20.npz")["x"]
    raw = arrays(d / "bcr_eval.npz")
    ix = raw["permutation"]
    assert sorted(ix) == list(range(68)) and np.array_equal(y[269:][ix], raw["y"])
    assert c.shape == (337, 21) and x.shape == (337, 20) and t.shape == (269, 3)
    assert int(sum(y[:269])) == 33 and int(sum(y[269:])) == 8
    h = histology(arrays(d / "histology_blocks.npz"), arrays(folder / "B_transform.npz"))[
        box["patient"]
    ]
    m = {key: obj(folder / (key + ".json")) for key in "ABCDE"}
    g = np.clip((x - m["A"]["mean"]) / m["A"]["scale"], -4, 4)
    ctx = arrays(d / "reference.npz")
    check(ctx["sorted_train"], np.sort(x[:269], axis=0))
    if refit:
        check(g, np.clip(StandardScaler().fit(x[:269]).transform(x), -4, 4))
    results = {}
    for panel, X in [("A", g), ("B", h), ("C", c), ("E", np.c_[c[:, :-4], h, c[:, -4:]])]:
        results[panel] = expit(X[269:][ix] @ m[panel]["beta"] + m[panel]["bias"])
        if refit:
            timing = [dict(duration=float(v), usable=bool(j), event=int(k)) for v, j, k in t]
            z = fit_timed(X[:269], y[:269], timing)
            check(expit(X[269:][ix] @ z["beta"] + z["bias"]), results[panel], 2e-6)
    results["D"] = d_probability(m["D"], c[269:], x[269:], ctx["sorted_train"])[ix]
    if refit:
        z = fit_D(c, y, t, x)
        check(z["coef"], m["D"]["coef"], 1e-6)
        check(z["intercept"], m["D"]["intercept"], 1e-6)
    results["F"] = raw["members"].mean(0)[ix]
    for panel in "ABCDEF":
        check(results[panel], raw[panel], 1e-7)
    off = obj(folder / "F_offset.json")
    check(off["events"] / off["n"] - off["mean_raw"], off["offset"])
    results["F"] = np.clip(results["F"] + off["offset"], 0, 1)
    assert np.array_equal(results["F"].argsort(), raw["F"].argsort())
    for sample in obj(d / "illustrations.json"):
        j = sample["index_in_evaluation"]
        for panel, label, score, rank in [
            ("D", "B01", 0.2058, 7),
            ("D", "B04", 0.1244, 24),
            ("E", "B01", 0.2578, 2),
            ("E", "B04", 0.1102, 31),
            ("F", "B01", 0.5141, 3),
            ("F", "B04", 0.4642, 42),
        ]:
            if label == sample["case"]:
                s = raw[panel]
                assert round(float(s[j]), 4) == score and 1 + (s > s[j]).sum() == rank
    for site in ("Cambridge", "Stockholm"):
        b = arrays(d / (site + ".npz"))
        p = d_external(m["D"], b)
        check(p, b["probability"])
        if refit:
            check(d_external(z, b), p, 2e-6)
    return results


def appendix_b5(directory):
    """Recompute B5 from model D and the same complete site arrays as Table 4."""
    path = WEIGHTS / "bcr/D.json"
    model = obj(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with (directory / "cases/B5.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if [r["case"] for r in rows] != ["ST-A", "CA-A", "ST-B", "CA-B"]:
        raise ValueError("Expected the four version 2 case records in figure order")
    for site, prefix, n in [("Stockholm", "ST", 93), ("Cambridge", "CA", 112)]:
        data = arrays(directory / (site + ".npz"))
        # Gene ranks use all profiles, including one without an outcome in Stockholm.
        scores = d_external(model, data)
        check(scores, data["probability"])
        known = data["y"] >= 0
        assert known.sum() == n
        for r in rows:
            if not r["case"].startswith(prefix + "-"):
                continue
            assert r["cohort"] == site and r["model"] == "D" and r["model_sha256"] == digest
            i = int(r["row_0based"])
            assert 0 <= i < len(scores) and known[i]
            assert int(r["recorded_BCR"]) == data["y"][i] == int(bool(r["first_BCR_month"]))
            assert 0 < float(r["last_followup_month"])
            if r["first_BCR_month"]:
                assert 0 < float(r["first_BCR_month"]) <= float(r["last_followup_month"])
            _, grade, pt, pn, margin = data["raw_clinical"][i]
            assert "p" + PT[int(pt)] == r["pT_input"] and PN[int(pn)] == r["pN_input"]
            assert {"4+5": 3, "5+4": 3, "3+4": 1}[r["gleason"]] == grade
            assert margin == int(r["margin_positive"]) == 1
            rank = 1 + int(np.count_nonzero(scores[known] > scores[i]))
            assert int(r["rank"]) == rank and int(r["n_evaluable"]) == n
            check(scores[i], float(r["probability"]))
            r["probability"] = float(scores[i])
            r["rank"] = rank
    return rows


def main():
    if not __debug__:
        raise RuntimeError("Checks require Python without optimisation flags.")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--refit", action="store_true")
    args = cli.parse_args()
    d = args.directory
    with threadpool_limits(limits=1):
        rows = obj(d / "patients.json")
        assert len(rows) == 395 and sum(len(r["slides"]) for r in rows) == 441
        mats = grading(rows, arrays(d / "grading_eval.npz"), args.refit)
        with (ROOT / "data/grade_counts.csv").open(encoding="utf-8-sig") as f:
            counts = list(csv.reader(f))[1:]
        check(mats, np.array([r[-4:] for r in counts], int).reshape(3, 4, 4))
        print("Grading, three 79-patient matrices verified")
        bcr(d, args.refit)
        print(
            "TCGA 68, Cambridge 112, Stockholm 94 including one missing outcome. Figure B4 verified"
        )
        appendix_b5(d)
        print("Figure B5 verified against Table 4 model D, including four site-specific ranks")
        if args.refit:
            print("Tabular refits checked against archived weights or predictions")


if __name__ == "__main__":
    main()
