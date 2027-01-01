"""Fit and apply all study predictors. Held-out predictions are never training inputs."""

import json
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, roc_curve
from analysis import (
    WEIGHTS,
    obj,
    arrays,
    descriptors,
    grade_features,
    grade_fusion,
    histology,
    d_probability,
    check,
)
from regression import fit_D, fit_timed
from calibration import apply
from check_results import rows


def save(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False, default=lambda x: x.tolist())
        f.write("\n")


def projection(blocks, fit):
    projected = []
    transform = {}
    for i, v in enumerate(descriptors(blocks)):
        scale = StandardScaler().fit(v[fit])
        z = scale.transform(v)
        pca = PCA(4, svd_solver="full").fit(z[fit])
        projected.append((z - pca.mean_) @ pca.components_.T)
        prefix = f"block{i}_"
        transform.update(
            {
                prefix + "input_mean": scale.mean_,
                prefix + "input_sd": scale.scale_,
                prefix + "centre": pca.mean_,
                prefix + "components": pca.components_,
            }
        )
    norm = StandardScaler().fit(np.column_stack(projected)[fit])
    transform.update(output_mean=norm.mean_, output_sd=norm.scale_)
    return transform


def validate(d):
    records = obj(d / "patients.json")
    assert [r["split"] for r in records] == ["fit"] * 316 + ["evaluation"] * 79
    slides = [s for r in records for s in r["slides"]]
    assert all(r["slides"] for r in records) and len(set(slides)) == len(slides) == 441
    box = arrays(d / "clinical.npz")
    i = np.array([j for j, r in enumerate(records) if r["bcr"] >= 0])
    assert np.array_equal(i, box["patient"]) and (i < 316).sum() == 269
    assert np.array_equal(box["Y"], [records[j]["bcr"] for j in i])
    assert box["C"].shape == (337, 21)
    assert np.bincount(box["Y"][:269]).tolist() == [236, 33] and np.bincount(
        box["Y"][269:]
    ).tolist() == [60, 8]
    return records, box


def tabular(d, out):
    records, box = validate(d)
    (out / "grade").mkdir(parents=True, exist_ok=True)
    folder = out / "bcr"
    folder.mkdir(exist_ok=True)
    grade = np.array([r["gg"] for r in records[:316]])
    for name in ("age_pT", "age_pT_pN"):
        x = grade_features(records[:316], name == "age_pT_pN")
        mu, sd = x[:, 0].mean(), x[:, 0].std()
        x[:, 0] = (x[:, 0] - mu) / sd
        model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, tol=1e-9).fit(x, grade)
        save(
            out / "grade" / (name + ".json"),
            dict(
                age_mean=mu,
                age_sd=sd,
                coef=model.coef_,
                intercept=model.intercept_,
                prior=np.bincount(grade) / len(grade),
            ),
        )
    blocks = arrays(d / "histology_blocks.npz")
    t = projection(blocks, box["patient"][:269])
    with (folder / "B_transform.npz").open("xb") as f:
        np.savez_compressed(f, **t)
    h = histology(blocks, t)[box["patient"]]
    c, y, times = (box[k] for k in ("C", "Y", "train_times"))
    x = arrays(d / "rna20.npz")["x"]
    scaler = StandardScaler().fit(x[:269])
    g = np.clip(scaler.transform(x), -4, 4)
    timing = [dict(duration=float(v), usable=bool(i), event=int(e)) for v, i, e in times]
    for k, X in (("A", g), ("B", h), ("C", c), ("E", np.c_[c[:, :-4], h, c[:, -4:]])):
        model = fit_timed(X[:269], y[:269], timing)
        if k == "A":
            model.update(mean=scaler.mean_, scale=scaler.scale_)
        save(folder / (k + ".json"), model)
    model = fit_D(c, y, times, x)
    age = np.array([records[i]["age"] for i in box["patient"][:269]])
    model["preprocessing"].update(age_mean=age.mean(), age_sd=age.std())
    save(folder / "D.json", model)
    print("Fitted two grade extensions, histology transforms and five BCR regressions")


def forward(d, out, weights=WEIGHTS, device="cpu", cached=False, spatial_weights=WEIGHTS):
    records, box = validate(d)
    if cached:
        grade = arrays(d / "grading_eval.npz")["members"]
        rec = arrays(d / "bcr_eval.npz")["members"]
    else:
        from spatial import predict

        grade = predict("grade", d, records[316:], device, spatial_weights)
        rec = predict(
            "bcr", d, [r for r in records[316:] if r["bcr"] >= 0], device, spatial_weights
        )
    assert grade.shape == (3, 79, 4) and rec.shape == (3, 68)
    grade = grade / grade.sum(2, keepdims=True)
    prob = {"WSI": grade.mean(0)}
    for key, name in (("pT", "age_pT"), ("pTN", "age_pT_pN")):
        m = obj(weights / "grade" / (name + ".json"))
        x = grade_features(records[316:], key == "pTN")
        x[:, 0] = (x[:, 0] - m["age_mean"]) / m["age_sd"]
        post = softmax(x @ np.asarray(m["coef"]).T + m["intercept"], axis=1)
        prob[key] = grade_fusion(grade, post, m["prior"])
    labels = np.array([r["gg"] for r in records[316:]])
    cm = np.stack([confusion_matrix(labels, p.argmax(1), labels=range(4)) for p in prob.values()])
    folder = weights / "bcr"
    h = histology(arrays(d / "histology_blocks.npz"), arrays(folder / "B_transform.npz"))[
        box["patient"]
    ][269:]
    c, y = box["C"][269:], box["Y"][269:]
    x = arrays(d / "rna20.npz")["x"]
    m = {k: obj(folder / (k + ".json")) for k in "ABCDE"}
    g = np.clip((x[269:] - m["A"]["mean"]) / m["A"]["scale"], -4, 4)
    result = {}
    for k, X in (("A", g), ("B", h), ("C", c), ("E", np.c_[c[:, :-4], h, c[:, -4:]])):
        result[k] = expit(X @ m[k]["beta"] + m[k]["bias"])
    result["D"] = d_probability(m["D"], c, x[269:], np.sort(x[:269], axis=0))
    raw = rec.mean(0)
    result["F"] = apply(raw)
    for name, payload in [
        ("grading", dict(**prob, y=labels, members=grade)),
        ("recurrence", dict(**result, y=y, F_raw=raw, members=rec)),
    ]:
        with (out / (name + ".npz")).open("xb") as f:
            np.savez_compressed(f, **payload)
    return cm, y, result


def verify(d, out, cached):
    gr = arrays(out / "grading.npz")
    rc = arrays(out / "recurrence.npz")
    g = arrays(d / "grading_eval.npz")
    b = arrays(d / "bcr_eval.npz")
    tol = 2e-6 if cached else 1e-4
    for k in ("WSI", "pT", "pTN", "members"):
        check(gr[k], g[k], tol)
        np.testing.assert_array_equal(gr[k].argmax(-1), g[k].argmax(-1))
    check(rc["members"], b["members"], tol)
    for k in "ABCDEF":
        p = rc["F_raw" if k == "F" else k][b["permutation"]]
        check(p, b[k], tol)
        f, t, _ = roc_curve(rc["y"], rc[k], drop_intermediate=False)
        check(
            np.c_[f, t],
            np.array(
                [[r["FPR"], r["TPR"]] for r in rows("figure5_roc.csv") if r["panel_key"] == k],
                float,
            ),
        )
    print("All grade decisions, six BCR vectors and ROC coordinates matched")
