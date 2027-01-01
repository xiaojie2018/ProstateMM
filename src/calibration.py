"""Estimate the historical F offset without consulting held-out outcomes."""

import numpy as np
from analysis import ROOT, obj, check


def derive(dev=None):
    source = obj(ROOT / "data/development_summary.json")
    n, events, mean = source["n"], source["events"], source["mean_raw"]
    assert (source["fit_n"], source["fit_events"], n, events) == (179, 22, 90, 11)
    if dev is not None:
        with np.load(dev, allow_pickle=False) as archive:
            y = archive["y"]
            p = archive["members"].mean(axis=0) if "members" in archive else archive["raw"]
            if "members" in archive:
                assert archive["members"].shape == (3, n)
        assert y.shape == p.shape == (n,) and np.isin(y, [0, 1]).all() and int(y.sum()) == events
        assert np.all((p >= 0) & (p <= 1))
        mean = float(p.astype(float).mean())
        check(mean, source["mean_raw"], 1e-7)
    params = dict(n=n, events=events, mean_raw=mean, offset=events / n - mean)
    target = obj(ROOT / "models/bcr/F_offset.json")
    for k in params:
        check(params[k], target[k], 1e-7)
    return params


def apply(probability):
    return np.clip(probability + derive()["offset"], 0, 1)


def split(rows):
    """Indices in the ordered 316-patient fit pool. Stratify by observed BCR and grade."""
    import hashlib

    assert len(rows) == 316
    hold = set()
    for flag in (-1, 0, 1):
        groups = [
            [i for i, r in enumerate(rows) if r["gg"] == g and r["bcr"] == flag] for g in range(4)
        ]
        size = [len(g) for g in groups]
        quota = [n // 3 for n in size]
        ordered = sorted(range(4), key=lambda k: (-(size[k] % 3), k))
        for k in ordered[: (sum(size) + 1) // 3 - sum(quota)]:
            quota[k] += 1
        for group, k in zip(groups, quota):
            hold.update(
                sorted(
                    group,
                    key=lambda i: hashlib.sha256(
                        ("V11-single-holdout-20261112|" + rows[i]["patient_id"]).encode()
                    ).digest(),
                )[:k]
            )
    return np.array(sorted(hold), int)


def refit(d, out, device):
    from engine import save
    from spatial import train, predict, SEEDS
    import torch

    records = obj(d / "patients.json")[:316]
    ids = np.load(d / "development_indices.npy", allow_pickle=False)
    assert len(ids) == len(set(ids)) == 106 and min(ids) >= 0 and max(ids) < 316
    subset = [i for i, r in enumerate(records) if i not in ids and r["bcr"] >= 0]
    validation = [r for i, r in enumerate(records) if i in ids and r["bcr"] >= 0]
    y = np.array([r["bcr"] for r in validation])
    assert (len(subset), sum(records[i]["bcr"] for i in subset), len(y), y.sum()) == (
        179,
        22,
        90,
        11,
    )
    (out / "bcr").mkdir()
    for seed in SEEDS:
        train("bcr", seed, d, torch.device(device), out / "bcr" / f"F_{seed}.pt", subset)
    members = predict("bcr", d, validation, device, out)
    np.savez_compressed(out / "development.npz", y=y, members=members)
    result = dict(
        n=len(y),
        events=int(y.sum()),
        mean_raw=float(members.mean()),
        offset=float(y.mean() - members.mean()),
    )
    save(out / "development_offset.json", result)
    print(
        "Independent development fit",
        result,
        "absolute shift vs archive",
        abs(result["offset"] - derive()["offset"]),
    )
