"""ProstateMM entry point. Use a new directory outside the checkout for every run."""

# ruff: noqa: E402
import argparse
import contextlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from threadpoolctl import threadpool_limits
import report
from analysis import arrays, obj, WEIGHTS
from engine import save


def outside(path):
    p = Path(path).expanduser().resolve()
    if p == ROOT or ROOT in p.parents:
        raise argparse.ArgumentTypeError("Keep all study inputs and outputs outside the checkout")
    return p


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for k, helptext in {
        "public": "Offline integrity, aggregate metrics, confidence interval sensitivity and figures",
        "external": "Rebuild Table 4 from the original GEO files and clinical workbook",
        "development": "Train development F on 179 and estimate an offset using 90 held-out development patients",
        "calibration": "Derive the F offset from aggregate or private development predictions",
        "controlled": "Check restored study archives, refit tabular models and reproduce cases",
        "prepare": "Prepare 395 authorised records from XML, STAR and a slide index",
        "encode": "Extract frozen tile features and regional blocks from raw H&E",
        "blocks": "Regenerate regional descriptors from authorised tiles",
        "refit": "Train both grading extensions, both PC projections and BCR models A–E",
        "train": "Train one or both spatial models. The all setting also fits tabular models",
        "infer": "Run all predictors from tile features with no saved validation predictions",
        "cases": "Render B1–B5 and S1 from the archive or authorised original fields",
        "verify-archives": "Check encrypted inputs and all member checksums in a stream",
        "restore": "Unpack private study archives with external manifests",
    }.items():
        q = sub.add_parser(k, help=helptext, description=helptext)
        if k not in ("public", "calibration"):
            q.add_argument("--inputs", type=outside, required=True)
        if k not in ("encode", "blocks", "verify-archives"):
            q.add_argument("--out", type=outside, required=True)
        if k == "external":
            q.add_argument("--weights", type=outside, default=WEIGHTS)
            q.add_argument("--download", action="store_true")
        if k == "calibration":
            q.add_argument("--development", type=outside)
        if k in ("encode", "train", "infer", "development"):
            q.add_argument("--device", default="cpu")
        if k in ("restore", "verify-archives"):
            q.add_argument("--manifests", type=outside, required=True)
            q.add_argument("--key", type=outside, required=True)
            q.add_argument("--tiles", action="store_true")
        if k == "cases":
            q.add_argument("--views", type=outside)
        if k == "infer":
            q.add_argument("--weights", type=outside, default=WEIGHTS)
            q.add_argument("--spatial-weights", type=outside, default=WEIGHTS)
            q.add_argument("--verify", action="store_true")
        if k == "train":
            q.add_argument("--task", choices=("grade", "bcr", "all"), default="all")
            q.add_argument("--seed", type=int, choices=(2026, 2027, 2028))
    return p.parse_args()


def run(a):
    import engine
    import check_results
    from calibration import derive

    m = a.mode
    d = getattr(a, "inputs", None)
    out = getattr(a, "out", None)
    if m in ("restore", "verify-archives"):
        from restore import restore

        return restore(d, a.key, out, a.tiles, a.manifests)
    if out is not None:
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
    if m == "development":
        from calibration import refit

        return refit(d, out, a.device)
    if m == "calibration":
        result = derive(a.development)
        print(result)
        return save(out / "F_offset.json", result)
    if m == "external":
        import external

        sites = external.run(d, a.download, out, a.weights)
        return report.write(
            out, "table4.csv", [dict(cohort=k, panel="D", **v) for k, v in sites.items()]
        )
    if m == "public":
        import rank_intervals

        report.integrity()
        check_results.public()
        report.aggregate(out)
        with (out / "independent_intervals.csv").open("x") as f, contextlib.redirect_stdout(f):
            rank_intervals.verify(ROOT / "data")
        print(
            "Aggregate error sums and F offset verified. Exact patient bootstrap requires controlled inputs."
        )
        return
    if m == "prepare":
        from tcga import prepare

        prepare(d, out)
        engine.validate(out)
        fingerprint = report.split_check(obj(out / "patients.json"))
        print("Aggregate split checksum", fingerprint)
        if fingerprint != obj(ROOT / "data/cohort.json")["aggregate_sha256"]:
            raise ValueError("Check split, slide counts and labels")
        return
    if m in ("blocks", "encode"):
        from tiles import extract, blocks

        if m == "encode":
            extract(d, a.device)
        blocks(d, d)
        return
    if m == "train":
        import spatial

        for task in ("grade", "bcr") if a.task == "all" else (a.task,):
            folder, name = ("grade", "histology") if task == "grade" else ("bcr", "F")
            (out / folder).mkdir(exist_ok=True)
            for seed in spatial.SEEDS if a.seed is None else [a.seed]:
                spatial.train(
                    task,
                    seed,
                    d,
                    spatial.torch.device(a.device),
                    out / folder / f"{name}_{seed}.pt",
                )
        if a.task == "all":
            engine.tabular(d, out)
        return
    if m == "refit":
        return engine.tabular(d, out)
    if m == "cases":
        import plots

        plots.appendix(d, out)
        if a.views:
            plots.wsi_figures(d, a.views, out)
        return
    records, _ = engine.validate(d)
    if m == "controlled":
        import plots
        from analysis import d_external, check
        from tcga import GENES

        report.integrity()
        assert report.split_check(records) == obj(ROOT / "data/cohort.json")["aggregate_sha256"]
        check_results.public()
        check_results.controlled(d, True)
        genes = obj(d / "background.json")
        x = arrays(d / "expression.npz")["log2_tpm"]
        check(x[:, [genes.index(k) for k in GENES]], arrays(d / "rna20.npz")["x"], 1e-7)
        engine.tabular(d, out / "refitted")
        cm, y, res = engine.forward(d, out, out / "refitted", cached=True)
        engine.verify(d, out, True)
        report.evaluated(out, records, cm, y, res, arrays(d / "bcr_eval.npz"))
        sites = []
        for name, seed in (("Stockholm", 20261218), ("Cambridge", 20261318)):
            raw = arrays(d / (name + ".npz"))
            prob = d_external(obj(out / "refitted/bcr/D.json"), raw)
            check(prob, raw["probability"], 2e-6)
            valid = raw["y"] >= 0
            sites.append(
                dict(cohort=name, panel="D", **report.metrics(raw["y"][valid], prob[valid], seed))
            )
        report.write(out, "table4.csv", sites)
        plots.appendix(d, out)
        plots.diagrams(out)
        print("Refits and controlled tables completed using saved spatial members")
        return
    if m == "infer":
        cm, y, res = engine.forward(d, out, a.weights, a.device, spatial_weights=a.spatial_weights)
        if a.verify:
            engine.verify(d, out, False)
        report.evaluated(out, records, cm, y, res)
        print("Fresh inference complete")
        return
    raise ValueError(m)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    os.umask(0o077)
    with threadpool_limits(limits=1):
        run(parse())
