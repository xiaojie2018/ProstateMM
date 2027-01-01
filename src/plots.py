"""Render the paper's data plots. Private cases are always written outside the checkout."""

import csv
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import pymupdf
from analysis import obj, arrays, check, appendix_b5
from check_results import DATA

mpl.rcParams.update(
    {"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}
)
BLUE = "#245A8D"
TEAL = "#007469"
LABELS = ["GG1", "GG2", "GG3", "GG4/5"]


def finish(fig, out, name):
    fig.savefig(out / (name + ".pdf"), bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def split_pdf(path, out, names):
    with pymupdf.open(path) as src:
        assert len(names) == len(src)
        for i, name in enumerate(names):
            with pymupdf.open() as doc:
                doc.insert_pdf(src, from_page=i, to_page=i)
                doc.save(out / (name + ".pdf"), garbage=4, deflate=True)


def diagrams(out):
    split_pdf(DATA / "figures/fig-framework.pdf", out, ["Figure1"])
    split_pdf(DATA / "figures/fig-network.pdf", out, ["Figure2", "Figure3"])


def matrix(ax, counts, labels, title, percent=False):
    values = counts / counts.sum(1, keepdims=True)
    ax.imshow(values, vmin=0, vmax=1, cmap="Blues")
    for (i, j), v in np.ndenumerate(counts):
        text = f"{values[i,j]:.1%}" if percent else str(v)
        ax.text(
            j,
            i,
            text,
            ha="center",
            va="center",
            color="white" if values[i, j] > 0.55 else "#102836",
            fontsize=8 if percent else 12,
        )
    ax.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted",
        ylabel="Recorded",
    )
    ax.set_title(title, loc="left", fontsize=9, fontweight="bold")


def grading(out, mats):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.5), layout="constrained")
    for ax, m, title in zip(
        axes, [mats[0], mats[2]], ["A   Histology", "B   Histology + age + pT + pN"]
    ):
        matrix(ax, m, LABELS, title, True)
    finish(fig, out, "Figure4")


def recurrence(out, curves, cm):
    fig, (ax, b) = plt.subplots(
        1, 2, figsize=(8.3, 4.25), gridspec_kw=dict(width_ratios=[1.68, 1]), layout="constrained"
    )
    names = [
        "AR/NE only",
        "Histology only",
        "Clinical only",
        "Clinical + AR/NE",
        "Histology + clinical",
        "Three modalities",
    ]
    ax.plot([0, 1], [0, 1], "--", color=".7", lw=0.75)
    from check_results import rows

    for k, name, color in zip(
        "ABCDEF", names, ["#81572B", "#654597", TEAL, "#C14B75", BLUE, "#142534"]
    ):
        f, t = curves[k]
        bounds = next(r for r in rows("table3.csv") if r["panel"] == k)
        label = f"{name}   {np.trapz(t,f):.4f}"
        public = np.array(
            [[r["FPR"], r["TPR"]] for r in rows("figure5_roc.csv") if r["panel_key"] == k], float
        )
        if public.shape == (len(f), 2) and np.allclose(public, np.c_[f, t], atol=1e-12, rtol=0):
            label += f" ({bounds['AUROC_lo']}–{bounds['AUROC_hi']})"
        ax.plot(f, t, color=color, lw=1.6 if k == "F" else 0.95, label=label)
    ax.set(
        xlabel="1 − specificity",
        ylabel="Sensitivity",
        aspect=1,
        xlim=(-0.015, 1.015),
        ylim=(-0.015, 1.015),
    )
    ax.set_title("A   Recorded BCR", loc="left", fontsize=9, fontweight="bold")
    ax.legend(loc="lower right", frameon=False, fontsize=6.6, handlelength=1.6)
    matrix(
        b,
        np.array([[cm["TP"], cm["FN"]], [cm["FP"], cm["TN"]]]),
        ["Yes", "No"],
        "B   Three modalities",
    )
    finish(fig, out, "Figure5")


def case_table(d, name):
    with (d / "cases" / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def appendix(d, out):
    from figure_b5 import render
    from shutil import copyfile

    g = arrays(d / "grading_eval.npz")
    b = arrays(d / "bcr_eval.npz")
    examples = case_table(d, "B1_B3.csv")
    assert len(examples) == 6
    for alias in ("G04", "G06", "G03"):
        matches = np.ones(79, bool)
        for k, key in [("histology", "WSI"), ("age_pT_pN", "pTN")]:
            (row,) = [r for r in examples if r["case"] == alias and r["model"] == k]
            v = np.array([row[name] for name in ["GG1", "GG2", "GG3", "GG45"]], float)
            matches &= np.all(np.abs(g[key] - v) <= 0.0000501, axis=1)
        assert matches.sum() == 1
    split_pdf(d / "cases/fig-histology-cases.pdf", out, ["FigureB1", "FigureB2", "FigureB3"])
    copyfile(d / "cases/Figure_S1.pdf", out / "FigureS1.pdf")
    fig, ax = plt.subplots(figsize=(7, 2.5), layout="constrained")
    j = {r["case"]: r["index_in_evaluation"] for r in obj(d / "illustrations.json")}
    records = case_table(d, "B4.csv")
    for i, (k, key) in enumerate([("D", "single"), ("E", "CP_joint"), ("F", "R2")]):
        for offset, alias, color in [(-0.11, "B01", "#A63D28"), (0.11, "B04", BLUE)]:
            v = b[k][j[alias]]
            rank = 1 + (b[k] > v).sum()
            (row,) = [r for r in records if r["case"] == alias and r["key"] == key]
            check(v, float(row["score"]), 0.0000501)
            assert rank == int(row["rank"])
            ax.scatter(rank, i + offset, color=color, label=alias if i == 0 else None)
            ax.text(rank + 1.5, i + offset, f"{v:.4f}  (#{rank})", color=color, va="center")
    ax.set(
        yticks=[0, 1, 2],
        yticklabels=["D   Clinical + AR/NE", "E   Histology + clinical", "F   Three modalities"],
        ylim=(2.45, -0.5),
        xticks=[1, 17, 34, 51, 68],
        xlim=(0, 69),
        xlabel="Rank among 68 patients (1 = highest). Unadjusted scores.",
    )
    ax.grid(axis="x", alpha=0.25)
    ax.legend(frameon=False, loc="upper right")
    finish(fig, out, "FigureB4")
    render(appendix_b5(d), out)
    (out / "fig-external-cases.pdf").rename(out / "FigureB5.pdf")


def attention(x, coords, nets):
    """Mean softmax over checkpoint members, relative to equal pooling within each cell."""
    import torch
    from spatial import normalized_xy, cells_for

    grid = cells_for(normalized_xy(coords.astype(float)))
    a = np.zeros(len(x))
    with torch.no_grad():
        for model in nets:
            pool = model.pathology
            z = (
                pool.projection(torch.tensor(x, dtype=torch.float32))
                @ pool.query
                / np.sqrt(pool.dim)
            )
            for i in np.unique(grid):
                keep = grid == i
                a[keep] += torch.softmax(z[keep], 0).numpy() * keep.sum() / len(nets)
    return 100 * (a - 1)


def wsi_figures(d, views, out):
    """Rebuild the histology plates and S1 from approved slide windows, without label images."""
    import openslide
    from spatial import SEEDS, load_model
    from PIL import Image
    from matplotlib.collections import PolyCollection

    linked = obj(views)
    patients = obj(d / "patients.json")[316:]
    g = arrays(d / "grading_eval.npz")
    ref = case_table(d, "B1_B3.csv")
    nets = [[load_model(task, seed)[0] for seed in SEEDS] for task in ("grade", "bcr")]
    fig, axes = plt.subplots(3, 3, figsize=(9, 9.6), layout="constrained")
    for ax, title in zip(axes[0], ["A   H&E", "B   Grade group", "C   Recorded BCR"]):
        ax.set_title(title, loc="left", fontsize=10)
    for i, alias in enumerate(["G04", "G03", "G06"]):
        r = linked[alias]
        key = r["slide"]
        (j,) = [n for n, p in enumerate(patients) if key in p["slides"]]
        for model, panel in [("histology", "WSI"), ("age_pT_pN", "pTN")]:
            (row,) = [q for q in ref if q["case"] == alias and q["model"] == model]
            check(
                g[panel][j],
                np.array([row[k] for k in ["GG1", "GG2", "GG3", "GG45"]], float),
                0.0000501,
            )
        z = arrays(d / "tiles" / (key + ".npz"))
        with openslide.OpenSlide(r["svs"]) as slide:
            width, height = slide.dimensions
            mpp = float(r.get("mpp_x", slide.properties.get("openslide.mpp-x", "nan")))
            assert mpp > 0
            field = 128 / mpp
            thumb = slide.get_thumbnail((1600, 1600))
            extent = (0, width, height, 0)
            axes[i, 0].imshow(thumb, extent=extent)
            axes[i, 0].text(0.02, 0.98, alias, transform=axes[i, 0].transAxes, va="top")
            axes[i, 0].plot(
                [width * 0.05, width * 0.05 + 5000 / mpp], [height * 0.95] * 2, color="k", lw=2
            )
            axes[i, 0].text(width * 0.05, height * 0.91, "5 mm")
            coords = z["coords"]
            polys = (
                coords[:, None, :] + np.array([[0, 0], [1, 0], [1, 1], [0, 1]])[None, :, :] * field
            )
            for ax, members in zip(axes[i, 1:], nets):
                v = attention(z["features"], coords, members)
                collection = PolyCollection(
                    polys, array=v, cmap="RdBu_r", clim=(-8, 8), linewidth=0, rasterized=True
                )
                ax.add_collection(collection)
                ax.text(
                    0.02,
                    0.98,
                    "P5–P95   %.1f to %.1f%%" % tuple(np.percentile(v, [5, 95])),
                    transform=ax.transAxes,
                    va="top",
                )
            for ax in axes[i]:
                ax.set(xlim=(0, width), ylim=(height, 0), aspect=1)
                ax.axis("off")
            areas = r["fields"]
            count = len(areas)
            sub = plt.figure(figsize=(8, 5.2), layout="constrained")
            layout = sub.add_gridspec(2, count)
            whole = sub.add_subplot(layout[0, :])
            whole.imshow(thumb, extent=extent)
            whole.axis("off")
            for n, (x, y, w) in enumerate(areas):
                assert 0 <= x < x + w <= width and 0 <= y < y + w <= height
                whole.add_patch(Rectangle((x, y), w, w, ec=BLUE, fill=False))
                whole.text(x, y, str(n + 1), color=BLUE)
                patch = slide.read_region((x, y), 0, (w, w)).convert("RGB")
                patch.thumbnail((900, 900), Image.Resampling.LANCZOS)
                a = sub.add_subplot(layout[1, n])
                a.imshow(patch)
                a.axis("off")
                a.set_title(f"{n+1}    {w*mpp:.0f} µm")
            sub.suptitle(
                f"{alias}    Recorded {LABELS[patients[j]['gg']]}\n"
                + "    ".join(
                    label + "  " + "/".join(f"{v:.4f}" for v in g[k][j])
                    for label, k in [("H&E", "WSI"), ("H&E + age + pT + pN", "pTN")]
                ),
                fontsize=9,
            )
            finish(sub, out, "FigureB" + str({"G04": 1, "G06": 2, "G03": 3}[alias]))
    fig.colorbar(
        collection,
        ax=axes.ravel().tolist(),
        orientation="horizontal",
        shrink=0.55,
        label="Relative to equal tile pooling within each cell (%)",
    )
    finish(fig, out, "FigureS1")
