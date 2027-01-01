"""Render Figure B5 using the frozen Table 4 model and authorised study inputs."""

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from analysis import appendix_b5

INK, GRAY, TEAL, BLUE, ORANGE = "#122F40", "#455E70", "#006D68", "#295F98", "#B34A14"
RULE, GRID = "#A5BFCA", "#DFE9EF"
WIDTH, HEIGHT = 392.89, 152


def render(rows, output):
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "B5-clinical20",
            "text.color": INK,
            "lines.solid_capstyle": "butt",
        }
    )
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()

    def text(x, y, label, size=7.2, color=INK, bold=False, ha="center"):
        ax.text(
            x,
            y,
            label,
            fontsize=size,
            color=color,
            fontweight="bold" if bold else "normal",
            ha=ha,
            va="center",
            zorder=5,
        )

    def line(x1, y1, x2, y2, color, width=0.45):
        ax.plot([x1, x2], [y1, y2], lw=width, color=color, zorder=2)

    def diamond(x, y):
        ax.plot(x, y, "D", ms=4.5, color=ORANGE, mec="white", mew=0.55, zorder=4)

    def month(t):
        return 236 + 137 * t / 90

    for x, label in [
        (2, "Cohort"),
        (70, "Gleason"),
        (108, "Stage"),
        (175, "Clinical + 20 genes"),
        (310, "Months after prostatectomy"),
    ]:
        text(x, 6.5, label, 7.5, bold=True, ha="left" if x == 2 else "center")
    for x, label in [
        (2, "Case / BCR"),
        (70, "Score"),
        (108, "pT input"),
        (151, "Probability"),
        (201, "Rank"),
    ]:
        text(x, 19, label, 6.8, GRAY, ha="left" if x == 2 else "center")
    diamond(253, 19)
    text(259, 19, "First BCR", 6.7, GRAY, ha="left")
    line(302, 19, 314, 19, BLUE, 0.9)
    line(314, 16, 314, 22, BLUE, 1)
    text(319, 19, "Last follow-up", 6.7, GRAY, ha="left")
    for y in (26, 76, 126):
        line(1, y, WIDTH - 1, y, RULE, 0.65 if y != 126 else 0.4)
    for t in (0, 24, 48, 72, 90):
        x = month(t)
        line(x, 28, x, 124, GRID)
        text(x, 133, str(t), 6.5, GRAY)

    for r, y in zip(rows, (38.5, 62.5, 89.5, 113.5), strict=True):
        event = int(r["recorded_BCR"]) == 1
        text(2, y - 4.1, r["cohort"], 7.1, bold=True, ha="left")
        text(2, y + 4.4, r["case"] + (" / Yes" if event else " / No"), 6.5, GRAY, ha="left")
        text(70, y, r["gleason"].replace("+", " + "), 7.25)
        text(108, y, r["pT_input"], 7.25)
        if r["pT_input"] != r["pT_GEO"] or r["pN_input"] != r["pN_GEO"]:
            text(119.4, y - 2.4, "*", 6.4, INK, True)
        text(151, y, f'{r["probability"]:.4f}', 8, TEAL, True)
        text(201, y, f'{r["rank"]}/{r["n_evaluable"]}', 7.25)
        end = float(r["last_followup_month"])
        x = month(end)
        line(month(0), y, x, y, BLUE, 1.05)
        line(x, y - 3.2, x, y + 3.2, BLUE, 1.1)
        text(x + 3.5, y, f"{end:.1f}", 6.9, BLUE, True, ha="left")
        if event:
            first = float(r["first_BCR_month"])
            diamond(month(first), y)
            text(month(first) + 4, y - 5.0, f"{first:.1f}", 6.7, ORANGE, True, ha="left")

    # Keep the source and the actual model coding distinct where records differ.
    (case,) = [r for r in rows if r["pT_input"] != r["pT_GEO"] or r["pN_input"] != r["pN_GEO"]]

    def stage(source):
        nodal = case["pN_" + source]
        return case["pT_" + source] + ("/p" + nodal if nodal != "UNKNOWN" else "/pNX")

    note = (
        f"* For {case['case']}, the model used {stage('input')} from the study supplement. "
        f"The GEO record lists {stage('GEO')}."
    )
    text(2, 145, note, 6.63, GRAY, ha="left")
    output.mkdir(parents=True, exist_ok=True)
    for suffix, options in [
        ("pdf", {"metadata": {"CreationDate": None, "ModDate": None}}),
        ("png", {"dpi": 600}),
        ("svg", {"metadata": {"Date": None}}),
    ]:
        fig.savefig(output / ("fig-external-cases." + suffix), **options)
    plt.close(fig)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("outdir", type=Path)
    args = parser.parse_args()
    render(appendix_b5(args.inputs), args.outdir)
