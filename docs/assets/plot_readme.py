"""Draw the PriorLens README cover using the public Gaussian example."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

from priorlens import epss


ROOT = Path(__file__).resolve().parents[2]


def plot(output: Path) -> None:
    results = epss(
        ROOT / "examples/preset/gaussian.json",
        model="normal_known",
        method="coverage",
        location=(-2, 2),
    )
    location = results["location"].to_numpy()
    values = results["epss"].to_numpy()
    center = results.loc[results["location"] == 0, "epss"].item()

    navy = "#101E2D"
    white = "#F3F8FA"
    muted = "#B8CAD7"
    teal = "#62DFC3"
    with plt.rc_context({"font.family": "DejaVu Sans", "svg.hashsalt": "priorlens-readme"}):
        fig = plt.figure(figsize=(12.8, 3.85))
        fig.add_artist(FancyBboxPatch(
            (0.004, 0.014), 0.992, 0.972, boxstyle="round,pad=0,rounding_size=0.026",
            transform=fig.transFigure, facecolor=navy, edgecolor="#243A4C",
            linewidth=0.8, zorder=-1,
        ))

        mark = fig.add_axes((0.074, 0.664, 0.048, 0.160), aspect="equal")
        mark.add_patch(Circle((0.43, 0.57), 0.31, fill=False, color=teal, linewidth=2.2))
        mark.add_patch(Circle((0.43, 0.57), 0.085, color=teal, linewidth=0))
        mark.plot([0.65, 0.88], [0.35, 0.12], color=teal, linewidth=2.2, solid_capstyle="round")
        mark.set(xlim=(0, 1), ylim=(0, 1))
        mark.set_axis_off()
        fig.text(0.072, 0.490, "PriorLens", color=white, fontsize=54, weight="bold", va="center")
        fig.text(0.077, 0.263, "Quantify Bayesian prior impact.", color=muted, fontsize=17, va="center")

        ax = fig.add_axes((0.532, 0.196, 0.393, 0.608))
        for level in (-2, 2, 4):
            ax.axhline(level, color="#344A5C", linewidth=0.7, alpha=0.55)
        ax.fill_between(location, 0, values, color=teal, alpha=0.11, linewidth=0)
        ax.axhline(0, color="#586E7D", linewidth=0.85)
        ax.vlines(0, 0, center, colors=teal, linestyles=(0, (2, 4)), linewidth=1, alpha=0.64)
        ax.plot(location, values, color=teal, linewidth=2.75, solid_capstyle="round")
        ax.scatter(0, center, s=220, color=teal, alpha=0.15, linewidth=0, zorder=4)
        ax.scatter(0, center, s=40, facecolor=white, edgecolor=teal, linewidth=1.25, zorder=5)
        ax.set(xlim=(-2.03, 2.03), ylim=(values.min() - 0.27, values.max() + 0.55))
        ax.set_axis_off()

        metadata = None
        if output.suffix.lower() == ".svg":
            metadata = {
                "Title": "PriorLens",
                "Description": (
                    "Quantify Bayesian prior impact. The curve comes from PriorLens's "
                    "Gaussian coverage example."
                ),
                "Date": None,
            }
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, transparent=True, dpi=150, metadata=metadata)
        plt.close(fig)
        if metadata is not None:
            # Matplotlib appends spaces to SVG path lines. Keep the tracked SVG clean.
            lines = output.read_bytes().splitlines()
            output.write_bytes(b"\n".join(line.rstrip() for line in lines) + b"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    plot(parser.parse_args().output)
