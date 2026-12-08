"""Plot one public epss.csv without refitting or inventing between-dataset bands."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def render(source, dest):
    data = pd.read_csv(source)
    keys = ["target", "method", "location"]
    if not {*keys, "epss"} <= set(data):
        raise ValueError("Expected a public epss.csv with target, method, location and epss")
    if data.empty or data[keys[:2]].isna().any().any() or data.duplicated(keys).any():
        raise ValueError("Expected one row per target, method and location for one dataset")
    pair = data.location.isna().all()
    if not pair and data.location.isna().any():
        raise ValueError("Do not mix a single prior pair with a numeric location grid")
    for field in ["location", "epss"]:
        data[field] = pd.to_numeric(data[field], errors="raise")
    if np.isinf(data.location).any() or np.isinf(data.epss).any():
        raise ValueError("Infinite values are not valid EPSS plot coordinates")
    targets = list(data.target.unique())
    fig, axes = plt.subplots(len(targets), 1, figsize=(6, 2.9*len(targets)),
                             squeeze=False, constrained_layout=True)
    try:
        for target, ax in zip(targets, axes[:, 0]):
            ax.axhline(0, color="0.8", lw=0.8)
            for method, group in data[data.target == target].groupby("method", sort=False):
                g = group.sort_values("location")
                ax.plot([0] if pair else g.location, g.epss, ".-", label=method)
            if pair:
                ax.set_xticks([0], ["Supplied prior pair"])
            else:
                ax.set_xlabel("Prior grid value")
            ax.set(ylabel="EPSS", title=target)
            ax.legend(frameon=False, fontsize="small")
        dest.mkdir(parents=True, exist_ok=False)
        for ext in ["pdf", "png"]:
            fig.savefig(dest / ("epss."+ext), dpi=180)
    finally:
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory")
    args = parser.parse_args()
    render(args.input, args.output)
