"""Build the README overview figure from committed aggregate outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch


NAVY = "#142d46"
INK = "#20384f"
MUTED = "#5c6e7c"
TEAL = "#2f7f8e"
RUST = "#b94d43"
GOLD = "#d48b2f"
PURPLE = "#7773a8"
SLATE = "#788896"
GRID = "#dce4e9"
PAPER = "#f2f5f7"


def create_project_overview(output_dir: Path = Path("outputs")) -> Path:
    model_path = output_dir / "model_summary.csv"
    event_path = output_dir / "event_audit.csv"
    stance_path = output_dir / "rumoureval_profile_summary.json"
    for path in (model_path, event_path, stance_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required aggregate output not found: {path}")

    model = pd.read_csv(model_path)
    events = pd.read_csv(event_path)
    stance_summary = json.loads(stance_path.read_text(encoding="utf-8"))
    totals = stance_summary["totals"]
    stance_counts = stance_summary["stance_labels"]

    posts = int(events["posts"].sum())
    threads = int(events["threads"].sum())
    pheme_coverage = {
        "Exact point": 100 * int(events["posts_with_exact_coordinate"].sum()) / max(posts, 1),
        "Platform place": 100 * int(events["posts_with_place"].sum()) / max(posts, 1),
        "Profile-location text": 100 * int(events["posts_with_profile_location_text"].sum()) / max(posts, 1),
    }
    stance_coverage = {
        "Exact point": 100 * totals["pheme_stance_overlap_exact_coordinates"] / max(totals["stance_labelled_posts_overlapping_pheme"], 1),
        "Platform place": 100 * totals["pheme_stance_overlap_places"] / max(totals["stance_labelled_posts_overlapping_pheme"], 1),
        "Profile-location text": 100 * totals["pheme_stance_overlap_profile_location_text"] / max(totals["stance_labelled_posts_overlapping_pheme"], 1),
    }

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titleweight": "bold",
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK,
    })
    fig = plt.figure(figsize=(14.2, 8.8), facecolor=PAPER)
    fig.text(0.055, 0.963, "GEO-SOCIAL DIFFUSION  /  CLAIM STANCE  /  LOCATION OBSERVABILITY", color=TEAL, fontsize=9, weight="bold")
    fig.text(0.055, 0.922, "Forecasting conversation growth while auditing the evidence", color=NAVY, fontsize=21, weight="bold")
    fig.text(0.055, 0.887, "PHEME event-held-out results linked to RumourEval claim-level stance annotations", color=MUTED, fontsize=10)

    cards = [
        (f"{posts:,}", f"PHEME posts  ·  {events['event'].nunique()} events"),
        (f"{totals['stance_labelled_posts_in_archive']:,}", "stance-labelled posts  ·  8 events"),
        (f"{totals['pheme_stance_overlap_exact_coordinates']:,} / {totals['stance_labelled_posts_overlapping_pheme']:,}", "shared stance posts with exact points"),
    ]
    card_x = (0.055, 0.365, 0.675)
    for x, (value, label) in zip(card_x, cards):
        card = FancyBboxPatch((x, 0.785), 0.27, 0.075, boxstyle="round,pad=0.012,rounding_size=0.012", transform=fig.transFigure, facecolor="white", edgecolor=GRID, linewidth=0.8)
        fig.add_artist(card)
        fig.text(x + 0.018, 0.826, value, color=NAVY, fontsize=16, weight="bold", va="center")
        fig.text(x + 0.018, 0.798, label, color=MUTED, fontsize=8, va="center")

    grid = fig.add_gridspec(2, 2, left=0.07, right=0.97, bottom=0.14, top=0.745, height_ratios=(1.06, 0.9), hspace=0.48, wspace=0.28)

    ax_forecast = fig.add_subplot(grid[0, 0], facecolor="white")
    feature_names = {
        "Training-sample median": "Training median",
        "Root text proxies": "Root-text proxies",
        "Early reply dynamics": "Early replies",
        "Dynamics + observed geography": "Replies + observed geo",
    }
    chosen = ["Training-sample median", "Root text proxies", "Early reply dynamics", "Dynamics + observed geography"]
    selected = model.set_index("feature_set").loc[chosen]
    values = selected["macro_mean_mae_log1p_posts"].astype(float).to_numpy()
    labels = [feature_names[name] for name in chosen]
    colors = [SLATE, GOLD, TEAL, PURPLE]
    y = np.arange(len(labels))
    bars = ax_forecast.barh(y, values, color=colors, height=0.58)
    ax_forecast.set_yticks(y, labels)
    ax_forecast.invert_yaxis()
    ax_forecast.set_xlim(0, max(values) * 1.2)
    ax_forecast.set_title("Event-held-out forecast error", loc="left", color=NAVY, pad=9)
    ax_forecast.set_xlabel("Macro MAE on log(1 + final posts)  ·  lower is better")
    ax_forecast.set_axisbelow(True)
    ax_forecast.grid(axis="x", color=GRID, linewidth=0.8)
    ax_forecast.spines[["top", "right", "left"]].set_visible(False)
    ax_forecast.bar_label(bars, fmt="%.3f", padding=4, color=INK, fontsize=8)

    ax_geo = fig.add_subplot(grid[0, 1], facecolor="white")
    geo_names = list(pheme_coverage)
    geo_y = np.arange(len(geo_names))
    height = 0.32
    all_bars = ax_geo.barh(geo_y - height / 2, [pheme_coverage[name] for name in geo_names], height=height, color=SLATE, label="All PHEME posts")
    stance_bars = ax_geo.barh(geo_y + height / 2, [stance_coverage[name] for name in geo_names], height=height, color=TEAL, label="Shared stance posts")
    ax_geo.set_yticks(geo_y, geo_names)
    ax_geo.invert_yaxis()
    ax_geo.set_xlim(0, 88)
    ax_geo.set_title("Location-field coverage", loc="left", color=NAVY, pad=9)
    ax_geo.set_xlabel("Share of posts (%)")
    ax_geo.set_axisbelow(True)
    ax_geo.grid(axis="x", color=GRID, linewidth=0.8)
    ax_geo.spines[["top", "right", "left"]].set_visible(False)
    ax_geo.legend(frameon=False, loc="upper right", fontsize=7.5)
    ax_geo.bar_label(all_bars, fmt="%.1f", padding=3, fontsize=7, color=INK)
    ax_geo.bar_label(stance_bars, fmt="%.1f", padding=3, fontsize=7, color=INK)

    ax_stance = fig.add_subplot(grid[1, :], facecolor="white")
    class_labels = ["Support", "Deny", "Query", "Comment"]
    keys = ["support", "deny", "query", "comment"]
    class_values = [int(stance_counts[key]) for key in keys]
    total_labels = max(sum(class_values), 1)
    class_shares = [100 * value / total_labels for value in class_values]
    class_colors = [TEAL, RUST, GOLD, PURPLE]
    class_y = np.arange(len(class_labels))
    stance_bars = ax_stance.barh(class_y, class_shares, color=class_colors, height=0.6)
    ax_stance.set_yticks(class_y, class_labels)
    ax_stance.invert_yaxis()
    ax_stance.set_xlim(0, max(class_shares) * 1.24)
    ax_stance.set_title("RumourEval claim-related stance labels", loc="left", color=NAVY, pad=8)
    ax_stance.set_xlabel("Share of labelled posts (%)")
    ax_stance.set_axisbelow(True)
    ax_stance.grid(axis="x", color=GRID, linewidth=0.8)
    ax_stance.spines[["top", "right", "left"]].set_visible(False)
    stance_text = [f"{count:,}  ·  {share:.1f}%" for count, share in zip(class_values, class_shares)]
    ax_stance.bar_label(stance_bars, labels=stance_text, padding=4, color=INK, fontsize=8)

    fig.text(0.055, 0.074, f"{posts:,} PHEME posts  ·  {threads:,} threads  ·  {totals['stance_labelled_posts_overlapping_pheme']:,} shared stance posts", color=INK, fontsize=8, weight="bold")
    fig.text(0.055, 0.043, "Profile-location text is self-reported and is not a coordinate. RumourEval and PHEME overlap; a cross-archive match is not an independent test sample.", color=MUTED, fontsize=8)

    output_path = output_dir / "project_overview.png"
    fig.savefig(output_path, dpi=190, facecolor=PAPER, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate the README overview figure from aggregate project outputs.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    output_path = create_project_overview(args.output_dir)
    print(f"Wrote {output_path.resolve()}")


if __name__ == "__main__":
    main()
