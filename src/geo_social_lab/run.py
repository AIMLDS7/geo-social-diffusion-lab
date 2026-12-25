"""CLI for a reproducible PHEME coverage audit and event-held-out study."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import pandas as pd

from .analysis import plot_research_overview, write_dashboard
from .empirical import event_audit_frame, load_pheme_archive, thread_distribution_frame
from .modeling import evaluate_leave_one_event_out, model_summary_frame
from .project_overview import create_project_overview


PHEME_URL = "https://ndownloader.figshare.com/files/11767817"
DEFAULT_ARCHIVE = Path("data/raw/PHEME_veracity.tar.bz2")


def _write_report(
    output_path: Path,
    event_audit: pd.DataFrame,
    thread_metrics: pd.DataFrame,
    fold_metrics: pd.DataFrame,
    model_summary: pd.DataFrame,
) -> None:
    post_count = int(event_audit["posts"].sum())
    coordinate_count = int(event_audit["posts_with_exact_coordinate"].sum())
    place_count = int(event_audit["posts_with_place"].sum())
    profile_count = int(event_audit["posts_with_profile_location_text"].sum())
    parent_count = int(event_audit["posts_with_reply_parent"].sum())
    rumour_count = int(event_audit["rumour_posts"].sum())
    nonrumour_count = int(event_audit["nonrumour_posts"].sum())
    best = model_summary.sort_values("macro_mean_mae_log1p_posts").iloc[0]
    def format_spearman(value: float) -> str:
        return "—" if pd.isna(value) else f"{value:.3f}"

    model_lines = "\n".join(
        f"| {row.feature_set} | {row.macro_mean_mae_log1p_posts:.3f} | {row.macro_mean_rmse_log1p_posts:.3f} | "
        f"{format_spearman(row.macro_mean_spearman)} |"
        for row in model_summary.itertuples(index=False)
    )
    event_lines = "\n".join(
        f"| {row.event} | {int(row.posts):,} | {int(row.threads):,} | {100 * row.exact_coordinate_share:.2f}% | {100 * row.place_share:.2f}% |"
        for row in event_audit.itertuples(index=False)
    )
    annotation_geo_lines = "\n".join(
        f"| {('Non-rumour' if row.thread_type == 'non-rumour' else f'Rumour · {row.veracity}')} | "
        f"{int(row.threads):,} | {100 * row.threads_with_exact_coordinate_share:.2f}% |"
        for row in thread_metrics.groupby(["thread_type", "veracity"], sort=True)
        .agg(threads=("total_posts", "size"), threads_with_exact_coordinate_share=("any_exact_coordinate", "mean"))
        .reset_index()
        .itertuples(index=False)
    )
    early_mae = float(model_summary.loc[model_summary["feature_set"] == "Early reply dynamics", "macro_mean_mae_log1p_posts"].iloc[0])
    geo_mae = float(model_summary.loc[model_summary["feature_set"] == "Dynamics + observed geography", "macro_mean_mae_log1p_posts"].iloc[0])
    early_folds = fold_metrics.loc[fold_metrics["feature_set"] == "Early reply dynamics", ["held_out_event", "mae_log1p_posts"]].rename(columns={"mae_log1p_posts": "early_mae"})
    geo_folds = fold_metrics.loc[fold_metrics["feature_set"] == "Dynamics + observed geography", ["held_out_event", "mae_log1p_posts"]].rename(columns={"mae_log1p_posts": "geo_mae"})
    paired = early_folds.merge(geo_folds, on="held_out_event")
    wins = int((paired["geo_mae"] < paired["early_mae"]).sum())
    geo_change = early_mae - geo_mae
    text = f"""# PHEME empirical audit and diffusion forecast

## Research question

Do source-post content proxies and the first 60 minutes of observed reply activity help forecast final conversation size in a breaking-news event that was not used for training? Does the small amount of exact post-geography add out-of-event predictive information?

## Dataset audit

- **{len(event_audit)} events**, **{post_count:,} archived posts**, and **{len(thread_metrics):,} threads with a usable source timestamp**.
- **{rumour_count:,} posts** are in threads annotated as rumours; **{nonrumour_count:,}** are in non-rumour threads.
- Exact post coordinates occur on **{coordinate_count:,}/{post_count:,} posts ({100 * coordinate_count / max(post_count, 1):.2f}%)**.
- Platform place labels occur on **{place_count:,} posts ({100 * place_count / max(post_count, 1):.2f}%)**.
- Self-reported profile location text occurs on **{profile_count:,} posts ({100 * profile_count / max(post_count, 1):.2f}%)**. This field is kept separate and is not geocoded.
- A reply-parent identifier is present on **{parent_count:,} posts ({100 * parent_count / max(post_count, 1):.2f}%)**.

The coordinate rate is an observability ceiling for point-based spatial analysis, not a population coverage estimate. People who enable geotagging are a selected subset, and their locations do not stand in for all users or all diffusion.

## Event-held-out forecast

The target is `log(1 + final thread posts)`. Each outer fold holds out one whole event. Ridge regularisation is selected only among the remaining events. Root-text proxies, early reply dynamics, and observed geography are ablated on the same thread sample. The baseline predicts the training-sample median target across all training threads.

| Feature set | Macro mean MAE (log1p posts) | Macro mean RMSE | Macro mean Spearman |
| --- | ---: | ---: | ---: |
{model_lines}

The lowest macro mean MAE in this run was **{best.feature_set}** ({best.macro_mean_mae_log1p_posts:.3f}). Adding observed geography shifted macro MAE by {geo_change:+.5f} log-posts; the geography model had lower error in {wins}/{len(paired)} held-out events. This is no meaningful average improvement. The result is consistent with the very sparse, selected geotag sample and does not show that geography causes diffusion or that performance transfers to current platforms.

## Per-event archive coverage

| Event | Posts | Threads | Exact coordinate | Place label |
| --- | ---: | ---: | ---: | ---: |
{event_lines}

## Point observability by source-thread annotation

| Annotation group | Threads | Threads with at least one exact point |
| --- | ---: | ---: |
{annotation_geo_lines}

Point coverage is also selected by thread type. Read the event and annotation-group summaries together; they are descriptive coverage checks, not correction weights.

## Interpretation limits

- PHEME labels source threads as rumour or non-rumour and annotates veracity for rumours. These labels are not ideological stance, agreement, or polarisation labels.
- A reply cascade is an observed conversation tree, not a complete follower network and not proof that one person exposed another to a claim.
- Missing locations are not random. We report coordinate coverage and use point-derived features only where a point was actually observed. Profile location text is not treated as an address or coordinate.
- Tweet contents and identifiers are not written to the generated outputs. The original archive is local-only and remains excluded from version control. The dataset publisher states that annotations are CC-BY while Twitter retains rights to tweet content.
- This project is a transparent research prototype. It does not claim a causal effect, representative spatial distribution, or a measurement of polarisation.

## Reproducibility

See the repository README and `docs/research-design.md` for the data source, evaluation protocol, and citation. The figure and dashboard use event-level aggregates; the dashboard requires an internet connection to load Plotly.js.
"""
    output_path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit real PHEME conversation data and evaluate cross-event diffusion forecasts."
    )
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE, help="Path to the official PHEME tar archive.")
    parser.add_argument("--download", action="store_true", help="Download the 46 MB public archive into --archive's folder.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Folder for aggregate tables and visualisations.")
    args = parser.parse_args()

    if args.download and not args.archive.exists():
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading the PHEME archive to {args.archive} ...")
        urllib.request.urlretrieve(PHEME_URL, args.archive)
    if not args.archive.exists():
        parser.error(
            f"PHEME archive not found at {args.archive}. Run with --download or provide --archive PATH."
        )

    print(f"Auditing {args.archive} ...")
    thread_rows, audit = load_pheme_archive(str(args.archive))
    threads = pd.DataFrame(thread_rows)
    if threads.empty:
        parser.error("The archive was readable, but no timestamped source threads could be analysed.")
    event_audit = event_audit_frame(audit)
    distributions = thread_distribution_frame(threads)
    fold_metrics = evaluate_leave_one_event_out(threads)
    model_summary = model_summary_frame(fold_metrics)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    event_audit.to_csv(args.output_dir / "event_audit.csv", index=False)
    distributions.to_csv(args.output_dir / "thread_distribution.csv", index=False)
    fold_metrics.to_csv(args.output_dir / "model_fold_metrics.csv", index=False)
    model_summary.to_csv(args.output_dir / "model_summary.csv", index=False)
    plot_research_overview(event_audit, threads, fold_metrics, args.output_dir / "research_overview.png")
    write_dashboard(
        event_audit,
        fold_metrics,
        {"posts": int(event_audit["posts"].sum()), "threads": int(len(threads))},
        args.output_dir / "research_dashboard.html",
    )
    _write_report(args.output_dir / "research_report.md", event_audit, threads, fold_metrics, model_summary)
    if (args.output_dir / "rumoureval_profile_summary.json").is_file():
        create_project_overview(args.output_dir)

    exact = int(event_audit["posts_with_exact_coordinate"].sum())
    total = int(event_audit["posts"].sum())
    print(f"Analysed {total:,} posts across {len(event_audit)} events and {len(threads):,} threads.")
    print(f"Exact-coordinate coverage: {exact:,}/{total:,} ({100 * exact / max(total, 1):.2f}%).")
    print("\nEvent-held-out model summary:")
    print(model_summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"\nWrote aggregate tables, report, figure, and dashboard to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
