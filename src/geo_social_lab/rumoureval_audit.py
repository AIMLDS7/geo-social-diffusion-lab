"""Aggregate RumourEval stance, archive-coverage, and PHEME-overlap audit.

Archives are read directly and never extracted. Tweet text and identifiers stay
in memory; written artifacts contain event and label aggregates only.
"""

from __future__ import annotations

import argparse
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from .dataset_audit import write_catalog
from .empirical import Post, _post_from_json, _thread_from_path
from .project_overview import create_project_overview


STANCE_CLASSES = ("support", "deny", "query", "comment")
VERACITY_CLASSES = ("true", "false", "unverified")
TASK_FILES = {
    "rumoureval-subtaskA-train.json": ("stance", "train"),
    "rumoureval-subtaskA-dev.json": ("stance", "development"),
    "rumoureval-subtaskB-train.json": ("veracity", "train"),
    "rumoureval-subtaskB-dev.json": ("veracity", "development"),
}


def _read_json(archive: tarfile.TarFile, member: tarfile.TarInfo) -> Any:
    stream = archive.extractfile(member)
    if stream is None:
        return None
    with stream:
        try:
            return json.load(stream)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None


def _load_annotations(archive: tarfile.TarFile, members: list[tarfile.TarInfo]) -> tuple[dict[str, str], dict[str, str], dict[str, Counter[str]], dict[str, Counter[str]]]:
    stance: dict[str, str] = {}
    veracity: dict[str, str] = {}
    stance_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    veracity_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    for member in members:
        spec = TASK_FILES.get(PurePosixPath(member.name).name)
        if not spec:
            continue
        data_type, split = spec
        obj = _read_json(archive, member)
        if not isinstance(obj, dict):
            continue
        target = stance if data_type == "stance" else veracity
        counts = stance_by_split if data_type == "stance" else veracity_by_split
        for post_id, raw_label in obj.items():
            label = str(raw_label).strip().casefold()
            target[str(post_id)] = label
            counts[split][label] += 1
    return stance, veracity, stance_by_split, veracity_by_split


def _empty_event(event: str) -> dict[str, Any]:
    return {
        "event": event,
        "threads": set(),
        "posts": 0,
        "source_posts": 0,
        "reply_posts": 0,
        "posts_with_text": 0,
        "posts_with_timestamp": 0,
        "posts_with_reply_parent": 0,
        "posts_with_exact_coordinate": 0,
        "posts_with_place": 0,
        "posts_with_profile_location_text": 0,
        "stance_labelled_posts": 0,
        "veracity_labelled_source_posts": 0,
        "stance_counts": Counter(),
        "veracity_counts": Counter(),
    }


def _read_rumoureval(archive: tarfile.TarFile) -> tuple[dict[str, Any], dict[str, Post], dict[str, str], dict[str, str], dict[str, Counter[str]], dict[str, Counter[str]]]:
    members = archive.getmembers()
    stance, veracity, stance_by_split, veracity_by_split = _load_annotations(archive, members)
    events: dict[str, dict[str, Any]] = {}
    posts_by_id: dict[str, Post] = {}
    post_event: dict[str, str] = {}
    seen_by_event: dict[str, set[str]] = defaultdict(set)
    for member in members:
        if not member.isfile() or not member.name.endswith(".json"):
            continue
        parts = PurePosixPath(member.name).parts
        if len(parts) < 6 or parts[1] != "rumoureval-data" or parts[4] not in {"source-tweet", "replies"}:
            continue
        event, thread_id, post_kind = parts[2], parts[3], parts[4]
        obj = _read_json(archive, member)
        if not isinstance(obj, dict):
            continue
        post = _post_from_json(obj)
        if post is None:
            continue
        event_row = events.setdefault(event, _empty_event(event))
        if post.post_id in seen_by_event[event]:
            continue
        seen_by_event[event].add(post.post_id)
        posts_by_id.setdefault(post.post_id, post)
        post_event.setdefault(post.post_id, event)
        event_row["threads"].add(thread_id)
        event_row["posts"] += 1
        event_row["source_posts" if post_kind == "source-tweet" else "reply_posts"] += 1
        event_row["posts_with_text"] += int(post.text_chars > 0)
        event_row["posts_with_timestamp"] += int(post.created_at is not None)
        event_row["posts_with_reply_parent"] += int(post.parent_id is not None)
        event_row["posts_with_exact_coordinate"] += int(post.exact_coordinate is not None)
        event_row["posts_with_place"] += int(post.has_place)
        event_row["posts_with_profile_location_text"] += int(post.has_profile_location_text)
        stance_label = stance.get(post.post_id)
        if stance_label:
            event_row["stance_labelled_posts"] += 1
            event_row["stance_counts"][stance_label] += 1
        veracity_label = veracity.get(post.post_id)
        if post_kind == "source-tweet" and veracity_label:
            event_row["veracity_labelled_source_posts"] += 1
            event_row["veracity_counts"][veracity_label] += 1

    return {
        "events": events,
        "post_event": post_event,
        "stance": stance,
        "veracity": veracity,
    }, posts_by_id, stance, veracity, stance_by_split, veracity_by_split


def _read_pheme_metadata(archive_path: Path) -> dict[str, Post]:
    posts: dict[str, Post] = {}
    with tarfile.open(archive_path, mode="r:*") as archive:
        for member in archive:
            parsed = _thread_from_path(member.name)
            if parsed is None or not member.isfile():
                continue
            _, _, relative = parsed
            if not (relative.endswith(".json") and (relative.startswith("source-tweets/") or relative.startswith("reactions/"))):
                continue
            obj = _read_json(archive, member)
            if not isinstance(obj, dict):
                continue
            post = _post_from_json(obj)
            if post is not None:
                posts.setdefault(post.post_id, post)
    return posts


def _label_counts(labels: dict[str, str], allowed: tuple[str, ...]) -> Counter[str]:
    counts = Counter(labels.values())
    return Counter({label: counts.get(label, 0) for label in allowed})


def audit_archives(rumoureval_archive: Path, pheme_archive: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not rumoureval_archive.is_file():
        raise FileNotFoundError(f"RumourEval archive not found: {rumoureval_archive}")
    if not pheme_archive.is_file():
        raise FileNotFoundError(f"PHEME archive not found: {pheme_archive}")
    with tarfile.open(rumoureval_archive, mode="r:*") as archive:
        parsed, rumoureval_posts, stance, veracity, stance_by_split, veracity_by_split = _read_rumoureval(archive)
    pheme_posts = _read_pheme_metadata(pheme_archive)

    event_rows: list[dict[str, Any]] = []
    all_stance_counts: Counter[str] = Counter()
    all_veracity_counts: Counter[str] = Counter()
    for event, raw in sorted(parsed["events"].items()):
        row = {key: value for key, value in raw.items() if key not in {"threads", "stance_counts", "veracity_counts"}}
        row["threads"] = len(raw["threads"])
        for label in STANCE_CLASSES:
            row[f"stance_{label}"] = int(raw["stance_counts"].get(label, 0))
        for label in VERACITY_CLASSES:
            row[f"veracity_{label}"] = int(raw["veracity_counts"].get(label, 0))
        all_stance_counts.update(raw["stance_counts"])
        all_veracity_counts.update(raw["veracity_counts"])
        event_rows.append(row)
    event_frame = pd.DataFrame(event_rows).sort_values("event").reset_index(drop=True)

    rumoureval_ids = set(rumoureval_posts)
    stance_ids = set(stance)
    matched_ids = rumoureval_ids.intersection(pheme_posts)
    stance_archive_ids = stance_ids.intersection(rumoureval_ids)
    stance_pheme_ids = stance_archive_ids.intersection(pheme_posts)
    matched_stance = [pheme_posts[post_id] for post_id in stance_pheme_ids]
    phemeposts = list(pheme_posts.values())
    totals = {
        "events": int(event_frame["event"].nunique()) if not event_frame.empty else 0,
        "threads": int(event_frame["threads"].sum()) if not event_frame.empty else 0,
        "posts": len(rumoureval_ids),
        "source_posts": int(event_frame["source_posts"].sum()) if not event_frame.empty else 0,
        "reply_posts": int(event_frame["reply_posts"].sum()) if not event_frame.empty else 0,
        "posts_with_text": int(event_frame["posts_with_text"].sum()) if not event_frame.empty else 0,
        "posts_with_timestamp": int(event_frame["posts_with_timestamp"].sum()) if not event_frame.empty else 0,
        "posts_with_reply_parent": int(event_frame["posts_with_reply_parent"].sum()) if not event_frame.empty else 0,
        "posts_with_exact_coordinate": int(event_frame["posts_with_exact_coordinate"].sum()) if not event_frame.empty else 0,
        "posts_with_place": int(event_frame["posts_with_place"].sum()) if not event_frame.empty else 0,
        "posts_with_profile_location_text": int(event_frame["posts_with_profile_location_text"].sum()) if not event_frame.empty else 0,
        "stance_annotation_ids": len(stance_ids),
        "stance_labelled_posts_in_archive": len(stance_archive_ids),
        "stance_annotations_missing_post_json": len(stance_ids - rumoureval_ids),
        "veracity_annotation_ids": len(veracity),
        "veracity_labelled_sources_in_archive": len(set(veracity).intersection(rumoureval_ids)),
        "pheme_posts": len(phemeposts),
        "pheme_overlap_posts": len(matched_ids),
        "stance_labelled_posts_overlapping_pheme": len(stance_pheme_ids),
        "pheme_stance_overlap_exact_coordinates": sum(post.exact_coordinate is not None for post in matched_stance),
        "pheme_stance_overlap_places": sum(post.has_place for post in matched_stance),
        "pheme_stance_overlap_profile_location_text": sum(post.has_profile_location_text for post in matched_stance),
    }
    summary = {
        "totals": totals,
        "stance_labels": {label: int(all_stance_counts.get(label, 0)) for label in STANCE_CLASSES},
        "veracity_labels": {label: int(all_veracity_counts.get(label, 0)) for label in VERACITY_CLASSES},
        "stance_split_counts": {split: {label: int(counts.get(label, 0)) for label in STANCE_CLASSES} for split, counts in stance_by_split.items()},
        "veracity_split_counts": {split: {label: int(counts.get(label, 0)) for label in VERACITY_CLASSES} for split, counts in veracity_by_split.items()},
        "pheme_posts_with_text": sum(post.text_chars > 0 for post in phemeposts),
        "stance_geo_denominator": len(matched_stance),
    }
    return event_frame, summary


def _percent(count: int, total: int) -> float:
    return 100 * count / total if total else 0.0


def _write_report(path: Path, event_frame: pd.DataFrame, summary: dict[str, Any]) -> None:
    totals = summary["totals"]
    stance_lines = "\n".join(
        f"| {label.title()} | {count:,} | {_percent(count, totals['stance_annotation_ids']):.1f}% |"
        for label, count in summary["stance_labels"].items()
    )
    veracity_lines = "\n".join(
        f"| {label.title()} | {count:,} | {_percent(count, totals['veracity_annotation_ids']):.1f}% |"
        for label, count in summary["veracity_labels"].items()
    )
    event_lines = "\n".join(
        f"| {row.event} | {int(row.threads):,} | {int(row.posts):,} | {int(row.stance_labelled_posts):,} | "
        f"{int(row.stance_support):,} / {int(row.stance_deny):,} / {int(row.stance_query):,} / {int(row.stance_comment):,} |"
        for row in event_frame.itertuples(index=False)
    )
    post_total = totals["posts"]
    overlap_total = totals["stance_labelled_posts_overlapping_pheme"]
    exact_overlap = totals["pheme_stance_overlap_exact_coordinates"]
    report = f"""# RumourEval stance and geo-social overlap audit

## Scope

This audit reads the official SemEval-2017 Task 8 training/development archive and the local PHEME veracity archive directly from their compressed files. It does not extract either archive. Tweet text, platform IDs, and coordinate values remain in memory and are not written to outputs.

## Archive coverage

- **{totals['events']} events**, **{totals['threads']:,} source threads**, and **{post_total:,} unique post JSON records** are present in the RumourEval training/development archive.
- **{totals['source_posts']:,} source posts** and **{totals['reply_posts']:,} replies** were parsed.
- Text is present for **{_percent(totals['posts_with_text'], post_total):.2f}%** of post records; timestamps parse for **{_percent(totals['posts_with_timestamp'], post_total):.2f}%**; reply-parent IDs are present for **{_percent(totals['posts_with_reply_parent'], post_total):.2f}%**.
- Exact points occur on **{totals['posts_with_exact_coordinate']:,} posts ({_percent(totals['posts_with_exact_coordinate'], post_total):.2f}%)**. Platform place fields occur on **{totals['posts_with_place']:,} ({_percent(totals['posts_with_place'], post_total):.2f}%)**. Self-reported profile location text occurs on **{totals['posts_with_profile_location_text']:,} ({_percent(totals['posts_with_profile_location_text'], post_total):.2f}%)** and is not treated as a geocode.

## Stance and veracity labels

Task A has **{totals['stance_annotation_ids']:,} annotation IDs**; **{totals['stance_labelled_posts_in_archive']:,}** match post JSON records in this archive and **{totals['stance_annotations_missing_post_json']:,}** do not. This distinction matters because a gold label file can refer to a post whose content is unavailable in the archive.

| Stance class | Annotation IDs | Share |
| --- | ---: | ---: |
{stance_lines}

Comments are the majority class. A stance prediction benchmark should report macro-F1 and per-class recall, not accuracy alone.

Task B provides **{totals['veracity_annotation_ids']:,} source-rumour veracity annotations**, of which **{totals['veracity_labelled_sources_in_archive']:,}** match a source post in the archive.

| Veracity class | Annotation IDs | Share |
| --- | ---: | ---: |
{veracity_lines}

## Event composition

| Event | Threads | Posts | Observed stance-labelled posts | Support / deny / query / comment |
| --- | ---: | ---: | ---: | --- |
{event_lines}

## Measured relationship to the PHEME archive

The two archives share **{totals['pheme_overlap_posts']:,} post IDs** out of {post_total:,} RumourEval post records. Of the stance-labelled post IDs with a RumourEval JSON record, **{overlap_total:,}** also occur in the local PHEME archive. This is direct evidence that the stance data and the PHEME geo-social archive are overlapping material, not independent datasets. A future validation split must group by event and must not treat a cross-archive match as an independent test sample.

Among those {overlap_total:,} shared stance-labelled posts, the PHEME archive has exact coordinates on **{exact_overlap:,} ({_percent(exact_overlap, overlap_total):.2f}%)**, platform place fields on **{totals['pheme_stance_overlap_places']:,} ({_percent(totals['pheme_stance_overlap_places'], overlap_total):.2f}%)**, and profile-location text on **{totals['pheme_stance_overlap_profile_location_text']:,} ({_percent(totals['pheme_stance_overlap_profile_location_text'], overlap_total):.2f}%)**. Profile text remains a separate, self-reported field. These rates describe archived metadata, not population location coverage.

## Interpretation

- RumourEval enables claim-related stance analysis; its labels are not political ideology, general agreement, or a full measure of polarisation.
- Sentiment and emotion labels are not supplied by these task files.
- Exact post coordinates are too sparse for a representative population map. Geography should be treated as an observed-data ablation with explicit missingness.
- This is a training/development audit. It does not use the test archive or claim generalisation to current platforms.
- Tweet contents, user handles, IDs, and coordinates are not exported. The archives remain under the ignored `data/raw/` directory.

Sources: [SemEval-2017 Task 8 data page](https://alt.qcri.org/semeval2017/task8/index.php?id=data-and-tools); [PHEME archive record](https://doi.org/10.6084/m9.figshare.6392078.v1).
"""
    path.write_text(report, encoding="utf-8")


def _write_figure(path: Path, summary: dict[str, Any]) -> None:
    totals = summary["totals"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    labels = [label.title() for label in STANCE_CLASSES]
    values = [summary["stance_labels"][label] for label in STANCE_CLASSES]
    colors = ["#2f7f8e", "#c45143", "#d48b2f", "#7773a8"]
    bars = axes[0].bar(labels, values, color=colors, width=0.68)
    axes[0].bar_label(bars, fmt="%d", padding=4, fontsize=9)
    axes[0].set_title("RumourEval stance annotations", loc="left", weight="bold")
    axes[0].set_ylabel("Posts with label")
    axes[0].grid(axis="y", color="#d9e1e6", linewidth=0.8)
    axes[0].set_axisbelow(True)
    axes[0].spines[["top", "right", "left"]].set_visible(False)

    denom = max(totals["stance_labelled_posts_overlapping_pheme"], 1)
    geo_labels = ["Exact point", "Platform place", "Profile location text"]
    geo_values = [
        _percent(totals["pheme_stance_overlap_exact_coordinates"], denom),
        _percent(totals["pheme_stance_overlap_places"], denom),
        _percent(totals["pheme_stance_overlap_profile_location_text"], denom),
    ]
    geo_colors = ["#2f7f8e", "#d48b2f", "#999da3"]
    geo_bars = axes[1].barh(geo_labels, geo_values, color=geo_colors, height=0.58)
    axes[1].bar_label(geo_bars, fmt="%.1f%%", padding=4, fontsize=9)
    axes[1].set_xlim(0, max(10, max(geo_values, default=0) * 1.24))
    axes[1].set_title("Location fields on shared stance posts", loc="left", weight="bold")
    axes[1].set_xlabel("Coverage among matched labelled posts")
    axes[1].grid(axis="x", color="#d9e1e6", linewidth=0.8)
    axes[1].set_axisbelow(True)
    axes[1].spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle("RumourEval × PHEME: annotation and observability", x=0.04, ha="left", fontsize=14, weight="bold")
    fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def write_outputs(output_dir: Path, event_frame: pd.DataFrame, summary: dict[str, Any], pheme_audit_path: Path | None = None) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "rumoureval_event_audit.csv"
    report_path = output_dir / "rumoureval_audit.md"
    figure_path = output_dir / "rumoureval_audit.png"
    summary_path = output_dir / "rumoureval_profile_summary.json"
    event_frame.to_csv(csv_path, index=False)
    _write_report(report_path, event_frame, summary)
    _write_figure(figure_path, summary)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    audit_path = pheme_audit_path or output_dir / "event_audit.csv"
    write_catalog(output_dir, audit_path, rumoureval_profile=summary)
    if (output_dir / "model_summary.csv").is_file() and (output_dir / "event_audit.csv").is_file():
        create_project_overview(output_dir)
    return csv_path, report_path, figure_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit RumourEval stance labels and matched PHEME geospatial coverage without exporting posts.")
    parser.add_argument("--archive", type=Path, default=Path("data/raw/semeval2017-task8-dataset.tar.bz2"), help="Official RumourEval training/development archive.")
    parser.add_argument("--pheme-archive", type=Path, default=Path("data/raw/PHEME_veracity.tar.bz2"), help="Local PHEME veracity archive for ID-overlap and geography coverage only.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    try:
        event_frame, summary = audit_archives(args.archive, args.pheme_archive)
    except (FileNotFoundError, tarfile.TarError, OSError) as error:
        parser.error(str(error))
    if event_frame.empty:
        parser.error("The archive was readable, but no RumourEval post JSON records were found.")
    csv_path, report_path, figure_path = write_outputs(args.output_dir, event_frame, summary)
    totals = summary["totals"]
    print(f"Audited {totals['posts']:,} unique RumourEval posts across {totals['events']} events.")
    print(f"Stance labels: {totals['stance_labelled_posts_in_archive']:,}/{totals['stance_annotation_ids']:,} annotation IDs matched post JSON.")
    print(f"Shared stance-labelled posts in PHEME: {totals['stance_labelled_posts_overlapping_pheme']:,}; exact coordinates: {totals['pheme_stance_overlap_exact_coordinates']:,}.")
    overview = f", {args.output_dir / 'project_overview.png'}" if (args.output_dir / "project_overview.png").is_file() else ""
    print(f"Wrote {csv_path.resolve()}, {report_path.resolve()}, {figure_path.resolve()}{overview}, and updated the dataset suitability catalog.")


if __name__ == "__main__":
    main()
