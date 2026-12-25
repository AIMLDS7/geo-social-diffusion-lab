"""Evidence-backed dataset comparison and privacy-conscious CSV profiling."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


DATASETS: list[dict[str, str]] = [
    {
        "dataset": "PHEME veracity archive",
        "scale": "9 events; 104,582 archived posts and 6,425 threads in this repository's audit",
        "text": "Tweet text in the local archive; never exported by this project",
        "time": "Created-at timestamp present for all posts in the local audit",
        "geography": "2.39% exact points; 4.24% place labels; 71.04% profile-location text (not geocoded)",
        "interaction": "Reply-parent field on 93.62% of posts; conversation threads",
        "labels": "Rumour/non-rumour; true/false/unverified for rumour threads; no stance labels",
        "emotion": "No emotion annotations documented",
        "access": "Public Figshare archive; tweet-content rights remain with Twitter",
        "best_fit": "Temporal conversation-growth baseline and archive coverage audit",
        "main_gap": "No stance/ideology labels; exact-coordinate coverage is sparse and selected",
        "source": "https://doi.org/10.6084/m9.figshare.6392078.v1",
    },
    {
        "dataset": "RumourEval 2017",
        "scale": "297 source tweets and 7,100 discussion tweets across 8 breaking-news events (as reported in the task paper)",
        "text": "Conversation posts are the stance-classification inputs; inspect the downloaded release schema",
        "time": "Timestamp-field coverage not specified on the task download page",
        "geography": "Point/place coverage not specified on the task download page",
        "interaction": "Tree-structured source and reply conversations",
        "labels": "Support/deny/query/comment at post level; true/false/unverified at rumour level",
        "emotion": "No emotion labels documented",
        "access": "Official train/development and test archives are linked by SemEval",
        "best_fit": "Claim-related stance and conversation structure",
        "main_gap": "Geographic coverage is unverified; stance toward a rumour is not broad political ideology",
        "source": "https://alt.qcri.org/semeval2017/task8/index.php?id=data-and-tools; https://aclanthology.org/S19-2147.pdf",
    },
    {
        "dataset": "TBCOV",
        "scale": "More than 2 billion multilingual COVID-19 tweet records from 218 countries",
        "text": "Base release includes IDs and derived text features; full tweet content requires hydration",
        "time": "UTC tweet timestamp documented",
        "geography": "GPS coordinate, place bounding-box, and resolved admin-place fields documented; exact-point share must be audited",
        "interaction": "User, reply-parent, retweet-parent, and quote-parent IDs documented",
        "labels": "Sentiment polarity only; no claim-level stance label documented",
        "emotion": "Sentiment polarity is present; discrete emotion labels are not documented",
        "access": "Large dehydrated release; provided hydrator uses Twitter APIs, so current access must be checked",
        "best_fit": "Large-scale time/space/interaction and sentiment ablations",
        "main_gap": "Hydration burden; sentiment is not stance or emotion; COVID-only domain",
        "source": "https://github.com/CrisisComputing/TBCOV; https://arxiv.org/abs/2110.03664",
    },
    {
        "dataset": "MuMiN",
        "scale": "21.6M tweets, 26,048 threads, 12,914 fact-checked claims, 41 languages",
        "text": "Tweet nodes and optional text/image embeddings; compilation uses available platform data",
        "time": "Dataset spans a decade; exact tweet-time completeness needs a schema audit",
        "geography": "Geolocation is not documented in the dataset overview; treat coverage as unknown",
        "interaction": "Heterogeneous graph with tweet, user, claim, and relation nodes/edges",
        "labels": "Factual/misinformation claim verdicts; no post-level stance labels documented",
        "emotion": "No emotion labels documented",
        "access": "Python package compiles data using a Twitter API bearer token; images/timelines are optional extras",
        "best_fit": "Claim-veracity prediction and heterogeneous graph methods",
        "main_gap": "API access required; geospatial suitability is unverified; veracity is not polarisation",
        "source": "https://mumin-dataset.github.io/; https://mumin-dataset.github.io/gettingstarted/",
    },
    {
        "dataset": "SoSItalyT4",
        "scale": "About 5.6K tweets across four Italian disaster events",
        "text": "CSV release includes tweet text",
        "time": "Time field listed in the release description",
        "geography": "Geo-location fields listed; point precision and coverage need direct audit",
        "interaction": "Reply/retweet network is not described in the release summary",
        "labels": "Damage / no-damage / not-relevant information labels; no stance labels",
        "emotion": "No emotion labels documented",
        "access": "Small public dataset archive linked by CrisisLex",
        "best_fit": "Small event-level GeoAI and crisis-information-type benchmark",
        "main_gap": "No documented conversation network or polarisation labels; small domain-specific sample",
        "source": "https://www.crisislex.org/data-collections.html",
    },
]


ALIASES: dict[str, tuple[str, ...]] = {
    "post_id": ("tweet_id", "post_id", "id_str", "status_id", "id"),
    "user_id": ("user_id", "author_id", "account_id", "user"),
    "event": ("event", "event_id", "crisis", "topic"),
    "text": ("text", "full_text", "tweet_text", "content", "message", "body"),
    "timestamp": ("created_at", "date_time", "timestamp", "posted_at", "created", "time"),
    "latitude": ("latitude", "lat", "geo_lat", "latitude_deg"),
    "longitude": ("longitude", "lon", "lng", "geo_lon", "longitude_deg"),
    "coordinates": ("coordinates", "geo_coordinates", "geo_coordinates_lat_lon", "point"),
    "place": ("place", "place_name", "place_id", "place_full_name", "place_label", "geo_city", "place_city"),
    "profile_location": ("profile_location", "user_location", "user_loc_city", "user_location_text"),
    "reply_parent": ("reply_parent", "in_reply_to_status_id", "in_reply_to_id", "reply_to_id", "reply_parent_id", "parent_id"),
    "retweet_parent": ("retweet_parent", "retweeted_id", "retweet_id", "retweeted_status_id"),
    "quote_parent": ("quote_parent", "quoted_id", "quote_id", "quoted_status_id"),
    "stance_label": ("stance_label", "stance", "sdcq", "support_label"),
    "emotion_label": ("emotion_label", "emotion", "emotion_class"),
    "sentiment_label": ("sentiment_label", "sentiment", "polarity"),
    "veracity_label": ("veracity_label", "veracity", "truth_label", "true_label"),
    "rumour_label": ("is_rumour", "is_rumor", "rumour_label", "rumor_label"),
}

LABEL_FIELDS = ("stance_label", "emotion_label", "sentiment_label", "veracity_label", "rumour_label")


def _norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def infer_mapping(columns: list[str], overrides: dict[str, str] | None = None) -> dict[str, str | None]:
    overrides = overrides or {}
    by_normalized = {_norm(column): column for column in columns}
    mapping: dict[str, str | None] = {}
    for canonical, aliases in ALIASES.items():
        if canonical in overrides:
            requested = overrides[canonical]
            if requested not in columns:
                raise ValueError(f"Schema maps {canonical!r} to missing column {requested!r}.")
            mapping[canonical] = requested
            continue
        mapping[canonical] = next((by_normalized[_norm(alias)] for alias in aliases if _norm(alias) in by_normalized), None)
    unknown_keys = set(overrides) - set(ALIASES)
    if unknown_keys:
        raise ValueError(f"Unknown canonical schema fields: {', '.join(sorted(unknown_keys))}")
    return mapping


def _filled(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("").str.strip().ne("")


def profile_csv(path: Path, schema: dict[str, str] | None = None, dataset_name: str | None = None) -> dict[str, Any]:
    """Stream a CSV and return aggregate field coverage only; never export row values."""
    if not path.is_file():
        raise FileNotFoundError(f"CSV not found: {path}. The profiler does not create input files; use a CSV that already exists.")
    header = list(pd.read_csv(path, nrows=0).columns)
    mapping = infer_mapping(header, schema)
    usecols = sorted({column for column in mapping.values() if column is not None})
    if not usecols:
        raise ValueError("No recognised or mapped columns were found in this CSV.")

    counts: dict[str, int] = {}
    label_values: dict[str, set[str]] = {field: set() for field in LABEL_FIELDS}
    label_cardinality_capped: dict[str, bool] = {field: False for field in LABEL_FIELDS}
    event_values: set[str] = set()
    event_count_capped = False
    chunks = pd.read_csv(path, usecols=usecols, dtype="string", keep_default_na=False, chunksize=100_000)
    for frame in chunks:
        counts["rows"] = counts.get("rows", 0) + len(frame)
        for field in mapping:
            column = mapping.get(field)
            if column:
                key = f"{field}_nonempty"
                counts[key] = counts.get(key, 0) + int(_filled(frame[column]).sum())
        event_column = mapping.get("event")
        if event_column and not event_count_capped:
            event_values.update(value for value in frame[event_column].astype(str).str.strip().unique() if value)
            if len(event_values) > 1000:
                event_values.clear()
                event_count_capped = True

        time_column = mapping.get("timestamp")
        if time_column:
            parsed = pd.to_datetime(frame[time_column].replace("", pd.NA), utc=True, errors="coerce")
            counts["timestamp_parseable"] = counts.get("timestamp_parseable", 0) + int(parsed.notna().sum())

        lat_column, lon_column = mapping.get("latitude"), mapping.get("longitude")
        if lat_column and lon_column:
            lat = pd.to_numeric(frame[lat_column], errors="coerce")
            lon = pd.to_numeric(frame[lon_column], errors="coerce")
            valid = lat.between(-90, 90) & lon.between(-180, 180)
            counts["valid_latlon"] = counts.get("valid_latlon", 0) + int(valid.sum())
            counts["invalid_or_missing_latlon"] = counts.get("invalid_or_missing_latlon", 0) + int((~valid).sum())

        for field in LABEL_FIELDS:
            column = mapping.get(field)
            if column and not label_cardinality_capped[field]:
                for value in frame.loc[_filled(frame[column]), column].astype(str).str.strip().unique():
                    label_values[field].add(value)
                    if len(label_values[field]) > 1000:
                        label_cardinality_capped[field] = True
                        label_values[field].clear()
                        break

    rows = int(counts.get("rows", 0))
    field_rates: dict[str, float | None] = {}
    for field in mapping:
        field_rates[field] = (counts.get(f"{field}_nonempty", 0) / rows) if mapping.get(field) and rows else None
    field_rates["valid_latlon"] = (counts.get("valid_latlon", 0) / rows) if mapping.get("latitude") and mapping.get("longitude") and rows else None
    field_rates["timestamp_parseable"] = (counts["timestamp_parseable"] / rows) if mapping.get("timestamp") and rows else None

    recommendations: list[str] = []
    if not mapping.get("stance_label"):
        recommendations.append("No explicit stance column was detected. This file alone cannot evaluate support, denial, or political polarisation.")
    if not mapping.get("emotion_label"):
        recommendations.append("No explicit emotion column was detected. Sentiment polarity, if present, is not an emotion annotation.")
    if not mapping.get("reply_parent") and not mapping.get("retweet_parent") and not mapping.get("quote_parent"):
        recommendations.append("No reply, retweet, or quote-parent column was detected; network diffusion cannot be reconstructed from these fields.")
    geo_rate = field_rates["valid_latlon"]
    if geo_rate is None and not mapping.get("coordinates") and not mapping.get("place"):
        recommendations.append("No direct coordinate or platform-place column was detected. Profile location text is not a substitute for post geolocation.")
    elif geo_rate is not None and geo_rate < 0.05:
        recommendations.append("Fewer than 5% of rows have a valid explicit latitude/longitude pair; treat mapped points as a selected subset and avoid fine-grained population claims.")

    return {
        "dataset_name": dataset_name or path.stem,
        "path": str(path.resolve()),
        "file_bytes": path.stat().st_size,
        "rows": rows,
        "event_count": "more than 1,000" if event_count_capped else len(event_values),
        "mapping": mapping,
        "field_rates": field_rates,
        "counts": dict(counts),
        # Report only cardinality, never label strings: a mistaken mapping must not leak row content.
        "label_category_counts": {
            field: ("more than 1,000" if label_cardinality_capped[field] else len(values))
            for field, values in label_values.items() if mapping.get(field)
        },
        "recommendations": recommendations,
    }


def write_profile_report(profile: dict[str, Any], output: Path) -> None:
    rates = profile["field_rates"]
    mapping_rows = "\n".join(
        f"| `{field}` | {column or 'Not detected'} | {('—' if rates.get(field) is None else f'{100 * rates[field]:.2f}%')} |"
        for field, column in profile["mapping"].items()
        if field in {"post_id", "user_id", "event", "text", "timestamp", "latitude", "longitude", "coordinates", "place", "profile_location", "reply_parent", "retweet_parent", "quote_parent", *LABEL_FIELDS}
    )
    if rates.get("valid_latlon") is not None:
        mapping_rows += f"\n| `valid_latlon` | `{profile['mapping']['latitude']}` + `{profile['mapping']['longitude']}` | {100 * rates['valid_latlon']:.2f}% |"
    if rates.get("timestamp_parseable") is not None:
        mapping_rows += f"\n| `timestamp_parseable` | `{profile['mapping']['timestamp']}` | {100 * rates['timestamp_parseable']:.2f}% |"
    labels = [f"- `{field}`: {count} distinct non-empty categories" for field, count in profile["label_category_counts"].items()]
    label_text = "\n".join(labels) if labels else "No label columns were detected."
    recommendations = "\n".join(f"- {item}" for item in profile["recommendations"]) or "- No missing core field was detected by the schema profile; semantics and annotation quality still need human review."
    event_count = profile["event_count"]
    event_count_text = event_count if isinstance(event_count, str) else f"{event_count:,}"
    body = f"""# Local dataset profile: {profile['dataset_name']}

This report was computed locally from `{Path(profile['path']).name}`. It contains aggregate counts and the detected schema mapping only; no post text, identifiers, coordinates, or row samples are exported.

- Rows: **{profile['rows']:,}**
- Event values: **{event_count_text}**
- File size: **{profile['file_bytes']:,} bytes**

## Detected fields and coverage

| Canonical field | Input column | Non-empty / valid rows |
| --- | --- | ---: |
{mapping_rows}

For `latitude` and `longitude`, the table reports non-empty-field coverage. The separate `valid_latlon` rate counts rows whose pair is numeric and within geographic bounds. Label values are intentionally omitted; only distinct-category counts are shown.

Coordinate validation requires explicit separate latitude and longitude columns. A combined coordinate field is reported as present but is not decoded because axis order and precision need an explicit schema.

## Label categories

{label_text}

## Audit notes

{recommendations}

This is a schema and coverage audit, not a quality certificate. It cannot verify whether a label means stance, veracity, sentiment, or emotion; those definitions must come from the dataset documentation and annotation protocol.
"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(body, encoding="utf-8")


def write_catalog(
    output_dir: Path,
    pheme_audit_path: Path | None = None,
    rumoureval_profile: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    records = [dict(record) for record in DATASETS]
    if pheme_audit_path and pheme_audit_path.is_file():
        event_audit = pd.read_csv(pheme_audit_path)
        posts = int(event_audit["posts"].sum())
        gps = int(event_audit["posts_with_exact_coordinate"].sum())
        places = int(event_audit["posts_with_place"].sum())
        profile = int(event_audit["posts_with_profile_location_text"].sum())
        reply = int(event_audit["posts_with_reply_parent"].sum())
        match = records[0]
        match["scale"] = f"{int(event_audit['event'].nunique())} events; {posts:,} posts and {int(event_audit['threads'].sum()):,} threads in this local audit"
        match["geography"] = f"{100 * gps / posts:.2f}% exact points; {100 * places / posts:.2f}% place labels; {100 * profile / posts:.2f}% profile-location text (not geocoded)"
        match["interaction"] = f"Reply-parent field on {100 * reply / posts:.2f}% of posts; conversation threads"
    measured_note = ""
    recommendation = (
        "Do not merge these datasets by topic or date alone. A defensible next candidate is RumourEval's stance-labeled conversation subset, contingent on an ID-level overlap and geolocation audit against PHEME. If overlap or location evidence is insufficient, keep the stance and geo analyses as separate benchmarks and state that limitation."
    )
    if rumoureval_profile:
        totals = rumoureval_profile["totals"]
        stance_labels = rumoureval_profile["stance_labels"]
        match = records[1]
        post_count = totals["posts"]
        match["scale"] = (
            f"Training/development archive: {totals['events']} events; {totals['threads']:,} threads; {post_count:,} unique post JSON records; "
            f"{totals['stance_labelled_posts_in_archive']:,} observed stance-labelled posts"
        )
        match["text"] = f"Text present on {100 * totals['posts_with_text'] / max(post_count, 1):.2f}% of archived posts"
        match["time"] = f"Timestamp parsed on {100 * totals['posts_with_timestamp'] / max(post_count, 1):.2f}% of archived posts"
        match["geography"] = (
            f"{100 * totals['posts_with_exact_coordinate'] / max(post_count, 1):.2f}% exact points; "
            f"{100 * totals['posts_with_place'] / max(post_count, 1):.2f}% platform places; "
            f"{100 * totals['posts_with_profile_location_text'] / max(post_count, 1):.2f}% profile-location text"
        )
        match["interaction"] = (
            f"{totals['reply_posts']:,} reply posts; reply-parent field on "
            f"{100 * totals['posts_with_reply_parent'] / max(post_count, 1):.2f}% of posts; "
            f"{totals['pheme_overlap_posts']:,} post IDs match the local PHEME archive"
        )
        match["labels"] = (
            f"Support {stance_labels['support']:,}; deny {stance_labels['deny']:,}; query {stance_labels['query']:,}; "
            f"comment {stance_labels['comment']:,}; {totals['veracity_annotation_ids']:,} source-veracity annotations"
        )
        match["best_fit"] = "Claim-related stance analysis linked to PHEME conversation and location metadata"
        match["main_gap"] = (
            f"Only {totals['pheme_stance_overlap_exact_coordinates']:,}/{totals['stance_labelled_posts_overlapping_pheme']:,} "
            "shared stance-labelled posts have an exact point in PHEME; no emotion or ideology labels"
        )
        measured_note = (
            f"- **Measured RumourEval/PHEME link:** {totals['pheme_overlap_posts']:,} of {post_count:,} RumourEval post IDs "
            f"occur in the local PHEME archive. {totals['stance_labelled_posts_overlapping_pheme']:,} shared posts have a stance label; "
            f"{totals['pheme_stance_overlap_exact_coordinates']:,} of those have an exact point in PHEME. These archives are overlapping material, "
            "so a cross-archive match is not an independent test sample.\n"
        )
        recommendation = (
            "Treat RumourEval as stance annotation over overlapping PHEME conversation material, not as an independent benchmark. "
            "Use event-held-out evaluation and keep geography as an observed-data ablation: the matched stance subset has sparse exact points. "
            "Report stance toward a claim separately from ideology or polarisation."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "dataset_suitability.csv"
    md_path = output_dir / "dataset_suitability.md"
    frame = pd.DataFrame(records)
    frame.to_csv(csv_path, index=False)
    lines = [
        "# Dataset suitability audit",
        "",
        "This is an evidence matrix, not a single leaderboard score. Unknown or undocumented fields remain explicit because a dataset name or scale does not establish that a modality is available or representative.",
        "",
        "| Candidate | Strongest fit | Text / time | Geography | Interaction | Labels | Access and main gap |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in records:
        access_gap = f"{row['access']}. Gap: {row['main_gap']}"
        lines.append(
            f"| [{row['dataset']}]({row['source'].split('; ')[0]}) | {row['best_fit']} | {row['text']} / {row['time']} | {row['geography']} | {row['interaction']} | {row['labels']} | {access_gap} |"
        )
    lines.extend(
        [
            "",
            "## Reading the comparison",
            "",
            "- **RumourEval 2017** supplies support/deny/query/comment labels for stance toward a claim, not a person's political ideology. Its training/development archive is profiled from local files when available.",
            *([measured_note.rstrip()] if measured_note else []),
            "- **TBCOV** documents time, reply/retweet/quote identifiers, geospatial fields, and sentiment. Its base release requires tweet hydration for full text; sentiment is not stance, and the archive is large and COVID-specific.",
            "- **MuMiN** offers a large heterogeneous fact-checked claim graph and optional image/timeline data. Compiling it requires a Twitter API bearer token, and the official overview does not establish geolocation coverage.",
            "- **SoSItalyT4** is a small crisis corpus with text, event labels, time, and geo-location fields, but its release description does not specify reply-network coverage.",
            "- **PHEME** remains the fully profiled baseline in this repository. It supports conversation growth analysis but does not measure stance or polarisation, and its exact coordinates are sparse.",
            "",
            "## Recommendation",
            "",
            recommendation,
            "",
            "The `python -m geo_social_lab.dataset_audit file` command profiles a local CSV using detected or user-mapped columns. It reports aggregate coverage and never exports row samples.",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare public social datasets or profile a local CSV without exporting rows.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    catalog = subparsers.add_parser("catalog", help="Write the source-backed public dataset suitability matrix.")
    catalog.add_argument("--output-dir", type=Path, default=Path("outputs"))
    catalog.add_argument("--pheme-audit", type=Path, default=Path("outputs/event_audit.csv"))
    catalog.add_argument("--rumoureval-summary", type=Path, default=Path("outputs/rumoureval_profile_summary.json"))
    file_parser = subparsers.add_parser("file", help="Audit aggregate field coverage in a local CSV.")
    file_parser.add_argument("input", type=Path)
    file_parser.add_argument("--schema", type=Path, help="JSON mapping from canonical field names to exact CSV column names.")
    file_parser.add_argument("--name", help="Friendly dataset name for the report.")
    file_parser.add_argument("--output", type=Path, help="Report path; defaults to outputs/<input>_profile.md.")
    args = parser.parse_args()

    if args.command == "catalog":
        rumoureval_profile = None
        if args.rumoureval_summary.is_file():
            rumoureval_profile = json.loads(args.rumoureval_summary.read_text(encoding="utf-8"))
        csv_path, md_path = write_catalog(args.output_dir, args.pheme_audit, rumoureval_profile)
        print(f"Wrote {csv_path.resolve()} and {md_path.resolve()}")
        return

    schema: dict[str, str] = {}
    if args.schema:
        schema_obj = json.loads(args.schema.read_text(encoding="utf-8"))
        if not isinstance(schema_obj, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in schema_obj.items()):
            parser.error("--schema must be a JSON object mapping canonical field names to column names.")
        schema = schema_obj
    try:
        profile = profile_csv(args.input, schema, args.name)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        parser.error(str(error))
    output = args.output or Path("outputs") / f"{args.input.stem}_profile.md"
    write_profile_report(profile, output)
    print(f"Profiled {profile['rows']:,} rows locally; wrote aggregate report to {output.resolve()}")


if __name__ == "__main__":
    main()
