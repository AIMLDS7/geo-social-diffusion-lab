"""Privacy-conscious ingestion and feature extraction for the PHEME archive.

Tweet text and identifiers are held in memory only. Exported tables contain
event-level aggregates and anonymised thread summaries, never tweet contents,
coordinates, handles, or platform identifiers.
"""

from __future__ import annotations

import json
import math
import re
import tarfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any, Iterator

import numpy as np
import pandas as pd


@dataclass
class Post:
    post_id: str
    author_id: str | None
    created_at: datetime | None
    parent_id: str | None
    exact_coordinate: tuple[float, float] | None
    has_place: bool
    has_profile_location_text: bool
    text_chars: int
    word_count: int
    url_count: int
    hashtag_count: int
    mention_count: int
    question_count: int
    exclamation_count: int


@dataclass
class Thread:
    event: str
    thread_id: str
    is_rumour: bool
    annotation: dict[str, Any] = field(default_factory=dict)
    root_id: str | None = None
    posts: list[Post] = field(default_factory=list)


def _as_id(value: Any) -> str | None:
    return None if value is None else str(value)


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    for pattern in ("%a %b %d %H:%M:%S %z %Y", "%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            parsed = datetime.strptime(value, pattern)
            return parsed.astimezone(timezone.utc)
        except ValueError:
            continue
    return None


def _coordinate(obj: dict[str, Any]) -> tuple[float, float] | None:
    """Return longitude/latitude only for an explicit tweet point."""
    value = obj.get("coordinates")
    if isinstance(value, dict) and isinstance(value.get("coordinates"), (list, tuple)):
        pair = value["coordinates"]
        if len(pair) >= 2:
            try:
                lon, lat = float(pair[0]), float(pair[1])
            except (TypeError, ValueError):
                lon, lat = math.inf, math.inf
            if math.isfinite(lon) and math.isfinite(lat) and -180 <= lon <= 180 and -90 <= lat <= 90:
                return lon, lat
    value = obj.get("geo")
    if isinstance(value, dict) and isinstance(value.get("coordinates"), (list, tuple)):
        pair = value["coordinates"]
        # Twitter's legacy `geo` field stores latitude before longitude.
        if len(pair) >= 2:
            try:
                lat, lon = float(pair[0]), float(pair[1])
            except (TypeError, ValueError):
                lat, lon = math.inf, math.inf
            if math.isfinite(lon) and math.isfinite(lat) and -180 <= lon <= 180 and -90 <= lat <= 90:
                return lon, lat
    return None


def _post_from_json(obj: dict[str, Any]) -> Post | None:
    post_id = _as_id(obj.get("id_str", obj.get("id")))
    if post_id is None:
        return None
    user = obj.get("user") if isinstance(obj.get("user"), dict) else {}
    extended = obj.get("extended_tweet") if isinstance(obj.get("extended_tweet"), dict) else {}
    text = obj.get("full_text") or extended.get("full_text") or obj.get("text") or ""
    entities = obj.get("entities") if isinstance(obj.get("entities"), dict) else {}
    place = obj.get("place") if isinstance(obj.get("place"), dict) else {}
    return Post(
        post_id=post_id,
        author_id=_as_id(user.get("id_str", user.get("id"))),
        created_at=_parse_time(obj.get("created_at")),
        parent_id=_as_id(obj.get("in_reply_to_status_id_str", obj.get("in_reply_to_status_id"))),
        exact_coordinate=_coordinate(obj),
        has_place=bool(place.get("full_name") or place.get("id")),
        has_profile_location_text=bool(str(user.get("location") or "").strip()),
        text_chars=len(text),
        word_count=len(re.findall(r"\w+", text, flags=re.UNICODE)),
        url_count=len(entities.get("urls") or []),
        hashtag_count=len(entities.get("hashtags") or []),
        mention_count=len(entities.get("user_mentions") or []),
        question_count=text.count("?"),
        exclamation_count=text.count("!"),
    )


def _thread_from_path(path: str) -> tuple[tuple[str, str], bool, str] | None:
    parts = PurePosixPath(path).parts
    if len(parts) < 5 or parts[0] != "all-rnr-annotated-threads":
        return None
    event_folder, class_folder, thread_id = parts[1], parts[2], parts[3]
    if class_folder not in {"rumours", "non-rumours"}:
        return None
    event = event_folder.removesuffix("-all-rnr-threads")
    return (event, thread_id), class_folder == "rumours", "/".join(parts[4:])


def load_pheme_archive(archive_path: str) -> tuple[list[Thread], dict[str, dict[str, int]]]:
    """Read the official PHEME tar archive without extracting tweet objects."""
    threads: dict[tuple[str, str], Thread] = {}
    audit: dict[str, Counter[str]] = defaultdict(Counter)
    with tarfile.open(archive_path, mode="r:*") as archive:
        for member in archive:
            parsed_path = _thread_from_path(member.name)
            if parsed_path is None or not member.isfile():
                continue
            key, is_rumour, relative = parsed_path
            leaf = PurePosixPath(relative).name
            if leaf.startswith("._"):
                continue
            thread = threads.setdefault(key, Thread(event=key[0], thread_id=key[1], is_rumour=is_rumour))
            if is_rumour != thread.is_rumour:
                continue
            if not (relative.endswith(".json") and (relative.startswith("source-tweets/") or relative.startswith("reactions/") or relative == "annotation.json")):
                continue
            handle = archive.extractfile(member)
            if handle is None:
                continue
            try:
                with handle:
                    obj = json.load(handle)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if not isinstance(obj, dict):
                continue
            if relative == "annotation.json":
                thread.annotation = obj if isinstance(obj, dict) else {}
                continue
            post = _post_from_json(obj)
            if post is None:
                continue
            if relative.startswith("source-tweets/"):
                thread.root_id = post.post_id
            thread.posts.append(post)

    thread_rows: list[dict[str, Any]] = []
    for thread in sorted(threads.values(), key=lambda item: (item.event, item.thread_id)):
        # Deduplicate any archive artefacts by platform ID before deriving features.
        unique_posts: dict[str, Post] = {post.post_id: post for post in thread.posts}
        posts = list(unique_posts.values())
        if not posts:
            continue
        row = _thread_features(thread, posts)
        if row is not None:
            thread_rows.append(row)
        counts = audit[thread.event]
        counts["threads"] += 1
        counts["rumour_threads" if thread.is_rumour else "nonrumour_threads"] += 1
        if thread.is_rumour:
            counts[f"veracity_{_veracity(thread.annotation)}_threads"] += 1
        for post in posts:
            counts["posts"] += 1
            counts["posts_with_text"] += int(post.text_chars > 0)
            counts["posts_with_timestamp"] += int(post.created_at is not None)
            counts["posts_with_exact_coordinate"] += int(post.exact_coordinate is not None)
            counts["posts_with_place"] += int(post.has_place)
            counts["posts_with_profile_location_text"] += int(post.has_profile_location_text)
            counts["posts_with_reply_parent"] += int(post.parent_id is not None)
            counts["rumour_posts" if thread.is_rumour else "nonrumour_posts"] += 1
    return thread_rows, {event: dict(counts) for event, counts in sorted(audit.items())}


def _veracity(annotation: dict[str, Any]) -> str:
    if not annotation:
        return "unverified"
    truth = str(annotation.get("true", "")).strip().lower()
    misinformation = str(annotation.get("misinformation", "")).strip().lower()
    if truth in {"1", "true"} and misinformation not in {"1", "true"}:
        return "true"
    if misinformation in {"1", "true"} and truth not in {"1", "true"}:
        return "false"
    return "unverified"


def _haversine_km(left: tuple[float, float], right: tuple[float, float]) -> float:
    lon1, lat1 = map(math.radians, left)
    lon2, lat2 = map(math.radians, right)
    dlon, dlat = lon2 - lon1, lat2 - lat1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 6371.0088 * 2 * math.asin(min(1.0, math.sqrt(a)))


def _thread_features(thread: Thread, posts: list[Post]) -> dict[str, Any] | None:
    by_id = {post.post_id: post for post in posts}
    root = by_id.get(thread.root_id or "")
    if root is None:
        root = min((post for post in posts if post.created_at is not None), key=lambda post: post.created_at, default=None)
    if root is None or root.created_at is None:
        return None

    timed = [post for post in posts if post.created_at is not None]
    offsets = {post.post_id: (post.created_at - root.created_at).total_seconds() / 60 for post in timed}
    nonroot = [post for post in posts if post.post_id != root.post_id]
    replies = [post for post in nonroot if post.post_id in offsets and offsets[post.post_id] >= 0]
    early_15 = [post for post in replies if offsets[post.post_id] <= 15]
    early_60 = [post for post in replies if offsets[post.post_id] <= 60]
    early_ids = {root.post_id, *(post.post_id for post in early_60)}
    author_counts = Counter(post.author_id for post in early_60 if post.author_id is not None)
    author_total = sum(author_counts.values())
    concentration = sum((count / author_total) ** 2 for count in author_counts.values()) if author_total else 0.0
    # A reply arriving after the forecast origin is censored at 60 minutes.
    first_reply_min = min((offsets[post.post_id] for post in early_60), default=60.0)

    final_depths: dict[str, int] = {root.post_id: 0}
    unresolved = [post for post in sorted(replies, key=lambda item: offsets.get(item.post_id, math.inf))]
    for _ in range(len(unresolved) + 1):
        next_round: list[Post] = []
        changed = False
        for post in unresolved:
            if post.parent_id in final_depths:
                final_depths[post.post_id] = final_depths[post.parent_id] + 1  # type: ignore[index]
                changed = True
            elif post.parent_id not in by_id:
                final_depths[post.post_id] = 1
                changed = True
            else:
                next_round.append(post)
        unresolved = next_round
        if not changed or not unresolved:
            break
    max_depth = max(final_depths.values(), default=0)

    # Build forecast-time depth using only posts that existed by minute 60.
    early_depths: dict[str, int] = {root.post_id: 0}
    for post in sorted(early_60, key=lambda item: offsets.get(item.post_id, math.inf)):
        if post.parent_id in early_depths:
            early_depths[post.post_id] = early_depths[post.parent_id] + 1  # type: ignore[index]
        else:
            # Missing or post-origin parents are not followed into the future.
            early_depths[post.post_id] = 1

    early_geo = [post for post in early_60 if post.exact_coordinate is not None]
    place_early = sum(post.has_place for post in early_60)
    distance_edges_60m = []
    observed_parent = 0
    for post in nonroot:
        if post.parent_id in by_id:
            observed_parent += 1
            parent = by_id[post.parent_id]
            parent_offset = offsets.get(parent.post_id)
            if (
                post.post_id in early_ids
                and parent_offset is not None
                and 0 <= parent_offset <= 60
                and post.exact_coordinate is not None
                and parent.exact_coordinate is not None
            ):
                distance_edges_60m.append(_haversine_km(parent.exact_coordinate, post.exact_coordinate))

    text = {
        "root_chars": root.text_chars,
        "root_words": root.word_count,
        "root_urls": root.url_count,
        "root_hashtags": root.hashtag_count,
        "root_mentions": root.mention_count,
        "root_questions": root.question_count,
        "root_exclamations": root.exclamation_count,
    }
    label = "rumour" if thread.is_rumour else "non-rumour"
    return {
        "event": thread.event,
        "thread_type": label,
        "veracity": _veracity(thread.annotation) if thread.is_rumour else "not_applicable",
        "total_posts": len(posts),
        "total_replies": len(nonroot),
        "log_total_posts": float(np.log1p(len(posts))),
        "timestamped_posts": len(timed),
        "thread_span_hours": (max(post.created_at for post in timed) - min(post.created_at for post in timed)).total_seconds() / 3600,
        "unique_authors": len({post.author_id for post in posts if post.author_id is not None}),
        "reply_parent_observed": observed_parent,
        "root_exact_coordinate": int(root.exact_coordinate is not None),
        "any_exact_coordinate": int(any(post.exact_coordinate is not None for post in posts)),
        "any_exact_coordinate_60m": int(bool(early_geo)),
        "exact_coordinates_60m": len(early_geo),
        "places_60m": place_early,
        "profile_locations_60m": sum(post.has_profile_location_text for post in early_60),
        "early_reply_count_15m": len(early_15),
        "early_reply_count_60m": len(early_60),
        "early_unique_authors_60m": len(author_counts),
        "early_author_concentration_60m": concentration,
        "first_reply_delay_min": first_reply_min,
        "max_reply_depth_60m": max((early_depths.get(post.post_id, 0) for post in early_60), default=0),
        "max_reply_depth_final": max_depth,
        "observed_parent_child_edges": observed_parent,
        "geolocated_parent_child_edges_60m": len(distance_edges_60m),
        "median_observed_parent_child_distance_km_60m": float(np.median(distance_edges_60m)) if distance_edges_60m else 0.0,
        **text,
    }


def event_audit_frame(audit: dict[str, dict[str, int]]) -> pd.DataFrame:
    rows = []
    count_fields = (
        "threads",
        "rumour_threads",
        "nonrumour_threads",
        "veracity_true_threads",
        "veracity_false_threads",
        "veracity_unverified_threads",
        "posts",
        "posts_with_text",
        "posts_with_timestamp",
        "posts_with_exact_coordinate",
        "posts_with_place",
        "posts_with_profile_location_text",
        "posts_with_reply_parent",
        "rumour_posts",
        "nonrumour_posts",
    )
    for event, counts in audit.items():
        complete_counts = {field: int(counts.get(field, 0)) for field in count_fields}
        posts = complete_counts["posts"]
        rows.append(
            {
                "event": event,
                **complete_counts,
                "exact_coordinate_share": complete_counts["posts_with_exact_coordinate"] / posts if posts else 0.0,
                "place_share": complete_counts["posts_with_place"] / posts if posts else 0.0,
                "profile_location_text_share": complete_counts["posts_with_profile_location_text"] / posts if posts else 0.0,
                "reply_parent_share": complete_counts["posts_with_reply_parent"] / posts if posts else 0.0,
                "text_share": complete_counts["posts_with_text"] / posts if posts else 0.0,
                "timestamp_share": complete_counts["posts_with_timestamp"] / posts if posts else 0.0,
            }
        )
    return pd.DataFrame(rows)


def thread_distribution_frame(threads: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (event, thread_type, veracity), group in threads.groupby(["event", "thread_type", "veracity"], sort=True):
        rows.append(
            {
                "event": event,
                "thread_type": thread_type,
                "veracity": veracity,
                "threads": int(len(group)),
                "median_posts": float(group["total_posts"].median()),
                "q75_posts": float(group["total_posts"].quantile(0.75)),
                "median_span_hours": float(group["thread_span_hours"].median()),
                "threads_with_exact_coordinate_share": float(group["any_exact_coordinate"].mean()),
            }
        )
    return pd.DataFrame(rows)
