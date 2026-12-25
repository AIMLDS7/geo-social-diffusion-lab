"""Nested event-held-out baselines for early conversation growth."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


ROOT_FEATURES = [
    "root_chars",
    "root_words",
    "root_urls",
    "root_hashtags",
    "root_mentions",
    "root_questions",
    "root_exclamations",
]
EARLY_FEATURES = ROOT_FEATURES + [
    "early_reply_count_15m",
    "early_reply_count_60m",
    "early_unique_authors_60m",
    "early_author_concentration_60m",
    "first_reply_delay_min",
    "max_reply_depth_60m",
]
GEO_FEATURES = EARLY_FEATURES + [
    "root_exact_coordinate",
    "any_exact_coordinate_60m",
    "exact_coordinates_60m",
    "geolocated_parent_child_edges_60m",
    "median_observed_parent_child_distance_km_60m",
]
FEATURE_SETS: dict[str, list[str]] = {
    "Training-sample median": [],
    "Root text proxies": ROOT_FEATURES,
    "Early reply dynamics": EARLY_FEATURES,
    "Dynamics + observed geography": GEO_FEATURES,
}
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)


def _matrix(frame: pd.DataFrame, features: Sequence[str]) -> np.ndarray:
    if not features:
        return np.zeros((len(frame), 0), dtype=float)
    return np.nan_to_num(frame[list(features)].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)


def _fit_ridge(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, alpha: float) -> np.ndarray:
    if train_x.shape[1] == 0:
        return np.full(test_x.shape[0], float(np.median(train_y)))
    means = train_x.mean(axis=0)
    scales = train_x.std(axis=0)
    scales[scales < 1e-10] = 1.0
    x_train = (train_x - means) / scales
    x_test = (test_x - means) / scales
    y_mean = float(train_y.mean())
    centered_y = train_y - y_mean
    coefficients = np.linalg.solve(x_train.T @ x_train + alpha * np.eye(x_train.shape[1]), x_train.T @ centered_y)
    return y_mean + x_test @ coefficients


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2.0
        start = stop
    return ranks


def _spearman(actual: np.ndarray, predicted: np.ndarray) -> float:
    if len(actual) < 2 or np.std(actual) == 0 or np.std(predicted) == 0:
        return float("nan")
    actual_ranks = _rank(actual)
    predicted_ranks = _rank(predicted)
    if np.std(actual_ranks) == 0 or np.std(predicted_ranks) == 0:
        return float("nan")
    actual_ranks -= actual_ranks.mean()
    predicted_ranks -= predicted_ranks.mean()
    return float((actual_ranks @ predicted_ranks) / np.sqrt((actual_ranks @ actual_ranks) * (predicted_ranks @ predicted_ranks)))


def _select_alpha(frame: pd.DataFrame, features: Sequence[str], alpha_values: Sequence[float]) -> float:
    """Tune regularisation only within outer-training events."""
    event_names = sorted(frame["event"].unique())
    if len(event_names) < 3 or not features:
        return 1.0
    all_x = _matrix(frame, features)
    all_y = frame["log_total_posts"].to_numpy(dtype=float)
    all_events = frame["event"].to_numpy()
    scores = []
    for alpha in alpha_values:
        fold_maes = []
        for event in event_names:
            valid = all_events == event
            train = ~valid
            if not valid.any() or not train.any():
                continue
            estimate = _fit_ridge(all_x[train], all_y[train], all_x[valid], alpha)
            fold_maes.append(float(np.mean(np.abs(all_y[valid] - estimate))))
        scores.append((float(np.mean(fold_maes)) if fold_maes else float("inf"), alpha))
    return float(min(scores, key=lambda pair: pair[0])[1])


def evaluate_leave_one_event_out(threads: pd.DataFrame) -> pd.DataFrame:
    """Compare a training-event prior and nested ridge models by held-out event."""
    usable = threads.dropna(subset=["event", "log_total_posts"]).reset_index(drop=True)
    events = sorted(usable["event"].unique())
    results: list[dict[str, object]] = []
    y = usable["log_total_posts"].to_numpy(dtype=float)
    event_values = usable["event"].to_numpy()
    for held_out in events:
        test = event_values == held_out
        train = ~test
        if not test.any() or not train.any():
            continue
        actual = y[test]
        for name, features in FEATURE_SETS.items():
            if features:
                train_frame = usable.loc[train]
                alpha = _select_alpha(train_frame, features, ALPHAS)
                predictions = _fit_ridge(
                    _matrix(usable.loc[train], features),
                    y[train],
                    _matrix(usable.loc[test], features),
                    alpha,
                )
            else:
                alpha = 0.0
                predictions = np.full(int(test.sum()), float(np.median(y[train])))
            results.append(
                {
                    "held_out_event": held_out,
                    "feature_set": name,
                    "n_test_threads": int(test.sum()),
                    "mae_log1p_posts": float(np.mean(np.abs(actual - predictions))),
                    "rmse_log1p_posts": float(np.sqrt(np.mean((actual - predictions) ** 2))),
                    "spearman_rank_correlation": _spearman(actual, predictions),
                    "selected_ridge_alpha": alpha,
                }
            )
    return pd.DataFrame(results)


def model_summary_frame(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature_set, group in fold_metrics.groupby("feature_set", sort=False):
        rows.append(
            {
                "feature_set": feature_set,
                "events": int(group["held_out_event"].nunique()),
                "macro_mean_mae_log1p_posts": float(group["mae_log1p_posts"].mean()),
                "median_mae_log1p_posts": float(group["mae_log1p_posts"].median()),
                "event_to_event_sd_mae": float(group["mae_log1p_posts"].std(ddof=1)),
                "macro_mean_rmse_log1p_posts": float(group["rmse_log1p_posts"].mean()),
                "macro_mean_spearman": float(group["spearman_rank_correlation"].mean()),
            }
        )
    return pd.DataFrame(rows)
