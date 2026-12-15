# trackrl

"""Generation summaries, failure counts, and measured-track reports."""

import os
import re
import csv
import math
import tempfile
from pathlib import Path
from functools import partial

from generation_cli import random_attempt_budget
from utils import confidence_interval, finite_float, row_int
from generation_log import CLOSURE_TARGET_FIELDS, SUMMARY_FIELDS, read_attempts, report_existing_attempts

STALLED_TESTING_ERROR = "stalled vehicle in testing"
OTHER_TESTING_ERROR = "other in-game testing error"
TESTING_STATS_FILENAME = "bridge_testing_stats.csv"
TESTING_STATS_FIELDS = ["track_num", "status", "error", "error_detail", "excitement", "intensity", "nausea", "num_backtracks", "backtrack_units_removed"]

GENERATION_FAILURE_STATS_FIELDS = [
    "preset",
    "desired_num_tracks",
    "actual_num_tracks",
    "failed_num_tracks",
    "error_type",
    "num_failed_tracks_for_error",
]
MEASURED_SUMMARY_FIELDS = ["preset", "target", "avg", "stdev", "ci95_low", "ci95_high", "n"]
SUMMARY_TARGET_FIELDS = {
    "excitement_ratio": "excitement",
    "airtime": "total_air_time",
    "max_speed": "max_speed",
    "avg_speed": "average_speed",
    "drops": "drops",
    "highest_drop_height": "highest_drop_height",
    "intensity_ratio": "intensity",
    "nausea": "nausea",
    "ride_length": "ride_length",
    "max_positive_vertical_g": "max_positive_vertical_g",
    "max_negative_vertical_g": "max_negative_vertical_g",
    "max_lateral_g": "max_lateral_g",
}
CLOSURE_SUMMARY_FIELDS = [
    "closed",
    "closed_by_policy",
    "closed_with_astar",
    "track_coords",
    "remaining_dist",
    "target_quality",
    *CLOSURE_TARGET_FIELDS,
]
SUMMARY_PRESET_ORDER = ("intense", "gentler", "sampled", "max")

PROGRESS_FAILURE_REASON_LABELS = {
    "no_valid_actions": "nva",
    "excessive_consecutive_backtracks": "cbt",
    "excessive_backtracks": "mbt",
    "generation_timeout_rollout": "rto",
    "generation_timeout_completion": "cto",
    "track generation failed after policy stop": "pgf",
    "track completion failed": "cf",
    "track completion error": "ce",
    "A* could not find a path: no first completion candidates": "a0",
    "A* could not find a path: first completion candidates out of bounds": "aoob",
    "A* could not find a path: search exhausted": "aex",
    "A* could not find a path: search budget exceeded": "abud",
    "post-policy continuation to flat failed": "pcf",
    "post-policy descent transition failed": "pdt",
    "post-policy descent drop-height interruption failed": "pdi",
    "post-policy descent to ground failed": "pdg",
    "post-policy descent flatten-out failed": "pdf",
    "post-policy ascent transition failed": "pat",
    "post-policy ascent to ground failed": "pag",
    "post-policy ascent flatten-out failed": "paf",
}

ALWAYS_SHOWN_PROGRESS_FAILURE_LABELS = frozenset(("nva", "cbt", "mbt"))

CLOSURE_TERMINAL_REASON_NAMES = {
    0: "unknown_terminal_reason",
    1: "reached_station",
    2: "no_valid_actions",
    3: "excessive_backtracking",
    4: "max_track_coords",
    5: "max_sparse_coords",
    6: "max_episode_steps",
}

def ordered_preset_names(rows, preferred_names=SUMMARY_PRESET_ORDER):
    row_names = []
    seen = set()
    for row in rows:
        preset_name = row.get("preset")
        if not preset_name or preset_name in seen:
            continue
        seen.add(preset_name)
        row_names.append(preset_name)

    ordered = [name for name in preferred_names if name in seen]
    ordered.extend(name for name in row_names if name not in ordered)
    return ordered

def summary_presets_for_rows(rows, presets=None):
    if presets is None:
        return [(preset_name, None) for preset_name in ordered_preset_names(rows)]

    preset_names = [preset_name for preset_name, _targets in presets]
    seen = set(preset_names)
    combined_presets = list(presets)
    for preset_name in ordered_preset_names(rows):
        if preset_name in seen:
            continue
        combined_presets.append((preset_name, None))
        seen.add(preset_name)
    return combined_presets

def write_summary_rows(csv_path, rows, presets=None, summary_fields=SUMMARY_FIELDS):
    presets = summary_presets_for_rows(rows, presets)
    grouped = {}
    for row in rows:
        if not int(float(row.get("saved") or 0)):
            continue
        grouped.setdefault(row["preset"], []).append(row)

    tmp_path = Path(f"{csv_path}.tmp")
    with open(tmp_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["preset", "metric", "avg", "stdev", "ci95_low", "ci95_high", "n"])
        writer.writeheader()
        for preset_name, _targets in presets:
            preset_rows = grouped.get(preset_name, [])
            for metric in summary_fields:
                values = []
                for row in preset_rows:
                    value = finite_float(row.get(metric))
                    if value is not None:
                        values.append(value)
                if not values:
                    continue
                avg, stdev, ci_low, ci_high = confidence_interval(values)
                writer.writerow({
                    "preset": preset_name,
                    "metric": metric,
                    "avg": avg,
                    "stdev": stdev,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "n": len(values),
                })
    tmp_path.replace(csv_path)

def completed_track_counts(existing_counts, new_rows):
    actual_counts = dict(existing_counts)
    for row in new_rows:
        preset_name = row["preset"]
        actual_counts[preset_name] = actual_counts.get(preset_name, 0) + row_int(row, "saved")
    return actual_counts

def check_generation_counts(desired_counts, existing_counts, new_rows):
    actual_counts = completed_track_counts(existing_counts, new_rows)
    incomplete = [
        f"{preset_name}: {actual_counts.get(preset_name, 0)}/{desired}"
        for preset_name, desired in desired_counts.items()
        if actual_counts.get(preset_name, 0) < desired
    ]
    if incomplete:
        raise RuntimeError(f"Generation incomplete after attempt budget (saved/requested): {', '.join(incomplete)}; see generation failure stats for failed attempts.")

def testing_failure_error_type(reason):
    text = str(reason or "").lower()
    if "stalledvehicleerror" in text or "stalled vehicle" in text:
        return STALLED_TESTING_ERROR
    return OTHER_TESTING_ERROR

def generation_failure_error_type(reason):
    text = str(reason or "").strip()
    if text.startswith("no first A* completion candidates"):
        return "A* could not find a path: no first completion candidates"
    if text.startswith("all first A* completion candidates are out of bounds"):
        return "A* could not find a path: first completion candidates out of bounds"
    if text.startswith("A* could not find a path"):
        if "Exceeded max iterations" in text:
            return "A* could not find a path: search budget exceeded"
        if "no path after checking all nodes" in text:
            return "A* could not find a path: search exhausted"
        return text
    if text.startswith(
        (
            "post-policy",
            "continuation to flat failed",
            "descent transition to ground failed",
            "descent drop-height interruption failed",
            "descent to ground failed",
            "descent flatten-out failed",
            "ascent transition to ground failed",
            "ascent to ground failed",
            "ascent flatten-out failed",
        )
    ):
        return "pre-A* descent to ground failed"
    return text

def tracknn_failure_error_type(reason):
    if not reason:
        return "unknown generation failure"
    if reason.startswith("env.step rejected action"):
        return "env.step rejected action"
    categorized_reason = generation_failure_error_type(reason)
    if categorized_reason != reason:
        return categorized_reason
    for marker in (" from start ", " from last piece ", ":"):
        if marker in reason:
            return reason.split(marker, 1)[0]
    return reason

def failure_counts_for_rows(rows):
    counts = {
        "no_valid_actions": sum(row_int(row, "failed_no_valid_actions") for row in rows),
        "excessive_consecutive_backtracks": sum(row_int(row, "failed_consecutive_backtracks") for row in rows),
        "excessive_backtracks": sum(row_int(row, "failed_max_backtracks") for row in rows),
    }
    rollout_failure_reasons = set(counts)
    for row in rows:
        reason = generation_failure_error_type(row.get("failure_reason"))
        if not reason or reason in rollout_failure_reasons:
            continue
        counts[reason] = counts.get(reason, 0) + 1
    return counts

def closure_failure_counts_for_rows(rows):
    counts = {}
    for row in rows:
        reason = failure_reason_for_stats(row)
        if not reason:
            continue
        counts[reason] = counts.get(reason, 0) + 1
    return counts

def terminal_reason_name_for_stats(row, reason_names=CLOSURE_TERMINAL_REASON_NAMES):
    try:
        code = int(float(row.get("terminal_reason_code", -1.0)))
    except (TypeError, ValueError):
        code = -1
    return reason_names.get(code) or "unknown_terminal_reason"

def terminal_reason_name(env, info):
    return terminal_reason_name_for_stats(info, env.TERMINAL_REASON_NAMES)

def failure_reason_for_stats(row):
    reason = row.get("failure_reason") or ""
    if reason:
        return generation_failure_error_type(reason)
    if row_int(row, "saved"):
        return ""
    if row_int(row, "closed") or row_int(row, "closed_by_policy"):
        return "save_failed"
    if "closed" in row or "closed_by_policy" in row:
        return f"not_closed_{terminal_reason_name_for_stats(row)}"
    return ""

def progress_failure_reason_label(reason):
    if reason in PROGRESS_FAILURE_REASON_LABELS:
        return PROGRESS_FAILURE_REASON_LABELS[reason]
    label = str(reason).strip().lower()
    label = re.sub(r"[^a-z0-9]+", "_", label).strip("_")
    if not label:
        return "fail"
    return label[:12]

def failed_attempt_counts(rows):
    counts = failure_counts_for_rows(rows)
    postfix = {}
    for reason, count in counts.items():
        label = progress_failure_reason_label(reason)
        if label in ALWAYS_SHOWN_PROGRESS_FAILURE_LABELS or count:
            postfix[label] = count
    return postfix

def generation_postfix(rows, saved=None, attempts=None):
    postfix = failed_attempt_counts(rows)
    if saved is None:
        postfix["saved"] = sum(row["saved"] for row in rows)
    else:
        postfix["saved"] = saved
    if attempts is not None:
        postfix["attempts"] = attempts
    return postfix

def closure_failed_attempt_counts(rows):
    failed = 0
    not_closed = 0
    for row in rows:
        if row.get("failure_reason"):
            failed += 1
        not_closed += row_int(row, "failed_not_closed")
    return failed, not_closed

def closure_generation_postfix(rows, saved=None, attempts=None):
    if saved is None:
        saved = sum(row_int(row, "saved") for row in rows)
    if attempts is None:
        attempts = len(rows)
    failed, not_closed = closure_failed_attempt_counts(rows)
    return {
        "saved": saved,
        "attempts": attempts,
        "failed": failed,
        "not_closed": not_closed,
    }

def failure_stats_rows_with_counter(rows, preset_names, desired_counts, existing_counts, failure_counts_func):
    stats_rows = []
    scoped_presets = list(preset_names) + ["all"]
    for preset_name in scoped_presets:
        if preset_name == "all":
            scoped_rows = list(rows)
            desired_num_tracks = sum(desired_counts.values())
            existing_num_tracks = sum(existing_counts.values())
        else:
            scoped_rows = [row for row in rows if row.get("preset") == preset_name]
            desired_num_tracks = desired_counts.get(preset_name, 0)
            existing_num_tracks = existing_counts.get(preset_name, 0)

        saved_num_tracks = sum(row_int(row, "saved") for row in scoped_rows)
        actual_num_tracks = max(existing_num_tracks, saved_num_tracks)
        failure_counts = failure_counts_func(scoped_rows)
        failed_num_tracks = sum(failure_counts.values())
        nonzero_failure_counts = {
            error_type: count
            for error_type, count in failure_counts.items()
            if count
        }
        if not nonzero_failure_counts:
            stats_rows.append({
                "preset": preset_name,
                "desired_num_tracks": desired_num_tracks,
                "actual_num_tracks": actual_num_tracks,
                "failed_num_tracks": 0,
                "error_type": "",
                "num_failed_tracks_for_error": 0,
            })
            continue

        for error_type, count in sorted(nonzero_failure_counts.items()):
            stats_rows.append({
                "preset": preset_name,
                "desired_num_tracks": desired_num_tracks,
                "actual_num_tracks": actual_num_tracks,
                "failed_num_tracks": failed_num_tracks,
                "error_type": error_type,
                "num_failed_tracks_for_error": count,
            })
    return stats_rows

def failure_stats_rows(rows, preset_names, desired_counts, existing_counts):
    return failure_stats_rows_with_counter(rows, preset_names, desired_counts, existing_counts, failure_counts_for_rows)

def write_generation_failure_stats_rows(csv_path, stats_rows, fieldnames):
    temporary = Path(f"{csv_path}.tmp")
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(stats_rows)
    temporary.replace(csv_path)
    print(f"Saved generation failure stats to: {csv_path}")

def write_tracknn_failure_stats(save_dir, summary):
    counts = sorted(summary["failure_counts"].items()) or [("", 0)]
    rows = [
        {
            "desired_num_tracks": summary["desired_num_tracks"],
            "actual_num_tracks": summary["actual_num_tracks"],
            "failed_num_tracks": summary["failed_num_tracks"],
            "error_type": reason,
            "num_failed_tracks_for_error": count,
        }
        for reason, count in counts
    ]
    fields = [field for field in GENERATION_FAILURE_STATS_FIELDS if field != "preset"]
    write_generation_failure_stats_rows(Path(save_dir) / "generation_failure_stats.csv", rows, fields)

def write_generation_failure_stats(csv_path, rows, presets, desired_counts, existing_counts, *, failure_counts_func=failure_counts_for_rows):
    preset_names = [preset_name for preset_name, _targets in presets]
    stats_rows = failure_stats_rows_with_counter(rows, preset_names, desired_counts, existing_counts, failure_counts_func)
    write_generation_failure_stats_rows(csv_path, stats_rows, GENERATION_FAILURE_STATS_FIELDS)

write_closure_summary = partial(write_summary_rows, summary_fields=CLOSURE_SUMMARY_FIELDS)
closure_failure_stats_rows = partial(failure_stats_rows_with_counter, failure_counts_func=closure_failure_counts_for_rows)
write_closure_failure_stats = partial(write_generation_failure_stats, failure_counts_func=closure_failure_counts_for_rows)

def report_random_attempts(paths, presets, existing_rows, new_rows, num_attempts_per_preset, *,
                           summary_fields, failure_counts_func, track_label):
    all_rows = [*existing_rows, *new_rows]
    budget = random_attempt_budget(num_attempts_per_preset)
    desired_counts = {name: budget for name, _targets in presets}
    write_summary_rows(paths.summary_csv, all_rows, presets, summary_fields)
    write_generation_failure_stats(
        paths.failure_stats_csv, all_rows, presets, desired_counts, dict.fromkeys(desired_counts, 0),
        failure_counts_func=failure_counts_func)

    saved = sum(row_int(row, "saved") for row in all_rows)
    print(f"Completed {len(all_rows)} random-action attempts; saved {saved} {track_label} tracks.")
    print(f"Attempt log: {paths.attempts_csv}")

def report_track_quotas(paths, presets, existing_rows, new_rows, num_tracks, existing_counts, *,
                        summary_fields, failure_counts_func, track_label):
    all_rows = [*existing_rows, *new_rows]
    desired_counts = {name: int(num_tracks) for name, _targets in presets}
    write_summary_rows(paths.summary_csv, all_rows, presets, summary_fields)
    write_generation_failure_stats(
        paths.failure_stats_csv, all_rows, presets, desired_counts, completed_track_counts(existing_counts, new_rows),
        failure_counts_func=failure_counts_func
    )

    saved = sum(row_int(row, "saved") for row in new_rows)
    total_saved = sum(row_int(row, "saved") for row in all_rows)
    print(
        f"Saved {saved} new {track_label} tracks from {len(new_rows)} new attempts "
        f"({total_saved} {track_label} from {len(all_rows)} attempts in combined logs).")
    print(f"Attempt log: {paths.attempts_csv}")
    if paths.astar_stats_csv is not None:
        print(f"A* stats: {paths.astar_stats_csv}")
    print(f"{track_label.capitalize()}-track summary: {paths.summary_csv}")
    print(f"Generation failure stats: {paths.failure_stats_csv}")

    check_generation_counts(desired_counts, existing_counts, new_rows)

def load_testing_stats(save_dir):
    path = Path(save_dir) / TESTING_STATS_FILENAME
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        return {int(row["track_num"]): row for row in csv.DictReader(f)}

def save_testing_stats(save_dir, results):
    # The caller serialises worker updates. Atomic replacement also leaves a
    # readable checkpoint when a bridge pass is interrupted.
    with tempfile.NamedTemporaryFile(mode="w", newline="", dir=save_dir, prefix=".testing-", suffix=".csv", delete=False) as f:
        temporary_path = f.name
        writer = csv.DictWriter(f, fieldnames=TESTING_STATS_FIELDS)
        writer.writeheader()
        writer.writerows({**results[track_num], "track_num": track_num} for track_num in sorted(results))
    os.replace(temporary_path, Path(save_dir) / TESTING_STATS_FILENAME)

def read_measured_rows(stats_csv):
    stats_csv = Path(stats_csv)
    if not stats_csv.exists():
        return []
    rows = []
    with open(stats_csv, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("status") == "ok":
                rows.append(row)
    return rows

def write_measured_summary(summary_csv, measured_rows):
    grouped = {}
    for row in measured_rows:
        preset_name = row.get("preset")
        for target_name, field_name in SUMMARY_TARGET_FIELDS.items():
            value = finite_float(row.get(field_name))
            if value is None:
                continue
            grouped.setdefault((preset_name, target_name), []).append(value)

    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MEASURED_SUMMARY_FIELDS)
        writer.writeheader()
        for preset_name in ordered_preset_names(measured_rows):
            for target_name in SUMMARY_TARGET_FIELDS:
                values = [
                    value
                    for value in grouped.get((preset_name, target_name), [])
                    if math.isfinite(value)
                ]
                if not values:
                    continue
                avg, stdev, ci_low, ci_high = confidence_interval(values)
                writer.writerow({
                    "preset": preset_name,
                    "target": target_name,
                    "avg": avg,
                    "stdev": stdev,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "n": len(values),
                })

def rebuild_summaries_from_existing_logs(attempts_csv, summary_csv, bridge_stats_csv, measured_summary_csv, *, summary_fields=SUMMARY_FIELDS):
    wrote_summary = False
    if Path(attempts_csv).exists():
        attempt_rows = read_attempts(attempts_csv)
        write_summary_rows(summary_csv, attempt_rows, None, summary_fields)
        print(f"Rebuilt generation summary from existing attempt log: {summary_csv}")
        wrote_summary = True
    else:
        print(f"No existing attempt log found; skipped generation summary: {attempts_csv}")

    if Path(bridge_stats_csv).exists():
        measured_rows = read_measured_rows(bridge_stats_csv)
        write_measured_summary(measured_summary_csv, measured_rows)
        print(f"Rebuilt measured summary from existing bridge stats: {measured_summary_csv}")
        wrote_summary = True
    else:
        print(f"No existing bridge stats found; skipped measured summary: {bridge_stats_csv}")

    if not wrote_summary:
        raise FileNotFoundError(f"No existing summary source files found: {attempts_csv} or {bridge_stats_csv}")
