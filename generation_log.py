# trackrl

"""Durable attempt and A* logs, staged track publication, and resume validation."""

import io
import csv
import math
import os, re
import tempfile
from glob import glob
from pathlib import Path
from contextlib import contextmanager

import json
from tqdm import tqdm

from utils import row_int
from model_checkpoints import checkpoint_id
from target_features import TARGET_FEATURE_NAMES, ride_target_values

TARGET_FIELDS = list(TARGET_FEATURE_NAMES)
SUMMARY_FIELDS = [
    "track_coords",
    "remaining_dist",
    "target_quality",
    *TARGET_FIELDS,
]
ATTEMPT_FIELDS = [
    "preset",
    "track_num",
    "action_selection",
    "episode_seed",
    "saved",
    "has_astar_stats",
    "terminated",
    "truncated",
    "reward",
    "rl_generation_time_s",
    "completion_time_s",
    "num_backtracks",
    "backtrack_units_removed",
    "track_path",
    "terminal_reason_code",
    "stopped_by_policy",
    "failure_reason",
    "failed_no_valid_actions",
    "failed_consecutive_backtracks",
    "failed_max_backtracks",
    "track_coords",
    "remaining_dist",
    "target_quality",
    "target_dense_reward",
    # Reserved columns preserve historical attempt logs when generation resumes.
    "heuristic_closure_attempted",
    "heuristic_closure_success",
    "heuristic_closure_failure_penalty",
    "target_terminal_reward",
    "time_linear_prefix_error",
    "time_linear_terminal_error",
    "time_linear_episode_shaping_reward",
    *(f"target_{name}" for name in TARGET_FIELDS),
    *TARGET_FIELDS,
]

CLOSURE_TARGET_FIELDS = [
    "max_speed",
    "avg_speed",
    "drops",
    "airtime",
    "excitement_ratio",
    "intensity_ratio",
]
CLOSURE_BACKTRACK_PHASE_FIELDS = [
    "backtrack_sequence_start_track_coords",
    "backtrack_sequence_start_station_mode_eligible",
    "station_mode_min_track_coords",
    "num_consecutive_backtracks",
]
CLOSURE_ATTEMPT_FIELDS = [
    "preset",
    "track_num",
    "action_selection",
    "episode_seed",
    "saved",
    "closed",
    "closed_by_policy",
    "closed_with_astar",
    "astar_assisted",
    "terminated",
    "truncated",
    "reward",
    "rl_generation_time_s",
    "completion_time_s",
    "num_backtracks",
    "backtrack_units_removed",
    *CLOSURE_BACKTRACK_PHASE_FIELDS,
    "track_path",
    "terminal_reason_code",
    "failure_reason",
    "failed_not_closed",
    "track_coords",
    "remaining_dist",
    "target_quality",
    "target_dense_reward",
    *(f"target_{name}" for name in CLOSURE_TARGET_FIELDS),
    *CLOSURE_TARGET_FIELDS,
]

def _parse_track_id_from_name(name, prefix, suffix):
    if not name.startswith(prefix) or not name.endswith(suffix):
        return None
    value = name[len(prefix):len(name) - len(suffix)]
    return int(value) if value.isdigit() else None

def tracknn_generated_track_ids(save_dir, model_name):
    saved_ids = set()
    for path in glob(f"{save_dir}/untested_*..dill"):
        track_id = _parse_track_id_from_name(os.path.basename(path), "untested_", "..dill")
        if track_id is not None:
            saved_ids.add(track_id)
    for path in glob(f"{save_dir}/untested_*.td9"):
        track_id = _parse_track_id_from_name(os.path.basename(path), "untested_", ".td9")
        if track_id is not None:
            saved_ids.add(track_id)
    final_marker = f"_{model_name}"
    for path in glob(f"{save_dir}/*{final_marker}*.td9"):
        name = os.path.basename(path)
        if final_marker not in name:
            continue
        value = name.rsplit(final_marker, 1)[-1].removesuffix(".td9")
        if value.isdigit():
            saved_ids.add(int(value))
    return saved_ids

def attempt_row(preset_name, track_num, reward, terminated, truncated, info, *, action_selection,
                episode_seed, track_path, failure_reason, rl_generation_time_s, completion_time_s,
                num_backtracks, backtrack_units_removed):
    return {
        "preset": preset_name,
        "track_num": int(track_num),
        "action_selection": action_selection,
        "episode_seed": episode_seed if episode_seed is not None else "",
        "saved": int(bool(track_path)),
        "terminated": int(terminated),
        "truncated": int(truncated),
        "reward": float(reward),
        "rl_generation_time_s": float(rl_generation_time_s),
        "completion_time_s": completion_time_s,
        "num_backtracks": num_backtracks,
        "backtrack_units_removed": int(backtrack_units_removed),
        "track_path": track_path,
        "terminal_reason_code": float(info.get("terminal_reason_code", -1.0)),
        "failure_reason": failure_reason,
        "target_quality": float(info.get("target_quality", math.nan)),
        "target_dense_reward": float(info.get("target_dense_reward", math.nan)),
    }

def closure_value_row(env):
    final_col_data = env.col_datas[-1]
    cur_num_pts, remaining_dist = env.estimate_final_length()
    speeds = final_col_data._vars["speeds_mph"]
    return {
        "track_coords": float(cur_num_pts),
        "remaining_dist": float(remaining_dist),
        "max_speed": float(final_col_data._vars["max_speed_mph"]),
        "avg_speed": float(sum(speeds) / max(1, len(speeds))),
        "drops": float(final_col_data._vars["drops"] & 0x3F),
        "airtime": float(final_col_data._vars["total_air_time"]),
        "excitement_ratio": float(final_col_data._vars["excitement"]),
        "intensity_ratio": float(final_col_data._vars["intensity"]),
    }

def value_row(env):
    cur_num_pts, remaining_dist = env.estimate_final_length()
    values = ride_target_values(env.col_datas[-1], allow_empty_speeds=True)
    return {
        "track_coords": float(cur_num_pts),
        "remaining_dist": float(remaining_dist),
        **{name: float(value) for name, value in values.items()},
    }

def empty_value_row():
    return dict.fromkeys(("track_coords", "remaining_dist", *TARGET_FIELDS), math.nan)

def target_row(targets, env):
    if hasattr(env, "initial_targets"):
        target_values = env.initial_targets
    elif targets is not None:
        target_values = targets
    else:
        target_values = {}
    return {f"target_{name}": target_values.get(name, "") for name in TARGET_FIELDS}

ASTAR_STATS_FIELDS = [
    "preset",
    "track_num",
    "saved",
    "failure_reason",
    "track_path",
    "completion_time_s",
    "success",
    "stop_reason",
    "iterations",
    "popped_nodes",
    "expanded_nodes",
    "generated_neighbors",
    "rejected_out_of_bounds",
    "skipped_closed",
    "skipped_not_better",
    "discovered_nodes",
    "improved_nodes",
    "pushed_open",
    "max_open_heap_size",
    "path_length",
    "best_heuristic",
    "nodes_without_neighbors",
    "start_x",
    "start_y",
    "start_z",
    "start_direction",
    "goal_x",
    "goal_y",
    "goal_z",
    "goal_direction",
    "start_piece",
    "goal_piece",
    "first_candidate_count",
    "first_candidate_out_of_bounds_count",
    "first_candidate_all_out_of_bounds",
    "first_candidate_piece_names",
]

TRACKNN_ASTAR_STATS_FIELDS = [
    field for field in ASTAR_STATS_FIELDS if field not in {"preset", "completion_time_s"}
]

def record_tracknn_astar_stats(astar_stats_records, save_dir, track_num, completed, failure_reason, astar_stats):
    if not astar_stats:
        return
    row = {
        "track_num": track_num,
        "saved": int(bool(completed)),
        "failure_reason": failure_reason or astar_stats.get("failure_reason", ""),
        "track_path": (
            os.path.join(save_dir, f"untested_{track_num}.td9")
            if completed
            else ""
        ),
    }
    for field in TRACKNN_ASTAR_STATS_FIELDS:
        if field not in row:
            row[field] = astar_stats.get(field, "")
    astar_stats_records.append(row)


def write_tracknn_astar_stats(save_dir, astar_stats_records):
    stats_path = os.path.join(save_dir, "astar_stats.csv")
    with open(stats_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TRACKNN_ASTAR_STATS_FIELDS)
        writer.writeheader()
        writer.writerows(astar_stats_records)
    print(f"Saved A* stats to {stats_path}")

def sync_directory(directory):
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

class AttemptLog:
    def __init__(self, path, fields, astar_stats_csv=None, track_dir=None):
        self.path = Path(path)
        self.fields = fields
        self.astar_stats_csv = Path(astar_stats_csv) if astar_stats_csv is not None else None
        self.track_dir = Path(track_dir) if track_dir is not None else self.path.parent
        self.pending = self.track_dir / ".generation.pending"

    @contextmanager
    def locked_run(self):
        from filelock import FileLock

        with FileLock(str(self.track_dir / ".generation.lock"), timeout=0):
            self.recover()
            yield self

    def recover(self):
        from filelock import FileLock

        with FileLock(str(self.pending) + ".lock"):
            self._finish_pending()
            self.pending.with_suffix(".pending.tmp").unlink(missing_ok=True)
            for pattern in ("*-track*.td9.pending", "*-track*..dill.pending"):
                for path in self.track_dir.glob(pattern):
                    path.unlink()

    def _finish_pending(self):
        if not self.pending.exists():
            return
        record = json.loads(self.pending.read_text(encoding="utf-8"))
        directories = {self.track_dir}
        for kind, destination, offset, text in record["appends"]:
            path = self.path if kind == "attempt" else self.astar_stats_csv
            if path is None or os.path.relpath(path, self.track_dir) != destination:
                raise ValueError(f"Resume {self.pending} with the original {kind} CSV destination {destination}")
            # A killed worker can leave a partial CSV row. Replaying at the
            # original byte offset repairs it without duplicating previous rows.
            directories.add(path.parent)
            data = text.encode("utf-8")
            with path.open("r+b" if path.exists() else "w+b") as stream:
                stream.seek(0, os.SEEK_END)
                if not offset <= stream.tell() <= offset + len(data):
                    raise ValueError(f"{path} length is inconsistent with its pending append at {offset}")
                stream.seek(offset)
                stream.write(data)
                stream.truncate()
                stream.flush()
                os.fsync(stream.fileno())
        if record["track"]:
            path = self.track_dir / record["track"]
            for dest in (path.with_suffix("..dill"), path):
                staged = Path(str(dest) + ".pending")
                if staged.exists():
                    staged.replace(dest)
                elif not dest.is_file() or dest.stat().st_size == 0:
                    raise FileNotFoundError(f"Missing staged track artifact: {staged}")
        for directory in directories:
            sync_directory(directory)
        self.pending.unlink()

    def write(self, row):
        from filelock import FileLock

        with FileLock(str(self.pending) + ".lock"):
            self._finish_pending()
            track = Path(row["track_path"]).name if row_int(row, "saved") else ""
            if track:
                for dest in (self.track_dir / track, (self.track_dir / track).with_suffix("..dill")):
                    staged = Path(str(dest) + ".pending")
                    if not staged.is_file() or staged.stat().st_size == 0:
                        raise ValueError(f"Incomplete staged track artifact: {staged}")
            # Migrate historical headers atomically before recording byte offsets.
            if self.path.exists() and self.path.stat().st_size:
                with self.path.open(newline="") as stream:
                    header = next(csv.reader(stream), None)
                if header != self.fields:
                    write_rows_csv(self.path, [], self.fields)
            appends = [self._csv_append("attempt", self.path, self.fields, [row])]
            if self.astar_stats_csv is not None:
                stats = astar_stats_rows([row])
                if stats or not self.astar_stats_csv.exists():
                    appends.append(self._csv_append("astar", self.astar_stats_csv, ASTAR_STATS_FIELDS, stats))
            temporary = self.pending.with_suffix(".pending.tmp")
            with temporary.open("w", encoding="utf-8") as stream:
                json.dump({"track": track, "appends": appends}, stream)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(self.pending)
            sync_directory(self.track_dir)
            self._finish_pending()

    def _csv_append(self, kind, path, fields, rows):
        offset = path.stat().st_size if path.exists() else 0
        text = io.StringIO(newline="")
        writer = csv.DictWriter(text, fieldnames=fields, extrasaction="ignore")
        if not offset:
            writer.writeheader()
        writer.writerows(rows)
        return kind, os.path.relpath(path, self.track_dir), offset, text.getvalue()

def write_rows_csv(csv_path, rows, fieldnames):
    csv_path = Path(csv_path)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    if not write_header:
        with csv_path.open(newline="") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames != fieldnames:
                with tempfile.NamedTemporaryFile(mode="w", newline="", dir=csv_path.parent, delete=False) as upgraded:
                    temporary_path = Path(upgraded.name)
                    try:
                        writer = csv.DictWriter(upgraded, fieldnames=fieldnames)
                        writer.writeheader()
                        for row in reader:
                            writer.writerow({field: row.get(field, "") for field in fieldnames})
                        upgraded.flush()
                        os.fsync(upgraded.fileno())
                        os.chmod(temporary_path, csv_path.stat().st_mode)
                        os.replace(temporary_path, csv_path)
                    finally:
                        temporary_path.unlink(missing_ok=True)

    with csv_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})
            f.flush()
            os.fsync(f.fileno())

def astar_stats_rows(rows):
    stats_rows = []
    for row in rows:
        stats = row.get("astar_stats") or {}
        if not stats:
            continue
        stats_row = {
            "preset": row.get("preset", ""),
            "track_num": row.get("track_num", ""),
            "saved": row.get("saved", ""),
            "failure_reason": row.get("failure_reason", "") or stats.get("failure_reason", ""),
            "track_path": row.get("track_path", ""),
            "completion_time_s": row.get("completion_time_s", ""),
        }
        for field in ASTAR_STATS_FIELDS:
            if field not in stats_row:
                stats_row[field] = stats.get(field, "")
        stats_rows.append(stats_row)
    return stats_rows

def write_astar_stats(csv_path, rows):
    csv_path = Path(csv_path)
    stats_rows = astar_stats_rows(rows)
    write_header = not csv_path.exists()
    if not stats_rows and not write_header:
        return
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ASTAR_STATS_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(stats_rows)
        f.flush()
        os.fsync(f.fileno())

def read_attempts(csv_path):
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return []
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))

def report_existing_attempts(paths, existing_attempt_rows):
    if existing_attempt_rows:
        print(f"Loaded {len(existing_attempt_rows)} existing attempt rows from: {paths.attempts_csv}")
    elif paths.attempts_csv.exists():
        print(f"Existing attempt log is empty: {paths.attempts_csv}")
    if paths.summary_csv.exists():
        print(f"Existing summary will be rebuilt from combined attempt rows: {paths.summary_csv}")

def load_existing_attempts(paths, track_dir, checkpoint):
    existing_rows = read_attempts(paths.attempts_csv)
    expected_checkpoint = checkpoint_id(checkpoint) if checkpoint is not None else None
    validate_saved_tracks(track_dir, existing_rows, paths.astar_stats_csv, expected_checkpoint)
    report_existing_attempts(paths, existing_rows)
    return existing_rows

def validate_saved_tracks(directory, rows, astar_path=None, expected_checkpoint=None):
    attempts = {}
    expected_astar = set()
    for row in rows:
        number = row.get("track_num") or ""
        if not number.isdigit() or not row.get("preset") or row.get("saved") not in ("0", "1"):
            raise ValueError(f"{directory}: malformed attempt record {row.get('preset')}/{number}")
        key = row["preset"], int(number)
        if key in attempts:
            raise ValueError(f"{directory}: duplicate attempt record {key}")
        attempts[key] = row
        if row.get("has_astar_stats") == "1":
            expected_astar.add(key)

    saved = {key for key, row in attempts.items() if row["saved"] == "1"}
    found = set()
    for track in tqdm(directory.glob("*-track*.td9"), desc="Checking saved RL tracks", unit="track", delay=10):
        match = re.search(r"-([^-]+)-track(\d+)$", track.stem)
        if match is None:
            continue
        if expected_checkpoint is not None and track.stem[:match.start()] != expected_checkpoint:
            raise ValueError(f"{directory}: {track.name} belongs to a different checkpoint than {expected_checkpoint}")
        key = match[1], int(match[2])
        if key in found:
            raise ValueError(f"{directory}: multiple tracks for attempt {key}")
        found.add(key)
        logged_path = attempts.get(key, {}).get("track_path")
        if logged_path and Path(logged_path).name != track.name:
            raise ValueError(f"{directory}: track filename differs from attempt record for {track.name}")
        sidecar = track.with_suffix("..dill")
        if not track.stat().st_size or not sidecar.is_file() or not sidecar.stat().st_size:
            raise ValueError(f"{directory}: incomplete track/sidecar pair for {track.name}")
    for missing, description in ((found - saved, "saved tracks without attempt records"),
                                 (saved - found, "successful attempt records without tracks")):
        if missing:
            raise ValueError(f"{directory}: {len(missing)} {description}, including {min(missing)}")

    if expected_astar:
        recorded = set()
        if astar_path is not None and astar_path.is_file():
            with astar_path.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    if (row.get("track_num") or "").isdigit():
                        recorded.add((row["preset"], int(row["track_num"])))
        missing = expected_astar - recorded
        if missing:
            raise ValueError(f"{directory}: {len(missing)} missing A* records, including {min(missing)}")
