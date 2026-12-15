# trackrl

"""OpenRCT2 measurement of generated tracks and resumable rating logs."""

import os
import csv
import json
import time
import queue
import shutil
import tempfile
import platform
import threading
import traceback
from glob import glob
import multiprocessing
from pathlib import Path
from functools import partial
from concurrent.futures import ProcessPoolExecutor

import dill
from tqdm import tqdm

from utils import finite_float
from generation_reports import *
from generation_log import tracknn_generated_track_ids

MEASURED_STATS_FIELDS = [
    "track_path",
    "preset",
    "track_num",
    "status",
    "error",
    "excitement",
    "intensity",
    "nausea",
    "value",
    "max_speed",
    "average_speed",
    "ride_time",
    "ride_length",
    "max_positive_vertical_g",
    "max_negative_vertical_g",
    "max_lateral_g",
    "total_air_time",
    "drops",
    "highest_drop_height",
    "upkeep_cost",
    "build_cost",
    "elapsed_s",
    "rl_generation_time_s",
    "completion_time_s",
    "num_backtracks",
    "backtrack_units_removed",
]

def parse_generated_track_name(track_path):
    stem = Path(track_path).stem
    for preset_name in ("intense", "gentler", "sampled", "max"):
        marker = f"-{preset_name}-track"
        if marker not in stem:
            continue
        track_num_raw = stem.rsplit(marker, 1)[-1]
        if track_num_raw.isdigit():
            return preset_name, int(track_num_raw)
        return preset_name, None
    return None, None

def format_goal_for_filename(goal):
    if isinstance(goal, dict):
        exc = goal.get("excitement_ratio")
        inten = goal.get("intensity_ratio")
        parts = []
        if exc is not None:
            parts.append(f"te{int(round(float(exc)))}")
        if inten is not None:
            parts.append(f"ti{int(round(float(inten)))}")
        return "_".join(parts) if parts else "targets"
    return str(goal)

def find_generated_td9_tracks(track_dir):
    tracks = []
    for path in sorted(Path(track_dir).glob("*.td9")):
        preset_name, _track_num = parse_generated_track_name(path)
        if preset_name is not None:
            tracks.append(path)
    return tracks

def archive_unrated_track(path):
    path = Path(path)
    archive = Path(tempfile.mkdtemp(prefix="previous_unrated_results_", dir=path.parent))
    stem = path.name.removesuffix("..dill")
    for suffix in ("..dill", ".td9", ".png"):
        source = path.parent / (stem + suffix)
        if source.exists():
            shutil.move(str(source), str(archive / source.name))
    return str(archive / path.name)

def load_bridge_track(track_path):
    track_path = Path(track_path)
    sidecar_path = Path(str(track_path)[:-3] + ".dill")
    if sidecar_path.exists():
        import dill

        with sidecar_path.open("rb") as f:
            track = dill.load(f)
    else:
        from track.track_io import load_track

        track = load_track(str(track_path))
    if track is None:
        raise RuntimeError(f"Failed to load track: {track_path}")
    track.td9_filepath = str(track_path)
    return track

def complete_raw_track_for_bridge(track, finalizer):
    from collisions import CollisionData, Point, get_collision_for_segment
    from gen_envs.heuristic_closure import prepare_prefix_for_closure
    from openrct2 import SEGMENTS

    if not hasattr(track, "elements") or not track.elements:
        raise ValueError("track has no elements")

    start_point = Point(finalizer.max_track_length[0] // 2, finalizer.max_track_length[1] // 2, 0)

    if hasattr(track, "rltg2_completed") and track.rltg2_completed:
        # Completed sidecars already contain entrance/exit attributes, but their
        # placement policy may have changed since they were generated. Use the
        # saved occupied coordinates to refresh those attributes without
        # replaying physics from an incomplete simulation state.
        if not hasattr(track, "coords") or len(track.coords) < len(track.elements):
            raise ValueError("completed track has no usable saved coordinates")
        completed_points = [
            {"pt": Point(x, y, z)}
            for y, x, z in track.coords
        ]
        if not track.add_entrance_exit(completed_points):
            raise ValueError("could not refresh entrance/exit")
        return track

    completion_start = time.perf_counter()
    pieces = list(track.elements)
    col_data = CollisionData.new(start_point, use_openrct_vehicle_physics=True)
    for piece in tqdm(pieces, desc="Replaying raw track", unit="piece", delay=10, leave=False):
        col_data = get_collision_for_segment(piece, col_data, verbose=False, stop_early=True, skip_flat=True)
        if col_data.collided:
            raise ValueError(f"raw track collides before completion at {SEGMENTS[piece[0]]}: {col_data.err_msg}")

    # Raw bridge exports use the original unsplit descent and unchained flat continuation.
    prepare_prefix_for_closure(pieces, col_data, raw_track=True)

    completion, col_datas = finalizer.complete_track(pieces)
    if len(completion) == 0:
        assert hasattr(finalizer, "last_completion_failure_reason")
        reason = finalizer.last_completion_failure_reason
        reason = reason or "track completion failed"
        raise ValueError(reason)

    track.elements = pieces + completion
    result = track.add_entrance_exit(list(col_datas[-1].points.values()))
    if not result:
        raise ValueError("could not add entrance/exit")
    track.rltg2_completed = True
    track_data = vars(track)
    if "completion_time_s" not in track_data:
        track.completion_time_s = time.perf_counter() - completion_start
    return track

def load_completed_bridge_track(track_path):
    track = load_bridge_track(track_path)
    ensure_bridge_entrance_exit(track)
    return track

def ensure_bridge_entrance_exit(track):
    if all(hasattr(track, attr) for attr in ("entrance", "exit", "e_delta", "coords")):
        return

    from collisions import CollisionData, get_collision_for_segment

    col_data = CollisionData.new(use_openrct_vehicle_physics=True)
    for element in track.elements:
        col_data = get_collision_for_segment(element, col_data)
    if not track.add_entrance_exit(list(col_data.points.values())):
        raise RuntimeError("Failed to rebuild bridge entrance/exit attributes")

def existing_measured_track_paths(stats_csv):
    stats_csv = Path(stats_csv)
    if not stats_csv.exists():
        return set()
    measured = set()
    with open(stats_csv, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("status") == "ok":
                measured.add(row.get("track_path"))
    return measured

def prepare_bridge_measurements(track_paths, track_dir, stats_csv, stats_jsonl, model_name, retest, skip_failed=False):
    if retest:
        for path in (Path(stats_csv), Path(stats_jsonl)):
            path.unlink(missing_ok=True)
        return track_paths, append_measured_stats

    previous = {}
    if Path(stats_csv).is_file():
        with open(stats_csv, newline="") as f:
            previous = {Path(row["track_path"]).name: row for row in csv.DictReader(f) if row.get("track_path")}
    save_row = partial(append_measured_stats, previous_names=previous.keys())
    measured = {}
    marker = f"_{model_name}_"
    for path in tqdm(track_dir.glob("G*..dill"), desc="Indexing measured RL tracks", unit="track", leave=False):
        stem = path.name.removesuffix("..dill")
        _, separator, identity = stem.rpartition(marker)
        preset, _, number = identity.rpartition("_")
        if separator and number.isdigit() and path.with_name(stem + ".td9").is_file():
            measured[(preset, int(number))] = path

    pending = []
    rating_fields = ("excitement", "intensity", "nausea")
    for path in tqdm(track_paths, desc="Checking saved RL bridge ratings", unit="track"):
        sidecar = measured.get(parse_generated_track_name(path))
        row = previous.get(path.name, {})
        if skip_failed and row.get("status") == "error":
            continue
        if sidecar is not None:
            import dill

            try:
                with sidecar.open("rb") as f:
                    track = dill.load(f)
            except (EOFError, dill.UnpicklingError):
                track = None
            fields = vars(track) if track is not None else {}
            ratings = [finite_float(fields.get(field)) for field in rating_fields]
            known = [fields.get(field + "_known") for field in rating_fields]
            if None not in ratings and False not in known:
                if row.get("status") == "ok" and ratings == [finite_float(row.get(field)) for field in rating_fields]:
                    continue
                # The bridge saves the rated pair before it logs the measurement.
                if all(flag is True for flag in known):
                    save_row(stats_csv, stats_jsonl, track_stats_row(path, track, "ok", "", None))
                    continue
            archive_unrated_track(sidecar)
        pending.append(path)
    return pending, save_row

def track_attribute(track, name):
    if track is None:
        return None
    try:
        return vars(track).get(name)
    except TypeError:
        return None

def track_stats_row(track_path, track, status, error, elapsed_s):
    preset_name, track_num = parse_generated_track_name(track_path)
    return {
        "track_path": str(track_path),
        "preset": preset_name,
        "track_num": track_num,
        "status": status,
        "error": error,
        "excitement": track_attribute(track, "excitement"),
        "intensity": track_attribute(track, "intensity"),
        "nausea": track_attribute(track, "nausea"),
        "value": track_attribute(track, "value"),
        "max_speed": track_attribute(track, "max_speed"),
        "average_speed": track_attribute(track, "average_speed"),
        "ride_time": track_attribute(track, "ride_time"),
        "ride_length": track_attribute(track, "ride_length"),
        "max_positive_vertical_g": track_attribute(track, "max_positive_vertical_g"),
        "max_negative_vertical_g": track_attribute(track, "max_negative_vertical_g"),
        "max_lateral_g": track_attribute(track, "max_lateral_g"),
        "total_air_time": track_attribute(track, "total_air_time"),
        "drops": track_attribute(track, "drops"),
        "highest_drop_height": track_attribute(track, "highest_drop_height"),
        "upkeep_cost": track_attribute(track, "upkeep_cost"),
        "build_cost": track_attribute(track, "build_cost"),
        "elapsed_s": elapsed_s,
        "rl_generation_time_s": track_attribute(track, "rl_generation_time_s"),
        "completion_time_s": track_attribute(track, "completion_time_s"),
        "num_backtracks": track_attribute(track, "num_backtracks"),
        "backtrack_units_removed": track_attribute(track, "backtrack_units_removed"),
    }

def append_measured_stats(stats_csv, stats_jsonl, row, previous_names=()):
    stats_csv = Path(stats_csv)
    name = Path(row["track_path"]).name
    write_header = not stats_csv.exists()
    replace = False
    if not write_header:
        with open(stats_csv, newline="") as f:
            reader = csv.DictReader(f)
            replace = name in previous_names or list(reader.fieldnames or []) != MEASURED_STATS_FIELDS
            if replace:
                existing_rows = [old for old in reader if Path(old.get("track_path") or "").name != name]
    target = stats_csv.with_suffix(".csv.tmp") if replace else stats_csv
    with open(target, "w" if replace else "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MEASURED_STATS_FIELDS)
        if write_header or replace:
            writer.writeheader()
        if replace:
            for old in existing_rows:
                writer.writerow({field: old.get(field, "") for field in MEASURED_STATS_FIELDS})
        writer.writerow({field: row.get(field, "") for field in MEASURED_STATS_FIELDS})
    if replace:
        target.replace(stats_csv)
    with open(stats_jsonl, "a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")

def bridge_worker_ports(base_port, worker_count):
    base_port = int(base_port)
    return [str(base_port + (2 * worker_index)) for worker_index in range(worker_count)]

def run_bridge_measurement_single(track_paths, track_dir, park_path, port, headless, screenshots, use_colors, stats_csv, stats_jsonl, measure_func, append_func, measure_extra_args=(), measure_trailing_args=()):
    from bridge import start_bridge

    headless = headless or not screenshots
    bridge = start_bridge(park_path, port=port, headless=headless)
    try:
        for track_path in tqdm(track_paths, desc="Measuring tracks in RCT", dynamic_ncols=True):
            row = measure_func(track_path, track_dir, *measure_extra_args, bridge, screenshots, headless, use_colors, *measure_trailing_args)
            append_func(stats_csv, stats_jsonl, row)
    finally:
        bridge.unbind()

def run_bridge_measurement_workers(track_paths, track_dir, park_path, port, screenshots, headless, use_colors, bridge_workers, worker_func, append_func, stats_csv, stats_jsonl, training_size=None, model_name="RLTrackGen3"):
    ports = bridge_worker_ports(port, bridge_workers)
    print(f"Measuring tracks with {bridge_workers} OpenRCT2 bridge workers on ports: {', '.join(ports)}")
    with multiprocessing.Manager() as manager:
        work_queue = manager.Queue()
        result_queue = manager.Queue()
        for track_path in track_paths:
            work_queue.put(str(track_path))
        for _worker_index in range(bridge_workers):
            work_queue.put(None)

        with ProcessPoolExecutor(max_workers=bridge_workers) as executor:
            futures = [
                executor.submit(
                    worker_func,
                    worker_index,
                    ports[worker_index],
                    str(track_dir),
                    str(park_path),
                    work_queue,
                    result_queue,
                    screenshots,
                    headless,
                    use_colors,
                    training_size,
                    model_name)
                for worker_index in range(bridge_workers)
            ]
            stopped_workers = 0
            with tqdm(total=len(track_paths), desc="Measuring tracks in RCT", dynamic_ncols=True) as progress:
                while stopped_workers < bridge_workers:
                    result = result_queue.get()
                    if result["kind"] == "row":
                        append_func(stats_csv, stats_jsonl, result["row"])
                        progress.update(1)
                    elif result["kind"] == "stopped":
                        stopped_workers += 1
                    elif result["kind"] == "error":
                        raise RuntimeError(f"Bridge worker {result['worker_index']} failed:\n{result['traceback']}")
            for future in futures:
                future.result()

def measure_generated_track(track_path, track_dir, bridge, screenshots, headless, use_colors,
                            model_name, load_track, prepare_track, measurement_goal):
    from track.track_io import save_track

    start_time = time.time()
    track = None
    status = "ok"
    error = ""
    try:
        track = load_track(track_path)
        if prepare_track is not None:
            track = prepare_track(track, track_path, track_dir)
        track.name = "X"
        bridge.test_td9_track(track, use_colors=use_colors)
        time.sleep(1)
        preset_name, track_num = parse_generated_track_name(track_path)
        goal = measurement_goal(track, preset_name)
        goal_name = format_goal_for_filename(goal)
        measured_name = (
            f"G{goal_name}_E{round(float(track.excitement), 2)}"
            f"__I{round(float(track.intensity), 2)}_{model_name}_{preset_name}_{track_num}")
        if screenshots and not headless:
            screenshot_path = track_dir / f"{measured_name}.png"
            bridge.capture_rct_window_to_file(str(screenshot_path))
        save_track(track, track_dir=str(track_dir), name=measured_name)
    except Exception as exc:
        status = "error"
        error = f"{type(exc).__name__}: {exc}"
        print(f"Error measuring {track_path}:", traceback.format_exc())
    elapsed_s = time.time() - start_time
    return track_stats_row(track_path, track, status, error, elapsed_s)

def run_bridge_worker(worker_index, port, track_dir, park_path, work_queue, result_queue, screenshots,
                      headless, use_colors, make_measurement, training_size, model_name):
    from bridge import start_bridge

    track_dir = Path(track_dir)
    bridge = None
    headless = headless or not screenshots
    try:
        measure = make_measurement(training_size, model_name)
        bridge = start_bridge(park_path, port=port, headless=headless)
        for track_path in tqdm(iter(work_queue.get, None), desc=f"Bridge worker {worker_index} tracks",
                               unit="track", leave=False, delay=10):
            row = measure(Path(track_path), track_dir, bridge, screenshots, headless, use_colors)
            result_queue.put({"kind": "row", "worker_index": worker_index, "row": row})
        result_queue.put({"kind": "stopped", "worker_index": worker_index})
    except Exception:
        result_queue.put({"kind": "error", "worker_index": worker_index, "traceback": traceback.format_exc()})
    finally:
        if bridge is not None:
            bridge.unbind()

def measure_bridge_directory(track_dir, park_path, port, headless, stats_csv, stats_jsonl, screenshots, retest,
                             use_colors, bridge_workers, training_size, model_name, skip_failed,
                             make_measurement, worker):
    track_dir = Path(track_dir)
    park_path = Path(park_path).expanduser().resolve()
    if not park_path.exists():
        raise FileNotFoundError(f"Park file does not exist: {park_path}")

    track_paths = find_generated_td9_tracks(track_dir)
    if not track_paths:
        raise FileNotFoundError(f"No generated {model_name} TD9 files found in {track_dir}")

    track_paths, save_row = prepare_bridge_measurements(
        track_paths, track_dir, stats_csv, stats_jsonl, model_name, retest, skip_failed=skip_failed)

    if not track_paths:
        print("No unmeasured generated tracks found.")
        return

    bridge_workers = max(1, min(int(bridge_workers), len(track_paths)))
    if screenshots and headless:
        print("Bridge screenshots requested, but --bridge-headless is set; screenshots will be skipped.")

    if bridge_workers == 1:
        measure = make_measurement(training_size, model_name)

        run_bridge_measurement_single(
            track_paths, track_dir, park_path, port, headless, screenshots, use_colors,
            stats_csv, stats_jsonl, measure, save_row)
        return

    run_bridge_measurement_workers(
        track_paths, track_dir, park_path, port, screenshots, headless, use_colors, bridge_workers,
        worker, save_row, stats_csv, stats_jsonl, training_size, model_name)

def measure_generation_output(measure_tracks, args, track_dir, stats_csv, stats_jsonl, summary_csv, model_name):
    measure_tracks(
        track_dir=track_dir, park_path=args.park, port=args.bridge_port, headless=args.bridge_headless,
        stats_csv=stats_csv, stats_jsonl=stats_jsonl, screenshots=args.bridge_screenshots,
        retest=args.bridge_retest, skip_failed=args.bridge_skip_failed, use_colors=args.bridge_use_colors,
        bridge_workers=args.bridge_workers or args.num_workers, model_name=model_name
    )
    write_measured_summary(summary_csv, read_measured_rows(stats_csv))
    print(f"Saved measured summary to: {summary_csv}")


def completed_track_paths(save_dir, track_num, model_name, suffix=".td9"):
    return glob(f"{save_dir}/*_{model_name}{track_num}{suffix}")

def has_completed_track_screenshot(save_dir, track_num, model_name):
    for td9_path in completed_track_paths(save_dir, track_num, model_name):
        screenshot_path = td9_path[:-4] + ".png"
        if os.path.exists(screenshot_path):
            return True
    return False

def saved_testing_result(path):
    with open(path, "rb") as f:
        track = dill.load(f)
    if not all(key + '_known' in vars(track) and vars(track)[key + '_known'] is True
               for key in ('excitement', 'intensity', 'nausea')):
        return None
    return {"status": "ok", "error": "", "error_detail": "",
            "excitement": float(track.excitement), "intensity": float(track.intensity), "nausea": float(track.nausea),
            "num_backtracks": vars(track).get("num_backtracks"),
            "backtrack_units_removed": vars(track).get("backtrack_units_removed")}

def completed_track_dill_path(save_dir, track_num, model_name):
    for td9_path in completed_track_paths(save_dir, track_num, model_name):
        dill_path = td9_path[:-4] + "..dill"
        if os.path.exists(dill_path):
            return dill_path
    return None

def testing_error_result(exc):
    detail = f"{type(exc).__name__}: {exc}"
    return {"status": "error", "error": testing_failure_error_type(detail), "error_detail": detail}

def process_untested_track(track_num, track_path, save_dir, rct_bridge, model_name, bridge_screenshots):
    from bridge import TrackTestingError
    from geo import Point
    from track.track_io import save_track

    if track_path.endswith(".td9"):
        track = load_completed_bridge_track(track_path)
    else:
        with open(track_path, "rb") as stream:
            track = dill.load(stream)
    backtracking_stats = {
        "num_backtracks": vars(track).get("num_backtracks"),
        "backtrack_units_removed": vars(track).get("backtrack_units_removed"),
    }
    points = [{"pt": Point(x, y, z)} for y, x, z in track.coords]
    if not track.add_entrance_exit(points, require_opposite_pair=False):
        print(f"No clear entrance/exit pair found for track {track_num}; testing the saved pair in OpenRCT2")
    track.name = 'X'
    save_track(track, f'X_completed_{track_num}', track_dir=save_dir)
    try:
        rct_bridge.test_td9_track(track)
    except TrackTestingError as exc:
        print(f"Skipping track {track_num}: {exc}")
        return {**testing_error_result(exc), **backtracking_stats}
    except Exception as exc:
        print("Error testing track in RCT2:", traceback.format_exc())
        return {**testing_error_result(exc), **backtracking_stats}

    goal_name = format_goal_for_filename(vars(track).get('goal'))
    name = f"G{goal_name}_E{round(float(track.excitement), 2)}__I{round(float(track.intensity), 2)}_{model_name}{track_num}"
    save_track(track, track_dir=save_dir, name=name)
    if bridge_screenshots:
        time.sleep(1)
        screenshot_path = f'{save_dir}/{name}.png'
        try:
            rct_bridge.capture_rct_window_to_file(screenshot_path)
            print(f"Saved screenshot for track {track_num} to {screenshot_path}")
        except Exception:
            print(f"Ratings saved for track {track_num}, but screenshot failed:", traceback.format_exc())
    return {"status": "ok", "error": "", "error_detail": "",
            "excitement": float(track.excitement), "intensity": float(track.intensity), "nausea": float(track.nausea),
            **backtracking_stats}

def resolve_bridge_track_dir(runtime_args, active_modes):
    path = runtime_args.get("bridge_track_dir")
    if path is None:
        return None
    if set(active_modes) != {"bridge"}:
        raise ValueError("bridge_track_dir requires bridge mode exclusively")
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Bridge track directory does not exist: {path}")
    return path

def run_tracknn_bridge_pass(save_dir, model_name, num_generation_threads, runtime_args):
    from bridge import start_bridge
    from paths import DEFAULT_PARK_PATH

    pending_track_ids_override = runtime_args.get("pending_track_ids")
    bridge_screenshots = bool(runtime_args.get("bridge_screenshots", platform.system() == "Darwin"))
    bridge_skip_failed = bool(runtime_args.get("bridge_skip_failed", False))
    print("Starting bridge pass for generated tracks")
    testing_results = load_testing_stats(save_dir)
    missing_ids = []
    bridge_jobs = []
    if pending_track_ids_override is None:
        bridge_track_ids = sorted(tracknn_generated_track_ids(save_dir, model_name))
    else:
        bridge_track_ids = sorted(track_id for track_id in pending_track_ids_override if track_id >= 0)
    for i in tqdm(bridge_track_ids, desc="Checking saved bridge ratings", disable=None):
        if bridge_skip_failed and testing_results.get(i, {}).get("status") == "error":
            continue
        track_path = f"{save_dir}/untested_{i}..dill"
        final_track_path = completed_track_dill_path(save_dir, i, model_name)
        if final_track_path is not None:
            previous_result = saved_testing_result(final_track_path)
            if previous_result is not None:
                testing_results[i] = previous_result
                if not bridge_screenshots or has_completed_track_screenshot(save_dir, i, model_name):
                    continue
            else:
                # Old bridge outputs may contain unknown ratings filled
                # with zeros. Preserve them outside the measured-file set.
                final_track_path = archive_unrated_track(final_track_path)
        if final_track_path is not None:
            bridge_jobs.append((i, final_track_path))
        elif os.path.exists(track_path):
            bridge_jobs.append((i, track_path))
        elif os.path.exists(f"{save_dir}/untested_{i}.td9"):
            bridge_jobs.append((i, f"{save_dir}/untested_{i}.td9"))
        else:
            final_td9s = completed_track_paths(save_dir, i, model_name)
            if final_td9s:
                bridge_jobs.append((i, final_td9s[0]))
            else:
                missing_ids.append(i)

    save_testing_stats(save_dir, testing_results)
    if not bridge_jobs:
        print("Bridge pass found no tracks requiring testing or screenshots")
        if missing_ids:
            print(f"Bridge pass skipped {len(missing_ids)} track ids with no saved generated track: {missing_ids[:10]}")
        return

    bridge_worker_count = min(max(1, num_generation_threads), len(bridge_jobs))
    print(f"Using {bridge_worker_count} RCT bridge threads")
    job_queue = queue.Queue()
    for job in bridge_jobs:
        job_queue.put(job)

    failures = []
    worker_failures = []
    failures_lock = threading.Lock()
    progress_lock = threading.Lock()

    def bridge_worker(worker_index, progress_bar):
        port = 5550 + worker_index * 2
        rct_bridge = None
        try:
            print(f"Starting RCT bridge worker {worker_index} on port {port}")
            rct_bridge = start_bridge(DEFAULT_PARK_PATH, port=port, headless=not bridge_screenshots)
            while True:
                try:
                    track_num, track_path = job_queue.get_nowait()
                except queue.Empty:
                    break

                try:
                    outcome = process_untested_track(track_num, track_path, save_dir, rct_bridge, model_name, bridge_screenshots)
                except Exception as exc:
                    outcome = testing_error_result(exc)
                    print(f"Error processing untested track {track_num}:", traceback.format_exc())
                finally:
                    job_queue.task_done()
                with failures_lock:
                    testing_results[track_num] = outcome
                    save_testing_stats(save_dir, testing_results)
                    if outcome["status"] != "ok":
                        failures.append((track_num, outcome["error"]))
                with progress_lock:
                    progress_bar.update(1)
        except Exception:
            with failures_lock:
                worker_failures.append((f"worker-{worker_index}", traceback.format_exc()))
            print(f"RCT bridge worker {worker_index} failed:", traceback.format_exc())
        finally:
            if rct_bridge is not None:
                try:
                    rct_bridge.unbind()
                except Exception:
                    print(f"Error shutting down RCT bridge worker {worker_index}:", traceback.format_exc())

    with tqdm(total=len(bridge_jobs), desc="Testing generated tracks in RCT", dynamic_ncols=True, disable=None) as bridge_pbar:
        workers = [
            threading.Thread(target=bridge_worker, args=(worker_index, bridge_pbar), daemon=True)
            for worker_index in range(bridge_worker_count)
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()

    if missing_ids:
        print(f"Bridge pass skipped {len(missing_ids)} track ids with no saved generated track: {missing_ids[:10]}")
    if failures:
        print(f"Bridge pass had {len(failures)} failures: {failures[:5]}")
    if worker_failures or not job_queue.empty():
        raise RuntimeError(f"Bridge pass failed: {len(worker_failures)} worker failures; {job_queue.qsize()} tracks were not attempted.")
