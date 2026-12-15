# trackrl

"""Schedule fixed random attempts and track quotas for the RL and TrackNN generators."""

import os
import math
import time
import zlib
import queue
import tempfile
import traceback
import multiprocessing
from pathlib import Path
from contextlib import ExitStack
from collections import Counter, deque
from multiprocessing.managers import SyncManager
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait

import dill
from tqdm import tqdm

from utils import row_int
from generation_cli import random_attempt_budget
from generation_log import record_tracknn_astar_stats, tracknn_generated_track_ids, write_tracknn_astar_stats
from generation_reports import report_track_quotas, tracknn_failure_error_type, write_tracknn_failure_stats

PROJECT_ROOT = Path(__file__).resolve().parent

def random_episode_seed(seed, preset_name, track_num):
    import numpy as np

    preset_seed = zlib.crc32(preset_name.encode("utf-8"))
    return int(np.random.SeedSequence([seed, preset_seed, track_num]).generate_state(1)[0])

def random_attempt_jobs(args, presets, existing_rows, action_selection, *, reject_duplicates):
    attempt_count = random_attempt_budget(args.num_attempts_per_preset)
    jobs = []
    for preset_name, targets in presets:
        completed_ids = set()
        for row in tqdm(existing_rows, desc=f"Checking {preset_name} random attempts", unit="attempt", delay=10):
            if row.get("preset") != preset_name:
                continue
            track_num = int(row["track_num"])
            expected_seed = random_episode_seed(args.seed, preset_name, track_num)
            if row.get("action_selection") != action_selection or int(row["episode_seed"]) != expected_seed:
                raise ValueError("Existing attempts do not match this random policy and seed; use a fresh output directory")
            if reject_duplicates and track_num in completed_ids:
                raise ValueError(f"Duplicate random attempt: {preset_name}/{track_num}")
            completed_ids.add(track_num)
        missing_ids = [track_num for track_num in range(attempt_count) if track_num not in completed_ids]
        for offset in range(0, len(missing_ids), args.chunk_size):
            jobs.append((preset_name, targets, missing_ids[offset:offset + args.chunk_size]))
    return jobs

def run_random_attempt_jobs(jobs, num_workers, init_worker, initargs, generate_chunk, cleanup_worker, postfix, progress_desc):
    if not jobs:
        print("All requested random-action attempts are already recorded.")
        return []

    new_rows = []
    total = sum(len(track_ids) for _preset, _targets, track_ids in jobs)
    with tqdm(total=total, desc=progress_desc, dynamic_ncols=True) as progress:
        with ExitStack() as resources:
            if num_workers == 1:
                init_worker(*initargs)
                resources.callback(cleanup_worker)
                chunks = (generate_chunk(*job) for job in jobs)
            else:
                executor = resources.enter_context(ProcessPoolExecutor(
                    max_workers=min(num_workers, len(jobs)), initializer=init_worker, initargs=initargs))
                futures = [executor.submit(generate_chunk, *job) for job in jobs]
                chunks = (future.result() for future in as_completed(futures))
            for rows in chunks:
                new_rows.extend(rows)
                progress.update(len(rows))
                progress.set_postfix(**postfix(new_rows))
    return new_rows

def next_track_num(track_dir, preset_name, existing_rows=()):
    max_track_num = max((
        int(row["track_num"]) for row in existing_rows
        if row.get("preset") == preset_name and str(row.get("track_num", "")).isdigit()), default=-1)
    marker = f"-{preset_name}-track"
    for path in Path(track_dir).glob(f"*{marker}*.td9"):
        raw = path.stem.rsplit(marker, 1)[-1]
        if raw.isdigit():
            max_track_num = max(max_track_num, int(raw))
    return max_track_num + 1

def preset_track_counts(presets, num_tracks, track_dir, count_existing_dir, track_label):
    if count_existing_dir is None:
        count_dir = track_dir
    else:
        count_existing_dir = str(count_existing_dir).strip()
        count_dir = Path(count_existing_dir).expanduser() if count_existing_dir else None

    if count_dir is not None and not count_dir.is_absolute():
        count_dir = PROJECT_ROOT / count_dir

    existing_counts = {}
    remaining_counts = {}
    print(f"Existing {track_label} tracks counted toward target:")
    for name, _targets in tqdm(presets, desc="Counting existing tracks by preset", unit="preset", delay=10):
        existing = count_existing_closed_tracks(count_dir, name) if count_dir is not None else 0
        existing_counts[name] = existing
        remaining_counts[name] = max(0, num_tracks - existing)
        print(f"  {name}: existing={existing}, target={num_tracks}, remaining={remaining_counts[name]}")
    return existing_counts, remaining_counts

def generate_preset_quotas(args, presets, num_tracks, remaining_counts, track_dir, existing_rows,
                          initialize, cleanup, generate_local, generate_parallel):
    active = [(name, targets) for name, targets in presets if remaining_counts[name] > 0]
    if not active:
        return []

    new_rows = []
    with ExitStack() as resources:
        if args.num_workers == 1:
            initialize()
            resources.callback(cleanup)
            executor = None
        else:
            worker_count = min(args.num_workers, math.ceil(num_tracks / args.chunk_size))
            executor = resources.enter_context(ProcessPoolExecutor(max_workers=worker_count, initializer=initialize))

        for index, (name, targets) in enumerate(tqdm(active, desc="Generating track presets", unit="preset", delay=10)):
            start = next_track_num(track_dir, name, existing_rows)
            preset_args = (name, targets, remaining_counts[name], args.chunk_size, start, args.max_attempts_per_preset)
            if executor is None:
                rows = generate_local(*preset_args)
            else:
                rows = generate_parallel(
                    executor, *preset_args, args.max_in_flight or (worker_count * 2), worker_count,
                    cleanup_workers=index == len(active) - 1)
            new_rows.extend(rows)
    return new_rows

def run_track_quotas(args, presets, num_tracks, track_dir, paths, existing_rows,
                     initialize, cleanup, generate_local, generate_parallel, *,
                     summary_fields, failure_counts_func, track_label):
    existing_counts, remaining_counts = preset_track_counts(
        presets, num_tracks, track_dir, args.count_existing_dir, track_label)
    new_rows = generate_preset_quotas(
        args, presets, num_tracks, remaining_counts, track_dir, existing_rows,
        initialize, cleanup, generate_local, generate_parallel)
    report_track_quotas(
        paths, presets, existing_rows, new_rows, num_tracks, existing_counts,
        summary_fields=summary_fields, failure_counts_func=failure_counts_func, track_label=track_label)

def count_existing_closed_tracks(search_dir, preset_name):
    marker = f"-{preset_name}-track"
    return sum(1 for path in Path(search_dir).rglob(f"*{marker}*.td9") if path.is_file())

def generate_quota_serial(preset_name, targets, needed_closed, chunk_size, start_track_num, max_attempts, *, generate_chunk, postfix, desc_suffix):
    rows = []
    saved = 0
    attempts = 0
    next_num = int(start_track_num)

    with tqdm(total=needed_closed, desc=f"{preset_name} {desc_suffix}", dynamic_ncols=True) as progress:
        while saved < needed_closed and (not max_attempts or attempts < max_attempts):
            take = min(chunk_size, needed_closed)
            if max_attempts:
                take = min(take, max_attempts - attempts)
            if take <= 0:
                break
            track_ids = list(range(next_num, next_num + take))
            next_num += take
            chunk_rows = generate_chunk(preset_name, targets, track_ids)
            attempts += len(chunk_rows)
            rows.extend(chunk_rows)
            newly_saved = sum(row_int(row, "saved") for row in chunk_rows)
            saved += newly_saved
            progress.update(newly_saved)
            progress.set_postfix(**postfix(rows, saved=saved, attempts=attempts))
    return rows

def _generation_queue_worker(preset_name, targets, work_queue, result_queue, generate_chunk, cleanup=None, cleanup_on_stop=False):
    chunks = iter(work_queue.get, None)
    for track_ids in tqdm(chunks, desc=f"{preset_name} worker chunks", unit="chunk", leave=False, delay=10):
        try:
            rows = generate_chunk(preset_name, targets, track_ids)
        except Exception:
            result_queue.put({"kind": "error", "track_ids": track_ids, "traceback": traceback.format_exc()})
        else:
            result_queue.put({"kind": "rows", "track_ids": track_ids, "rows": rows})
    if cleanup_on_stop and cleanup is not None:
        try:
            cleanup()
        except Exception:
            result_queue.put({"kind": "error", "track_ids": [], "traceback": traceback.format_exc()})
            return
    result_queue.put({"kind": "stopped"})

def generate_quota_parallel(executor, preset_name, targets, needed_closed, chunk_size, start_track_num,
                            max_attempts, max_in_flight, worker_count, cleanup_workers=False, *,
                            generate_chunk, cleanup, postfix, desc_suffix):
    rows = []
    saved = 0
    attempts = 0
    submitted = 0
    next_num = int(start_track_num)
    active_chunks = 0
    stop_signals_sent = False
    max_in_flight = max(1, int(max_in_flight))
    worker_count = max(1, int(worker_count))

    def submit_one():
        nonlocal submitted, next_num, active_chunks
        if max_attempts and submitted >= max_attempts:
            return False
        take = min(chunk_size, needed_closed)
        if max_attempts:
            take = min(take, max_attempts - submitted)
        if take <= 0:
            return False
        track_ids = list(range(next_num, next_num + take))
        next_num += take
        submitted += take
        active_chunks += 1
        work_queue.put(track_ids)
        return True

    def should_stop():
        if saved >= needed_closed:
            return True
        if max_attempts and submitted >= max_attempts and active_chunks == 0:
            return True
        return False

    def send_stop_signals():
        nonlocal stop_signals_sent
        if stop_signals_sent:
            return
        for _worker_index in range(worker_count):
            work_queue.put(None)
        stop_signals_sent = True

    with multiprocessing.Manager() as manager:
        work_queue = manager.Queue()
        result_queue = manager.Queue()
        worker_futures = [
            executor.submit(
                _generation_queue_worker,
                preset_name,
                targets,
                work_queue,
                result_queue,
                generate_chunk,
                cleanup,
                cleanup_workers)
            for _worker_index in range(worker_count)
        ]
        stopped_workers = 0

        with tqdm(total=needed_closed, desc=f"{preset_name} {desc_suffix}", dynamic_ncols=True) as progress:
            while active_chunks < max_in_flight and submit_one():
                pass
            while True:
                if should_stop():
                    send_stop_signals()
                result = result_queue.get()
                if result["kind"] == "stopped":
                    stopped_workers += 1
                    if stopped_workers >= worker_count:
                        break
                    continue
                if result["kind"] == "error":
                    send_stop_signals()
                    for future in worker_futures:
                        future.result()
                    raise RuntimeError(f"Error generating track chunk {result['track_ids']}:\n{result['traceback']}")

                active_chunks -= 1
                chunk_rows = result["rows"]
                rows.extend(chunk_rows)
                attempts += len(chunk_rows)
                newly_saved = sum(row_int(row, "saved") for row in chunk_rows)
                saved += newly_saved
                progress.update(newly_saved)
                progress.set_postfix(**postfix(rows, saved=saved, attempts=attempts))
                while saved < needed_closed and active_chunks < max_in_flight and submit_one():
                    pass

        for future in worker_futures:
            future.result()
    return rows

def _check_generation_result(summary, worker_failures):
    if worker_failures:
        raise RuntimeError("Generation worker failed: " + worker_failures[0])
    if summary["actual_num_tracks"] < summary["desired_num_tracks"]:
        raise RuntimeError(f"Generation incomplete: saved {summary['actual_num_tracks']} of {summary['desired_num_tracks']} requested tracks; see generation_failure_stats.csv for failed attempts.")

def run_tracknn_generation(save_dir, model_name, env_name, generation_args, runtime_args, *,
                           instantiate_generator, build_resolved_run_config, finalize_generated_track,
                           seed_generation_job, run_process_job):
    num_tracks_to_generate = generation_args["num_tracks_to_generate"]
    num_generation_threads = generation_args["num_generation_threads"]
    pending_track_ids_override = runtime_args.get("pending_track_ids")
    generation_work_queue = runtime_args.get("generation_work_queue")
    suppress_generation_stats = bool(runtime_args.get("suppress_generation_stats", False))
    show_generation_progress_bar = bool(runtime_args.get("show_generation_progress_bar", runtime_args.get("generation_show_progress", True)))
    worker_progress_queue = runtime_args.get("generation_progress_queue")
    print("Generating tracks")

    gen_workers = max(1, num_generation_threads)

    queue_generation_mode = generation_work_queue is not None
    target_generation_mode = pending_track_ids_override is None and not queue_generation_mode
    saved_track_ids = tracknn_generated_track_ids(save_dir, model_name)
    next_track_id = max(saved_track_ids, default=-1) + 1
    failure_counts = Counter()
    failure_reasons = []
    worker_failures = []
    final_rating_totals = {
        "excitement": 0.0,
        "intensity": 0.0,
        "nausea": 0.0,
    }
    final_rating_count = 0
    astar_stats_records = []

    if target_generation_mode:
        pending_ids = []
    else:
        pending_ids = [
            track_id
            for track_id in pending_track_ids_override
            if track_id >= 0 and track_id not in saved_track_ids
        ]
    if not target_generation_mode:
        gen_workers = min(gen_workers, max(1, len(pending_ids)))

    def record_failure(reason, track_num):
        error_type = tracknn_failure_error_type(reason)
        failure_counts[error_type] += 1
        failure_reasons.append({
            "track_num": track_num,
            "error_type": error_type,
            "reason": reason or "unknown generation failure",
        })

    def record_final_track_ratings(ratings):
        nonlocal final_rating_count
        if ratings is None:
            return
        for metric_name in final_rating_totals:
            final_rating_totals[metric_name] += float(ratings[metric_name])
        final_rating_count += 1

    def mean_final_track_ratings():
        if final_rating_count == 0:
            return {}
        return {
            metric_name: final_rating_totals[metric_name] / final_rating_count
            for metric_name in final_rating_totals
        }

    def update_generation_postfix(generation_pbar):
        means = mean_final_track_ratings()
        if means:
            postfix = {
                "mean_e": f"{means['excitement']:.2f}",
                "mean_i": f"{means['intensity']:.2f}",
                "mean_n": f"{means['nausea']:.2f}",
            }
        else:
            postfix = {
                "mean_e": "n/a",
                "mean_i": "n/a",
                "mean_n": "n/a",
            }
        postfix["generated"] = f"{min(len(saved_track_ids), num_tracks_to_generate)}/{num_tracks_to_generate}"
        postfix["failed"] = str(sum(failure_counts.values()))
        generation_pbar.set_postfix(postfix)

    def emit_generation_progress(track_num, completed, failure_reason, ratings, astar_stats):
        if worker_progress_queue is None:
            return
        worker_progress_queue.put({
            "track_num": track_num,
            "completed": bool(completed),
            "failure_reason": failure_reason,
            "ratings": ratings,
            "astar_stats": astar_stats or {},
        })

    def generation_summary():
        current_saved_ids = tracknn_generated_track_ids(save_dir, model_name)
        return {
            "desired_num_tracks": num_tracks_to_generate,
            "actual_num_tracks": len(current_saved_ids),
            "failed_num_tracks": sum(failure_counts.values()),
            "failure_counts": dict(failure_counts),
            "failure_reasons": list(failure_reasons),
            "astar_stats": list(astar_stats_records),
            "final_track_rating_count": final_rating_count,
            "final_track_rating_totals": dict(final_rating_totals),
            "mean_final_track_ratings": mean_final_track_ratings(),
        }

    if target_generation_mode and len(saved_track_ids) >= num_tracks_to_generate:
        print(f"Found {len(saved_track_ids)} generated tracks; target is already satisfied.")
        return generation_summary()
    if gen_workers > 1:
        print(f"Using {gen_workers} generation processes")

    def build_generation_process_config(work_queue, progress_queue):
        child_config = build_resolved_run_config()
        child_config["modes"] = ["generate"]
        child_generation_config = child_config.setdefault("model_generation_config", {})
        child_generation_config["num_generation_threads"] = 1
        child_generation_config["rct_bridge"] = False
        child_config.setdefault("runtime_args", {})
        child_config["runtime_args"].update({
            "pending_track_ids": [],
            "generation_work_queue": work_queue,
            "generation_progress_queue": progress_queue,
            "skip_metrics": True,
            "suppress_generation_stats": True,
            "skip_save_run_config": True,
            "generation_show_progress": False,
            "show_generation_progress_bar": False,
        })
        return child_config

    def next_generation_track_id():
        nonlocal next_track_id
        track_id = next_track_id
        next_track_id += 1
        return track_id

    def record_attempt(progress, track_id, completed, failure_reason, ratings, astar_stats):
        record_tracknn_astar_stats(astar_stats_records, save_dir, track_id, completed, failure_reason, astar_stats)
        if completed:
            saved_track_ids.add(track_id)
            record_final_track_ratings(ratings)
        else:
            record_failure(failure_reason, track_id)
        if completed or not target_generation_mode:
            progress.update(1)
        update_generation_postfix(progress)

    progress_total = num_tracks_to_generate if target_generation_mode else len(pending_ids)
    progress_initial = min(len(saved_track_ids), num_tracks_to_generate) if target_generation_mode else 0
    with tqdm(total=progress_total, initial=progress_initial, desc=f"Generating {env_name} tracks",
              dynamic_ncols=True, disable=None if show_generation_progress_bar else True) as generation_pbar:
        update_generation_postfix(generation_pbar)
        if gen_workers == 1:
            worker = instantiate_generator(load_model=True)
            pending_index = 0
            while True:
                if queue_generation_mode:
                    i = generation_work_queue.get()
                    if i is None:
                        break
                elif target_generation_mode:
                    if len(saved_track_ids) >= num_tracks_to_generate:
                        break
                    i = next_generation_track_id()
                else:
                    if pending_index >= len(pending_ids):
                        break
                    i = pending_ids[pending_index]
                    pending_index += 1
                completed = False
                failure_reason = None
                ratings = None
                astar_stats = {}
                seed_generation_job(i)
                start_time = time.time()
                try:
                    track, final_col_data = worker.gen_track(i, show_progress=False, seed=i)
                    elapsed = time.time() - start_time
                    assert hasattr(worker, "last_failure_reason")
                    failure_reason = worker.last_failure_reason
                    if hasattr(worker, "goal"):
                        worker_goal = worker.goal
                    else:
                        worker_goal = None
                    completed, failure_reason, ratings, astar_stats = finalize_generated_track(
                        i,
                        track,
                        final_col_data,
                        elapsed,
                        worker_goal,
                        save_dir,
                        failure_reason=failure_reason,
                    )
                except Exception as exc:
                    failure_reason = f"exception during generation: {type(exc).__name__}: {exc}"
                    print(f"Error generating track {i} on attempt 1:", traceback.format_exc())
                    worker_failures.append(failure_reason)
                record_attempt(generation_pbar, i, completed, failure_reason, ratings, astar_stats)
                emit_generation_progress(i, completed, failure_reason, ratings if completed else None, astar_stats)
                if worker_failures:
                    break
        else:
            context = multiprocessing.get_context("spawn")
            with ExitStack() as stack:
                address = None
                if os.name == "posix":
                    # A long TMPDIR can exceed the Unix socket path limit on macOS.
                    socket_dir = stack.enter_context(tempfile.TemporaryDirectory(dir="/tmp", prefix="tn-"))
                    address = os.path.join(socket_dir, "queues")
                manager = stack.enter_context(SyncManager(address=address, ctx=context))
                progress_queue = manager.Queue()
                processed_progress_track_ids = set()
                with ProcessPoolExecutor(max_workers=gen_workers, mp_context=context) as executor:
                    work_queue = manager.Queue()
                    pending_queue = deque(pending_ids)
                    active_track_ids = set()
                    worker_futures = []
                    stop_signals_sent = False
                    max_in_flight_tracks = gen_workers

                    def record_progress_message(message):
                        track_num = int(message["track_num"])
                        if track_num in processed_progress_track_ids:
                            return
                        processed_progress_track_ids.add(track_num)
                        active_track_ids.discard(track_num)
                        record_attempt(
                            generation_pbar, track_num, message["completed"], message.get("failure_reason"),
                            message.get("ratings"), message.get("astar_stats"),
                        )

                    def drain_progress_queue():
                        while True:
                            try:
                                message = progress_queue.get_nowait()
                            except queue.Empty:
                                break
                            record_progress_message(message)

                    def enqueue_next_track():
                        if target_generation_mode:
                            if len(saved_track_ids) + len(active_track_ids) >= num_tracks_to_generate:
                                return False
                            track_id = next_generation_track_id()
                        else:
                            if not pending_queue:
                                return False
                            track_id = pending_queue.popleft()
                        active_track_ids.add(track_id)
                        work_queue.put(track_id)
                        return True

                    def fill_work_queue():
                        while len(active_track_ids) < max_in_flight_tracks and enqueue_next_track():
                            pass

                    def should_stop_workers():
                        if target_generation_mode:
                            return len(saved_track_ids) >= num_tracks_to_generate
                        return not pending_queue and not active_track_ids

                    def send_stop_signals():
                        nonlocal stop_signals_sent
                        if stop_signals_sent:
                            return
                        for _worker_index in range(gen_workers):
                            work_queue.put(None)
                        stop_signals_sent = True

                    payload = dill.dumps(build_generation_process_config(work_queue, progress_queue))
                    for _ in range(gen_workers):
                        worker_futures.append(executor.submit(run_process_job, payload))

                    fill_work_queue()
                    while worker_futures:
                        if should_stop_workers():
                            send_stop_signals()
                        elif not stop_signals_sent:
                            fill_work_queue()
                        done, _ = wait(list(worker_futures), timeout=0.5, return_when=FIRST_COMPLETED)
                        drain_progress_queue()
                        if not done:
                            continue
                        for future in done:
                            worker_futures.remove(future)
                            failure_reason = None
                            try:
                                result = future.result()
                            except Exception as exc:
                                failure_reason = f"exception during generation: {type(exc).__name__}: {exc}"
                                print("Error generating tracks in worker:", traceback.format_exc())
                            else:
                                drain_progress_queue()
                                if result.get("failure_reason"):
                                    failure_reason = result["failure_reason"]
                                    if result.get("traceback"):
                                        print("Error generating tracks in worker:", result["traceback"])
                            if failure_reason is not None:
                                worker_failures.append(failure_reason)
                                send_stop_signals()
                                for track_id in list(active_track_ids):
                                    record_progress_message({"track_num": track_id, "completed": False, "failure_reason": failure_reason})
                    drain_progress_queue()
    
    summary = generation_summary()
    if not suppress_generation_stats:
        write_tracknn_astar_stats(save_dir, astar_stats_records)
        write_tracknn_failure_stats(save_dir, summary)
    if worker_failures or target_generation_mode:
        _check_generation_result(summary, worker_failures)
    return summary
