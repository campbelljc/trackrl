# trackrl

"""Batch conversion and sorting of RollerCoaster Tycoon track files."""

import os
import pickle
import shutil
from glob import glob
from pprint import pprint
from collections import defaultdict

from tqdm import tqdm

from paths import DEFAULT_PARK_PATH
from track.track_io import TYPE_MAZE, load_track

def sort_tracks(track_dir):
    files = sorted(glob(f"{track_dir}/*.td9"))
    print("Total TD9s in directory:", len(files))
    files = enumerate(tqdm(files, desc="Sorting TD9 tracks", disable=None))

    wooden = []
    for i, path in files:
        track = load_track(path, ride_type=TYPE_MAZE)
        if track is None:
            continue
        wooden.append(path)
        shutil.copy(path, './maze_tracks/park_exports/' + path.split('/')[-1])

    print(len(wooden))

def convert_tracks(track_dir, port=5555):
    import bridge

    files = sorted(glob(f"{track_dir}/*.[tT][dD]6"))
    print("Total TD6s in directory:", len(files))
    if not files:
        return

    rct_bridge = bridge.start_bridge(DEFAULT_PARK_PATH, port=port, headless=True)
    try:
        for path in tqdm(files, desc="Converting TD6 tracks"):
            rct_bridge.test_td6_track(path, save_path=os.path.splitext(path)[0] + ".td9")
    finally:
        rct_bridge.unbind()

def convert_tracks_and_get_excitement(track_dir, save_subfolder='journal_wooden_rc_td9', num_workers=None, starting_port=5555):
    import queue
    import tempfile
    import threading
    import traceback

    converted_track_data_path = "converted_track_data.pkl"
    result_data = defaultdict(list)
    if os.path.exists(converted_track_data_path):
        with open(converted_track_data_path, "rb") as f:
            result_data = defaultdict(list, pickle.load(f))

    import bridge

    if not os.path.exists(save_subfolder):
        os.makedirs(save_subfolder)

    files = sorted(glob(f"{track_dir}/*.*6"))
    print("Total TD6s in directory:", len(files))
    converted_paths = {path for paths in result_data.values() for path in paths}
    jobs = []
    for path in files:
        if path in converted_paths:
            #print("Converted:", path)
            continue

        name = os.path.basename(path)
        success_path = os.path.join(save_subfolder, f"{name}.td9")
        if os.path.exists(success_path):
            #print("Exists:", success_path)
            continue

        jobs.append((path, success_path))

    if not jobs:
        #pprint(result_data)
        print("No TD6 tracks require conversion")
        input("done collecting/converting tracks - press enter to continue")
        return

    if num_workers is None:
        num_workers = int(os.environ.get("TRACK_IO_CONVERT_WORKERS", "4"))
    num_workers = max(1, min(int(num_workers), max(1, len(jobs))))
    starting_port = int(starting_port)
    if starting_port % 5 != 0:
        raise ValueError(f"starting_port must be a multiple of 5, got {starting_port}")

    result_lock = threading.Lock()
    progress_lock = threading.Lock()
    job_queue = queue.Queue()
    for job in jobs:
        job_queue.put(job)

    def save_result_data_locked():
        output_dir = os.path.dirname(os.path.abspath(converted_track_data_path))
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".converted_track_data.",
            suffix=".tmp",
            dir=output_dir,
            delete=False,
        ) as f:
            pickle.dump(result_data, f)
            temp_path = f.name
        os.replace(temp_path, converted_track_data_path)

    def record_result(path, result):
        err_msg = result.get("err_msg", "success")
        with result_lock:
            if path not in result_data[err_msg]:
                result_data[err_msg].append(path)
            save_result_data_locked()

    def start_rct_bridge(worker_index):
        port = starting_port + worker_index * 5
        print(f"Starting RCT bridge worker {worker_index} on port {port}")
        return bridge.start_bridge(DEFAULT_PARK_PATH, port=port, headless=True)

    def stop_rct_bridge(rct_bridge, worker_index):
        if rct_bridge is None:
            return
        try:
            if rct_bridge.bound:
                rct_bridge.unbind()
        except Exception:
            print(f"Error shutting down RCT bridge worker {worker_index}:", traceback.format_exc())

    def restart_rct_bridge(rct_bridge, worker_index):
        stop_rct_bridge(rct_bridge, worker_index)
        return start_rct_bridge(worker_index)

    def bridge_worker(worker_index, progress_bar):
        rct_bridge = None
        processed_since_restart = 0
        try:
            rct_bridge = start_rct_bridge(worker_index)
            while True:
                try:
                    path, success_path = job_queue.get_nowait()
                except queue.Empty:
                    break

                try:
                    result = rct_bridge.test_td6_track(path, save_path=success_path)
                except Exception:
                    result = {
                        "err_no": -1,
                        "err_msg": "Exception converting track",
                        "traceback": traceback.format_exc(),
                    }
                    print(f"Error converting {path} on worker {worker_index}:", result["traceback"])
                    try:
                        rct_bridge = restart_rct_bridge(rct_bridge, worker_index)
                        processed_since_restart = 0
                    except Exception:
                        print(f"Error restarting RCT bridge worker {worker_index}:", traceback.format_exc())
                        break
                else:
                    processed_since_restart += 1
                    err_no = result.get("err_no", -1)
                    if processed_since_restart >= 500 or err_no not in (0, "0"):
                        try:
                            rct_bridge = restart_rct_bridge(rct_bridge, worker_index)
                            processed_since_restart = 0
                        except Exception:
                            print(f"Error restarting RCT bridge worker {worker_index}:", traceback.format_exc())
                            break
                finally:
                    record_result(path, result)
                    job_queue.task_done()
                    with progress_lock:
                        progress_bar.update(1)
        except Exception:
            print(f"RCT bridge worker {worker_index} failed:", traceback.format_exc())
        finally:
            stop_rct_bridge(rct_bridge, worker_index)

    print(f"Converting {len(jobs)} TD6 tracks with {num_workers} RCT bridge workers")
    with tqdm(total=len(jobs), desc="Converting TD6 tracks in RCT", dynamic_ncols=True, disable=None) as progress_bar:
        workers = [
            threading.Thread(target=bridge_worker, args=(worker_index, progress_bar), daemon=True)
            for worker_index in range(num_workers)
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()

    remaining_jobs = job_queue.qsize()
    if remaining_jobs:
        print(f"Warning: {remaining_jobs} TD6 tracks were not processed because all bridge workers exited.")

    with result_lock:
        save_result_data_locked()

    pprint(result_data)
    input("done collecting/converting tracks - press enter to continue")

def copy_tracks_to_folder(input_dir, output_dir):
    extensions = ['td4', 'td6']
    extensions.extend([x.upper() for x in extensions])
    track_files = []
    for ext in extensions:
        files = []
        for track_file in glob(f"{input_dir}/**/*.{ext}", recursive=True):
            files.append(track_file)
        print(ext, len(files))
        track_files.extend(files)
    print("Num tracks:", len(track_files))
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    for track_file in tqdm(track_files, desc="Copying track files", disable=None):
        shutil.copy(track_file, output_dir)
