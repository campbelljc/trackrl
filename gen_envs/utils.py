# trackrl

import traceback
from bisect import bisect_right

import numpy as np
from tqdm import tqdm

MAX_SEQ_LEN = 256
GRID_SHAPE = (32, 32, 32, 1)
CROP_SIZE = (11, 11, 11)
CROP_SHAPE = (*CROP_SIZE, 1)

class _TqdmWriter:
    def __init__(self, f, desc):
        self.f = f
        self.progress = tqdm(desc=desc, unit="B", unit_scale=True)

    def write(self, data):
        written = self.f.write(data)
        self.progress.update(written)
        return written

    def flush(self):
        return self.f.flush()

    def close(self):
        self.progress.close()


def _metric_ratio(numerator, denominator):
    if denominator <= 0.0:
        return None
    return float(numerator / denominator)

def speed_input_window(env, window_size, speeds=None):
    window = np.zeros((1, window_size, 3), dtype=np.float32)
    if speeds is not None:
        recent = speeds[-window_size:]
        if len(recent):
            window[0, -len(recent):] = recent
        return window

    last_step = len(env.block_pieces) if env.piece_based else len(env.col_datas) - 1
    for offset in range(min(last_step, window_size)):
        step = last_step - offset
        # Partial block pieces inherit physics from the last completed segment.
        segment = bisect_right(env.step_of_last_full_elements, step) - 1 if env.piece_based else step
        if segment > 0:
            col_data = env.col_datas[segment]
            window[0, -1 - offset] = (col_data.speed_mph, col_data.gfV, col_data.gfL)
    return window

def coords_to_centered_32(coords, dtype=np.uint8, fill_value=1):
    """
    coords: iterable of (y, x, z) integer tuples
    Returns: GRID_SHAPE grid with the coords' bounding-box centered.
             Any points that land outside after centering are ignored.
    """
    coords = np.asarray(coords, dtype=np.int64)
    if coords.ndim != 2 or coords.shape[1] != 3 or coords.size == 0:
        return np.zeros(GRID_SHAPE[:3], dtype=dtype)

    mn = coords.min(axis=0)
    mx = coords.max(axis=0)
    bbox_size = (mx - mn) + 1  # (Y, X, Z)

    out_shape = np.array(GRID_SHAPE[:3], dtype=np.int64)
    offset = (out_shape - bbox_size) // 2  # can be negative if bbox bigger than 32

    shifted = coords - mn + offset  # (y,x,z) into 32-cube coords (maybe out of bounds)

    # Keep only in-bounds points
    mask = np.all((shifted >= 0) & (shifted < out_shape), axis=1)
    shifted = shifted[mask]

    grid = np.zeros(GRID_SHAPE[:3], dtype=dtype)
    if shifted.size:
        grid[shifted[:, 0], shifted[:, 1], shifted[:, 2]] = fill_value
    return grid

def coords_to_centered_crop(coords: list[tuple[int, int, int]], CROP_SIZE: tuple[int, int, int], dtype=np.uint8) -> np.ndarray:
    """
    Build a 3D crop (Y, X, Z) of shape CROP_SIZE filled with 0s and 1s.

    - coords: list of (y, x, z) integer tuples.
    - Crop is centered around the *final* tuple in coords.
    - Any points that land outside the crop are ignored.

    Returns: np.ndarray with shape (CROP_SIZE[0], CROP_SIZE[1], CROP_SIZE[2]).
    """
    crop = np.zeros(CROP_SIZE, dtype=dtype)
    if not coords:
        return crop

    cy, cx, cz = coords[-1]  # center around final point
    sy, sx, sz = CROP_SIZE

    # The center index in the crop. For even sizes, this biases "center" to the lower index.
    oy, ox, oz = sy // 2, sx // 2, sz // 2

    for y, x, z in coords:
        yy = (y - cy) + oy
        xx = (x - cx) + ox
        zz = (z - cz) + oz

        if 0 <= yy < sy and 0 <= xx < sx and 0 <= zz < sz:
            crop[yy, xx, zz] = 1

    return crop

def coords_to_centered_crop_coords(coords: list[tuple[int, int, int]], CROP_SIZE: tuple[int, int, int], dtype=np.int32,) -> np.ndarray:
    """
    Return in-crop coordinates using the same centering convention as coords_to_centered_crop.
    """
    if not coords:
        return np.zeros((0, 3), dtype=dtype)

    cy, cx, cz = coords[-1]
    sy, sx, sz = CROP_SIZE
    oy, ox, oz = sy // 2, sx // 2, sz // 2

    out = []
    for y, x, z in coords:
        yy = (y - cy) + oy
        xx = (x - cx) + ox
        zz = (z - cz) + oz
        if 0 <= yy < sy and 0 <= xx < sx and 0 <= zz < sz:
            out.append((yy, xx, zz))
    return np.asarray(out, dtype=dtype).reshape((-1, 3))

def _pad_or_truncate(seq: list[int], max_seq_len = MAX_SEQ_LEN) -> np.ndarray:
    arr = np.asarray(seq, dtype=np.int32)
    if arr.shape[0] >= max_seq_len:
        return arr[:max_seq_len]
    out = np.zeros((max_seq_len,), dtype=np.int32)
    out[: arr.shape[0]] = arr
    return out

def verify_block_piece_collision(track_file):
    from track.track_io import load_track
    from gen_envs.target_rl import TargetGridCoasterEnv
    env = TargetGridCoasterEnv(config={"size": None, "render": False, "dataset_test": True, "verbose": True})
    track = load_track(track_file)
    #for track in tracks:
    print(track.name)
    _, _ = env.reset()
    
    try:
        for seg_num, seg_flags in track.elements:
            seg_name = SEGMENTS[seg_num]
            for piece in TRACK_BLOCK_TO_BLOCK_PIECES[seg_num]:
                action = BLOCK_PIECE_TO_INDEX[piece.to_tuple()]
                seg_num_ = None
                if "STATION" in seg_name:
                    seg_num_ = seg_num
                obs, reward, done, info = env.step(action, seg_num=seg_num_, seg_flags=seg_flags)
                #assert not done
            last_seg_num, last_seg_name, last_seg_flags = env.track_elements_inv[-1]
            assert seg_num == last_seg_num, f"expected {seg_name} but predicted {last_seg_name}"
            if env.col_datas[-1].s == 16:
                input()
    except:
        print(traceback.format_exc())
        pass
    input("Done " + track.name)
