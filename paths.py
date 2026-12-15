# trackrl

import os
import json
import platform
from pathlib import Path

PARK_DIR = "/Users/jcampbell/Projects/Research/park_gen/pathrl/small_parks"
DEFAULT_PARK = "/Users/jcampbell/Desktop/20x20-path5.park"
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
STARTING_SCENARIO_PATH = os.path.join(PROJECT_DIR, "scenarios", "My new scenario.park")
RCT2_TRACKS_DIR = os.path.abspath(os.path.expanduser(
    os.environ.get("TRACKRL_RCT2_TRACKS_DIR") or os.path.join(PROJECT_DIR, "tracks_export")
))
DEFAULT_PARK_PATH = os.path.join(PROJECT_DIR, "scenarios", "My new scenario-money.park")
TRACKS_TRAINING_DIR = "tracks_training"
PREDICTION_DUMP_DIR = "/private/tmp"
DEFAULT_LOG_DIR = os.curdir

THESIS_TRACK_DIR = os.path.join(PROJECT_DIR, "thesis_wooden_rc_td9_filtered1")
DEFAULT_TRACK_DIR = os.environ.get("TRACKRL_DEFAULT_TRACK_DIR", THESIS_TRACK_DIR)

if 'macOS' in platform.platform():
    default_rct_executable = "/Users/jcampbell/Projects/Apps/openrct2-pathrl/build/OpenRCT2.app/Contents/MacOS/OpenRCT2"
    RCT_WORKING_DIR = "/Users/jcampbell/Projects/Apps/openrct2-pathrl/build/"
    PARK_PATH = "/Users/jcampbell/Projects/Research/park_gen/pathrl/"
    BASE_DIR = "/Users/jcampbell/Projects/Research/park_gen/pathrl/"
elif 'cloud' in platform.platform():
    default_rct_executable = "/home/jcampbell/OpenRCT2/build/openrct2"
    RCT_WORKING_DIR = "/home/jcampbell/OpenRCT2/build/"
    PARK_PATH = "/home/jcampbell/pathrl/"
    BASE_DIR = "/home/jcampbell/pathrl/"
else:
    default_rct_executable = "/home/jcampbell/openrct2/build/openrct2"
    RCT_WORKING_DIR = "/home/jcampbell/openrct2/build/"
    PARK_PATH = "/home/jcampbell/pathrl/"
    BASE_DIR = "/home/jcampbell/pathrl/"

RCT_EXECUTABLE = os.path.expanduser(
    os.environ.get("TRACKRL_RCT_EXECUTABLE")
    or os.environ.get("PATHRL_RCT_EXECUTABLE")
    or default_rct_executable
)


def shared_ml_grid_candidate(local_grid_dir, shared_dir, track_dir):
    """Find the same grid layout in the shared store for this TD9 source."""
    if shared_dir is None:
        return None
    candidate = Path(shared_dir) / Path(local_grid_dir).name
    if not candidate.is_dir():
        return None

    # A custom --cache-dir publishes individual links in tracks_training.
    # Its source manifest lives alongside the actual grid directory.
    manifest_path = candidate.resolve().parent / "rebuild_manifest.json"
    default_source = Path(THESIS_TRACK_DIR)
    source = Path(track_dir).resolve()
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text())
            published_source = Path(manifest["track_dir"]).resolve()
            if candidate.name not in manifest["cache_names"].values():
                return None
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            print(f"Skipping shared grid cache {candidate}: invalid manifest {manifest_path} ({exc})")
            return None
        if published_source != source:
            print(f"Skipping shared grid cache {candidate}: built from {published_source}, requested {source}")
            return None
    elif source != default_source.resolve():
        # Older repository caches have no record of a custom dataset.
        return None
    return candidate


def training_tracks_cache_paths(tracks_fname, cache_dir):
    cache_root, cache_extension = os.path.splitext(tracks_fname)
    # v4 training features use the OpenRCT2 wooden coaster penalty filters.
    cache_name = f"{cache_root}_features_v4{cache_extension}"
    return os.path.join(cache_dir, cache_name), cache_name


def grid_tracks_cache_dir(
    cache_path,
    grid_window_size=None,
    sparse_occupancy=False,
    exclude_deterministic_training_examples=False,
    piece_based=True,
):
    cache_root, _ = os.path.splitext(cache_path)
    if grid_window_size is not None:
        if isinstance(grid_window_size, (list, tuple)):
            grid_label = "x".join(str(int(v)) for v in grid_window_size)
        else:
            grid_label = str(grid_window_size)
        cache_root += f"_cw={grid_label}"
    if sparse_occupancy:
        cache_root += "_sparseocc"
    if not piece_based:
        cache_root += "_segments"
    if exclude_deterministic_training_examples:
        cache_root += "_decisionexamples"
    return cache_root + "_npycache"


def ml_grid_cache_name(
    grid_window_size=(30, 30, 30),
    sparse_occupancy=False,
    piece_based=True,
    exclude_deterministic_training_examples=True,
):
    cache_path, _ = training_tracks_cache_paths("tracks_MLTrackGen.dl", "")
    return grid_tracks_cache_dir(
        cache_path,
        grid_window_size=grid_window_size,
        sparse_occupancy=sparse_occupancy,
        exclude_deterministic_training_examples=(
            exclude_deterministic_training_examples
        ),
        piece_based=piece_based,
    )
