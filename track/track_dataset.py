# trackrl

"""Select track designs and prepare their training features."""

import os
import math
import hashlib
from glob import glob
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

import dill
from tqdm import tqdm

from openrct2 import *
from track.track_io import *
from paths import DEFAULT_TRACK_DIR, PROJECT_DIR, THESIS_TRACK_DIR, TRACKS_TRAINING_DIR
from track.track_encoding import get_elmt_mapping, split_tracks_for_fit
from track.wooden_coaster_ratings import wooden_coaster_penalty

def _resolve_track_dir(track_dir=None):
    return DEFAULT_TRACK_DIR if track_dir is None else track_dir

def _iter_track_files(track_dir=None):
    track_dir = _resolve_track_dir(track_dir)
    files = sorted(glob(f"{track_dir}/*.td9"))
    print("Total TD9s in directory:", len(files))
    assert len(files) > 0, f"No track files found in {track_dir}. Please double-check your path."
    return track_dir, files

def _track_has_intermediate_stations(track):
    if track is None or not track.elements:
        return False
    stations = ['STATION' in SEGMENTS[segment] for segment, _ in track.elements]

    # Count station groups around the circuit, including a station split
    # between the beginning and end of the file as a single group.
    return sum(
        station and not stations[index - 1]
        for index, station in enumerate(stations)
    ) > 1

def _normalize_track_station_start(track):
    if track is None or not track.elements:
        return False
    if 'STATION' not in SEGMENTS[track.elements[0][0]] and 'STATION' not in SEGMENTS[track.elements[-1][0]]:
        return False
    for trailing_stations, (segment, _) in enumerate(reversed(track.elements)):
        if 'STATION' not in SEGMENTS[segment]:
            if trailing_stations:
                track.elements = track.elements[-trailing_stations:] + track.elements[:-trailing_stations]
                rebuild_track_block_pieces(track)
            break
    return True

def _constraint_dict_cache_path(track_dir=None):
    resolved_track_dir = os.path.abspath(_resolve_track_dir(track_dir))
    cache_dir = os.path.join(PROJECT_DIR, TRACKS_TRAINING_DIR)
    # Only the bundled thesis constraints are independent of the checkout path.
    if resolved_track_dir == THESIS_TRACK_DIR:
        return os.path.join(cache_dir, "constraint_dict_default.dill")
    cache_key = hashlib.sha1(resolved_track_dir.encode("utf-8")).hexdigest()[:12]
    return os.path.join(cache_dir, f"constraint_dict_{cache_key}.dill")

def _load_constraint_dict_cache(cache_path):
    with open(cache_path, 'rb') as cache_file:
        payload = dill.load(cache_file)
    if not isinstance(payload, dict) or "constraint_dict" not in payload:
        return None, None
    constraint_dict = payload["constraint_dict"]
    if len(constraint_dict) == 0:
        return None, None
    return constraint_dict, payload.get("track_dir")

def training_only_constraint_dict_placeholder(elmt_mapping, piece_based):
    constraint_dict = defaultdict(set)
    if piece_based:
        first_piece = next(iter(BLOCK_PIECES))
    else:
        first_piece = next(iter(elmt_mapping))
    constraint_dict[first_piece].add(first_piece)
    print("Using training-only placeholder constraint dict because cached grid training does not need source tracks")
    return constraint_dict

def build_constraint_dict(track_dir=None, *, disable_progress=None):
    track_dir, files = _iter_track_files(track_dir)
    constraint_dict = defaultdict(set)
    for path in tqdm(files, desc="Building constraint cache", dynamic_ncols=True, disable=disable_progress):
        if 'untested' in path:
            continue
        track = load_track(path)
        if _track_has_intermediate_stations(track):
            continue
        if not _normalize_track_station_start(track):
            continue
        for i in range(len(track.elements) - 1):
            constraint_dict[track.elements[i]].add(track.elements[i + 1])
    print("Num constraint states:", len(constraint_dict))
    return constraint_dict

def load_or_build_constraint_dict(track_dir=None):
    cache_path = _constraint_dict_cache_path(track_dir)
    if os.path.exists(cache_path):
        constraint_dict, _ = _load_constraint_dict_cache(cache_path)
        if constraint_dict is not None:
            print(f"Loaded constraint cache from {cache_path}")
            return constraint_dict
        print(f"Constraint cache at {cache_path} is stale; rebuilding")

    constraint_dict = build_constraint_dict(track_dir=track_dir)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, 'wb') as f:
        dill.dump({"track_dir": os.path.abspath(_resolve_track_dir(track_dir)),
                   "constraint_dict": constraint_dict}, f)
    print(f"Saved constraint cache to {cache_path}")
    return constraint_dict

def load_generated_track_template(track_dir=None):
    """Create a fresh built-in template. track_dir is accepted for compatibility."""
    track = Track()
    defaults = {
        "type": str(TYPE_WOODEN_RC),
        "vehicle_type": "0",
        "cost": "0",
        "flags": "0",
        "ride_mode": "0",
        "track_flags": "0",
        "colour_scheme": "0",
        "entrance_style": "0",
        "total_air_time": "0",
        "depart_flags": "0",
        "number_of_trains": "1",
        "number_of_cars_per_train": "6",
        "min_waiting_time": "0",
        "max_waiting_time": "0",
        "operation_setting": "0",
        "max_speed": "0",
        "average_speed": "0",
        "ride_length": "0",
        "max_positive_vertical_g": "0",
        "max_negative_vertical_g": "0",
        "max_lateral_g": "0",
        "inversions": "0",
        "drops": "0",
        "highest_drop_height": "0",
        "excitement": "0",
        "intensity": "0",
        "nausea": "0",
        "upkeep_cost": "0",
        "flags2": "0",
        "vehicle_object_flags": "0",
        "space_required_x": "0",
        "space_required_y": "0",
        "lift_hill_speed": "0",
        "num_circuits": "1",
        "num_track_elements": "0",
    }
    vars(track).update({field: defaults[field] for field in FIELDS.values()})
    track.name = "generated_template"
    track.elements = []
    track.entrances = []
    track.scenery = []
    track.block_pieces = []
    track.num_coords = 0
    return track

def incomplete_block_piece_mappings(elements):
    incomplete = []
    seen_segment_numbers = set()
    for seg_num, _ in elements:
        if seg_num in seen_segment_numbers:
            continue
        seen_segment_numbers.add(seg_num)
        block_piece_count = len(TRACK_BLOCK_TO_BLOCK_PIECES[seg_num])
        track_block_count = len(TRACK_BLOCKS[seg_num])
        if block_piece_count != track_block_count:
            incomplete.append((SEGMENTS[seg_num], block_piece_count, track_block_count))
    return incomplete

def populate_track_training_features(track, check_collisions, grid_model, grid_bound, piece_based, predict_targets,
                                     target_size, target_max_track_coords, target_feature_ranges, grid_transform, extra_grid_channel):
    track.speeds = []
    if not (check_collisions or grid_model):
        return track

    from collisions import get_collisions

    speeds = []
    gfv = []
    gfl = []
    grids = []
    last_piece_features = [] if grid_model else None
    target_values = [] if predict_targets else None
    _, col_data, _ = get_collisions(
        track.elements,
        coords=[],
        speeds=speeds,
        gfv=gfv,
        gfl=gfl,
        grids=grids,
        verbose=False,
        stop_early=False,
        make_grids=grid_model,
        grid_bound=grid_bound,
        skip_flat=True,
        piece_based=piece_based,
        target_values=target_values,
        target_size=target_size,
        target_max_track_coords=target_max_track_coords,
        target_feature_ranges=target_feature_ranges,
        last_piece_features=last_piece_features,
        grid_transform=grid_transform,
        extra_grid_channel=extra_grid_channel,
        use_openrct_vehicle_physics=True,
    )
    track.speeds = speeds
    track.gfv = gfv
    track.gfl = gfl
    track.grids = grids
    if last_piece_features is not None:
        track.last_piece_features = last_piece_features
    track.final_col_data = col_data
    if target_values is not None:
        track.target_values = target_values
    return track

def load_tracks(min_track_pieces=0, max_track_pieces=math.inf, check_collisions=False, track_dir=None, grid_model=False, grid_bound=None,
                load_all=False, piece_based=False, save_filtered=False, elmt_mapping=None, predict_targets=False, target_size=None,
                target_max_track_coords=None, target_feature_ranges=None, verbose=False, grid_transform=None, accepted_track_callback=None,
                retain_tracks=True, num_threads=1, extra_grid_channel=None, require_complete_block_piece_mappings=False, submit_track_features=None,
                *, disable_progress=None):
    tracks = []
    constraint_dict = defaultdict(set)
    sizes = defaultdict(int)

    track_dir, files = _iter_track_files(track_dir)
    files = tqdm(files, desc="Loading tracks", dynamic_ncols=True, disable=disable_progress)
    blacklisted = {x: 0 for x in BLACKLIST}

    filtered_dirname = track_dir.rstrip('/') + "_filtered"
    if check_collisions:
        filtered_dirname += '_col'
    if save_filtered and not os.path.exists(filtered_dirname):
        os.makedirs(filtered_dirname)

    rejection_counts = defaultdict(int)
    seen_track_segments = set()
    num_threads = int(num_threads)
    assert num_threads >= 1, num_threads
    feature_executor = (
        ThreadPoolExecutor(max_workers=num_threads, thread_name_prefix="track-features")
        if submit_track_features is None and num_threads > 1 and (check_collisions or grid_model)
        else None
    )
    pending_feature_tracks = deque()
    max_pending_feature_tracks = max(1, num_threads * 2)

    def accept_populated_track(track):
        if elmt_mapping is not None:
            bad_track = False
            for element_index in range(len(track.elements)):
                elmt = track.elements[element_index]
                if elmt not in elmt_mapping:
                    if (elmt[0], 0) in elmt_mapping:
                        track.elements[element_index] = (elmt[0], 0)
                    else:
                        bad_track = True
                        break
            if not load_all and bad_track:
                rejection_counts["track segment not in elmt_mapping"] += 1
                return

        if accepted_track_callback is not None:
            accepted_track_callback(track)
        if retain_tracks:
            tracks.append(track)
        sizes[len(track.elements)] += 1
        if save_filtered:
            save_track(track, track_dir=filtered_dirname)

    def finish_oldest_feature_track():
        future = pending_feature_tracks.popleft()
        accept_populated_track(future.result())

    for path in files:
        if 'untested' in path:
            continue
        track = load_track(path)
        if _track_has_intermediate_stations(track):
            rejection_counts["intermediate stations"] += 1
            continue
        if not _normalize_track_station_start(track) and not load_all:
            rejection_counts["no_station_start"] += 1
            continue
        #if 'STATION' in SEGMENTS[track.elements[-2][0]]:
        #    track.elements = track.elements[-2:] + track.elements[:-2]

        for x in track.elements:
            if SEGMENTS[x[0]] in blacklisted:
                blacklisted[SEGMENTS[x[0]]] += 1

        for i in range(len(track.elements)-1):
            constraint_dict[track.elements[i]].add(track.elements[i+1])

        elmts = tuple(track.elements)
        if elmts in seen_track_segments:
            rejection_counts["duplicate"] += 1
            continue
        seen_track_segments.add(elmts)

        track.excitement, track.intensity, track.nausea = track.excitement / 10, track.intensity / 10, track.nausea / 10

        if not load_all:
            penalty = wooden_coaster_penalty(track, round(track.intensity * 100))
            if penalty is not None:
                rejection_counts[penalty] += 1
                continue

        if not load_all and track.num_coords < min_track_pieces:
            rejection_counts[f"track length < {min_track_pieces}"] += 1
            continue

        if not load_all and track.num_coords > max_track_pieces:
            rejection_counts[f"track length > {max_track_pieces}"] += 1
            continue

        bad_elmt = False
        for seg_num, seg_flags in track.elements:
            #print(seg_num, SEGMENTS[seg_num])
            defn = TRACK_DEFINITIONS[seg_num]
            if SEGMENTS[seg_num] in ["ELEM_60_DEG_DOWN_TO_90_DEG_DOWN"] or defn.vangle_start in [TRACK_SLOPE_UP_90, TRACK_SLOPE_DOWN_90] or defn.vangle_end in [TRACK_SLOPE_UP_90, TRACK_SLOPE_DOWN_90]:
                bad_elmt = True
                break
        if not load_all and bad_elmt:
            rejection_counts["track contains 90 degree element (loop)"] += 1
            continue

        if (grid_model or require_complete_block_piece_mappings) and piece_based:
            incomplete_mappings = incomplete_block_piece_mappings(track.elements)
            if incomplete_mappings:
                rejection_counts["incomplete block-piece mapping"] += 1
                continue

        feature_args = (
            track,
            check_collisions,
            grid_model,
            grid_bound,
            piece_based,
            predict_targets,
            target_size,
            target_max_track_coords,
            target_feature_ranges,
            grid_transform,
            extra_grid_channel,
        )
        if submit_track_features is not None:
            future = submit_track_features(path, *feature_args)
        elif feature_executor is not None:
            future = feature_executor.submit(populate_track_training_features, *feature_args)
        else:
            accept_populated_track(populate_track_training_features(*feature_args))
            continue

        pending_feature_tracks.append(future)
        if len(pending_feature_tracks) >= max_pending_feature_tracks:
            finish_oldest_feature_track()
        #'''

    while pending_feature_tracks:
        finish_oldest_feature_track()
    if feature_executor is not None:
        feature_executor.shutdown(wait=True)

    if verbose:
        print("Bad tracks:")
        for reason, count in rejection_counts.items():
            print(reason, count)

    '''
    for x, y in dict(blacklisted).items():
        if y == 0:
            del blacklisted[x]
    bl = list(blacklisted.items())
    bl.sort(key=lambda tup: tup[1])
    pprint(bl)
    '''

    # Streaming callers accept tracks without retaining them in this list.
    print("Num good tracks:", sum(sizes.values()))
    #input("")

    #input("Done loading tracks.")

    # Graph track lengths.
    #pprint(sizes)
    #sorted_sizes = list(sizes.items())
    #sorted_sizes.sort()
    #plt.plot([s[0] for s in sorted_sizes], [s[1] for s in sorted_sizes])
    #plt.show()
    #print(constraint_dict)
    #input()

    assert all(track for track in tracks)
    return tracks, constraint_dict

def load_plagiarism_training_tracks(track_dir=None):
    # Physics and grid features are unnecessary for selecting the fit corpus.
    tracks, _ = load_tracks(
        min_track_pieces=50, max_track_pieces=500, track_dir=track_dir,
        piece_based=True, elmt_mapping=get_elmt_mapping(),
        require_complete_block_piece_mappings=True,
    )
    train, _, _ = split_tracks_for_fit(tracks)
    return train
