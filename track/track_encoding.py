# trackrl

"""Encode track designs and assemble supervised training splits."""

import math
import random
from collections import defaultdict

import numpy as np
from tqdm import tqdm

from openrct2 import *
from target_features import TARGET_FEATURE_DIM
from track.track_io import ensure_track_block_pieces

TRAIN_VAL_TEST_SPLIT_SEED = 1337

class SparseGridList:
    def __init__(self, values, width=None):
        self.values = list(values)
        if width is None:
            width = np.asarray(self.values[0]).shape[-1] if self.values else 0
        self.shape = (len(self.values), None, width)

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return SparseGridList(self.values[index], width=self.shape[-1])
        if isinstance(index, (list, tuple, np.ndarray)):
            return SparseGridList((self.values[int(item)] for item in index), width=self.shape[-1])
        return self.values[int(index)]

    def __setstate__(self, state):
        # Older pickles stored the list under its grid input name.
        if "coords" in state:
            self.values = state["coords"]
        elif "features" in state:
            self.values = state["features"]
        else:
            self.values = state["values"]
        self.shape = state["shape"]

# Older caches recorded these class names before both lists used SparseGridList.
SparseCoordList = SparseGridList
SparseFeatureList = SparseGridList

class EncodedGridTrack:
    __slots__ = (
        "encoded_elements",
        "encoded_grids",
        "encoded_speeds",
        "encoded_target_values",
        "training_example_mask",
        "continuation_weights",
    )

    def __init__(self, encoded_elements, encoded_grids, encoded_speeds, encoded_target_values=None, training_example_mask=None, continuation_weights=None):
        self.encoded_elements = encoded_elements
        self.encoded_grids = encoded_grids
        self.encoded_speeds = encoded_speeds
        self.encoded_target_values = encoded_target_values
        if training_example_mask is None:
            training_example_mask = np.ones(len(encoded_elements), dtype=np.bool_)
            if len(training_example_mask) > 0:
                training_example_mask[0] = False
        self.training_example_mask = np.asarray(
            training_example_mask,
            dtype=np.bool_,
        )
        assert self.training_example_mask.shape == (len(encoded_elements),), (self.training_example_mask.shape, len(encoded_elements))
        if continuation_weights is None:
            continuation_weights = np.ones(len(encoded_elements), dtype=np.float32)
            if len(continuation_weights) > 0:
                continuation_weights[0] = 0.0
        self.continuation_weights = np.asarray(continuation_weights, dtype=np.float32)
        assert self.continuation_weights.shape == (len(encoded_elements),), (self.continuation_weights.shape, len(encoded_elements))

def _build_grid_training_example_metadata(encoded_elements, grid_steps, piece_based, exclude_deterministic_training_examples, segment_continuations=None):
    encoded_elements = np.asarray(encoded_elements, dtype=np.int32)
    mask = np.zeros(len(encoded_elements), dtype=np.bool_)
    continuation_weights = np.zeros(len(encoded_elements), dtype=np.float32)
    max_target_index = min(len(encoded_elements) - 1, int(grid_steps))
    if max_target_index < 1:
        return mask, continuation_weights
    mask[1:max_target_index + 1] = True
    continuation_weights[1:max_target_index + 1] = 1.0
    if not piece_based:
        if segment_continuations is None:
            if exclude_deterministic_training_examples:
                raise ValueError("Deterministic full-segment filtering requires segment compatibility data")
            return mask, continuation_weights
        for target_index in range(1, max_target_index + 1):
            previous_segment_index = int(encoded_elements[target_index - 1])
            target_segment_index = int(encoded_elements[target_index])
            candidate_segments = segment_continuations.get(previous_segment_index, ())
            num_valid_continuations = max(1, len(candidate_segments))
            continuation_weights[target_index] = float(1.0 + math.log2(num_valid_continuations))
            if (
                exclude_deterministic_training_examples
                and len(candidate_segments) == 1
                and target_segment_index in candidate_segments
            ):
                mask[target_index] = False
        return mask, continuation_weights

    partial_block_piece_sequence = []
    for target_index in range(1, max_target_index + 1):
        previous_piece_index = int(encoded_elements[target_index - 1])
        target_piece_index = int(encoded_elements[target_index])
        if previous_piece_index not in INDEX_TO_BLOCK_PIECE:
            continue

        previous_piece_tuple = INDEX_TO_BLOCK_PIECE[previous_piece_index]
        previous_piece = BLOCK_PIECES[previous_piece_tuple]
        if previous_piece.ending_piece:
            partial_block_piece_sequence = []
        elif previous_piece.starting_piece:
            partial_block_piece_sequence = [previous_piece_tuple]
        else:
            partial_block_piece_sequence.append(previous_piece_tuple)

        if partial_block_piece_sequence:
            partial_tuple = tuple(partial_block_piece_sequence)
            candidate_pieces = NEXT_PIECES_FOR_SEQUENCE[partial_tuple]
            candidate_units = set(SEGMENTS_BY_STARTING_PIECES.get(partial_tuple, ()))  
        else:
            candidate_pieces = BLOCK_PIECE_CONSTRAINTS[previous_piece_tuple]
            candidate_units = {
                int(segment_number)
                for candidate_piece in candidate_pieces
                for segment_number, _segment_name in candidate_piece.associated_segments
            }

        candidate_piece_tuples = {candidate_piece.to_tuple() for candidate_piece in candidate_pieces}
        num_valid_continuations = max(1, len(candidate_piece_tuples))
        continuation_weights[target_index] = float(1.0 + math.log2(num_valid_continuations))
        if target_piece_index not in INDEX_TO_BLOCK_PIECE:
            continue
        target_piece_tuple = INDEX_TO_BLOCK_PIECE[target_piece_index]
        if target_piece_tuple not in candidate_piece_tuples:
            continue
        next_piece_is_unique = len(candidate_piece_tuples) == 1
        next_unit_is_unique = len(candidate_units) == 1
        if exclude_deterministic_training_examples and (next_piece_is_unique or next_unit_is_unique):
            mask[target_index] = False
    return mask, continuation_weights

def _build_segment_compatibility_indices(elmt_mapping):
    segment_sequences = {}
    for (segment_number, _segment_flags), encoded_index in elmt_mapping.items():
        sequence = SEGMENT_TO_BLOCK_PIECE_SEQUENCE.get(int(segment_number), ())
        if sequence:
            segment_sequences[int(encoded_index)] = tuple(sequence)

    continuations = {}
    for previous_index, previous_sequence in segment_sequences.items():
        previous_piece = BLOCK_PIECES[previous_sequence[-1]]
        candidates = []
        for next_index, next_sequence in segment_sequences.items():
            next_piece = BLOCK_PIECES[next_sequence[0]]
            if previous_piece.compatible_with_next_piece(next_piece):
                candidates.append(int(next_index))
        continuations[int(previous_index)] = tuple(sorted(set(candidates)))
    return continuations

# http://freerct.github.io/RCTTechDepot-Archive/trackQualifier.html
def get_elmt_mapping():
    # determine range of elements.

    vangle_starts = set()
    vangle_ends = set()
    bank_starts = set()
    bank_ends = set()
    types = set()

    lengths = set()
    xs, ys, zs = set(), set(), set()

    elmts = {}
    cur_num = 1
    for seg_num, seg_name in enumerate(SEGMENTS):
        if seg_name in BLACKLIST:
            continue
        if "COVERED" in seg_name:
            continue

        track_def = TRACK_DEFINITIONS[seg_num]
        if track_def.type not in WOODEN_ROLLER_COASTER_RTD["EnabledTrackPieces"]:
            continue

        types.add(track_def.type)
        bank_ends.add(track_def.bank_end)
        bank_starts.add(track_def.bank_start)
        vangle_ends.add(track_def.vangle_end)
        vangle_starts.add(track_def.vangle_start)

        blocks = TRACK_BLOCKS[seg_num]
        lengths.add(len(blocks)-1)
        for block in blocks:
            if block == TRACK_BLOCK_END:
                continue
            #if abs(block.x//32) >= 5 or abs(block.y//32) >= 5 or block.z//8 >= 7:
            #    #print(seg_name)
            #    continue
            xs.add(block.x//32)
            ys.add(block.y//32)
            zs.add(block.z//8)

        if seg_name == "ELEM_BRAKES":
            for brake_speed in range(2, 31, 2):
                if (seg_num, brake_speed) not in elmts:
                    elmts[(seg_num, brake_speed)] = cur_num
                    cur_num += 1
            continue

        seg_flag = 0
        if seg_name == "ELEM_END_STATION":
            seg_flag = 1<<3

        if (seg_num, seg_flag) not in elmts:
            elmts[(seg_num, seg_flag)] = cur_num
            cur_num += 1
        #elmts.add((seg_num, seg_flag))

        track_flags = TRACK_FLAGS[seg_num]
        if (track_flags & TRACK_ELEM_FLAG_ALLOW_LIFT_HILL) and not (track_flags & TRACK_ELEM_FLAG_CURVE_ALLOWS_LIFT) and not (track_flags & TRACK_ELEM_FLAG_DOWN) and not (track_flags & TRACK_ELEM_FLAG_IS_STEEP_UP):
            if (seg_num, CHAIN_LIFT_FLAGS) not in elmts:
                elmts[(seg_num, CHAIN_LIFT_FLAGS)] = cur_num
                cur_num += 1
            #elmts.add((seg_num, CHAIN_LIFT_FLAGS))

    '''
    elmts = set()
    for track in tracks:
        for seg_num, seg_flags in track.elements:
            if "BRAKES" in SEGMENTS[seg_num]:
                elmts.add((seg_num, seg_flags))
            elif TRACK_FLAGS[seg_num] & TRACK_ELEM_FLAG_ALLOW_LIFT_HILL:
                elmts.add((seg_num, CHAIN_LIFT_FLAGS))
                elmts.add((seg_num, 0))
            else:
                elmts.add((seg_num, 0))
        #elmts.update([el for el in track.elements])
    '''

    print("Alphabet length:", len(elmts))

    #for (seg_num, seg_flags), i in elmts.items():
    #    print(i, SEGMENTS[seg_num], seg_flags)
    #print("bank", len(bank_ends))
    #print(len(bank_starts))
    #print("vangle", len(vangle_ends))
    #print(len(vangle_starts))
    #print("types", len(types), types)
    #print("lengths", len(lengths), lengths)
    #print("xs", len(xs), xs)
    #print("ys", len(ys), ys)
    #print("zs", len(zs), zs)
    #elmt_mapping = dict(enumerate(list(elmts)))
    #elmt_mapping = {v: k+1 for k, v in elmt_mapping.items()} # k=0 -> k=1
    #return elmt_mapping
    return elmts

def split_tracks_for_fit(tracks):
    """Use the fitted models' seeded 70/15/15 partition in input file order."""
    shuffled = list(tracks)
    random.Random(TRAIN_VAL_TEST_SPLIT_SEED).shuffle(shuffled)
    count = len(shuffled)
    train_end = math.ceil(count * 0.7)
    validation_end = math.ceil(count * 0.7 + count * 0.15)
    if 3 <= count < 7:
        train_end = min(train_end, count - 2)
        validation_end = min(validation_end, count - 1)
    return shuffled[:train_end], shuffled[train_end:validation_end], shuffled[validation_end:]

def encode_tracks(tracks, window_size, elmt_mapping, grid_model=False, piece_based=False, learned_end=False, stop_token=None, predict_targets=False):
    from sklearn.utils.class_weight import compute_class_weight

    # determine max length
    max_len = 0
    for track in tracks:
        if piece_based:
            ensure_track_block_pieces(track)
        seq_len = len(track.block_pieces) if piece_based else len(track.elements)
        if learned_end:
            assert stop_token is not None
            seq_len += 1
        max_len = max(max_len, seq_len)

    all_elements = []
    for track in tqdm(tracks, desc="Encoding tracks", dynamic_ncols=True, disable=None):
        if grid_model:
            track.encoded_grids = defaultdict(list)

            for data in track.grids: # a list, one per track segment.
                for name, arr in data.items(): # a dictionary, one per data type.
                    track.encoded_grids[name].append(arr)
            assert hasattr(track, "last_piece_features"), "track.last_piece_features missing for grid model"
            for arr in track.last_piece_features:
                track.encoded_grids["last_piece_inputs"].append(
                    np.asarray(arr, dtype=np.float32)
                )

        track.encoded_elements = []
        track.encoded_speeds = []
        track.encoded_target_values = [] if predict_targets else None

        if not grid_model:
            # padding for before window size
            for i in range(window_size):
                track.encoded_elements.append(0)
                track.encoded_speeds.append([0, 0, 0])
                if predict_targets:
                    track.encoded_target_values.append(np.zeros((TARGET_FEATURE_DIM,), dtype=np.float32))

        # track elements: (seg_num, seg_flat) -> int
        if piece_based:
            for i, elem in enumerate(track.block_pieces):
                track.encoded_elements.append(elem)
                if len(track.speeds) > 0:
                    track.encoded_speeds.append([track.speeds[i], track.gfv[i], track.gfl[i]])
                if predict_targets:
                    assert hasattr(track, "target_values"), "track.target_values missing for predict_targets"
                    track.encoded_target_values.append(np.asarray(track.target_values[i], dtype=np.float32))

        else:
            for i, elem in enumerate(track.elements):
                assert elem in elmt_mapping, f"Piece {elem} {SEGMENTS[elem[0]]} is not in the mapping!"
                track.encoded_elements.append(elmt_mapping[elem])
                if len(track.speeds) > 0:
                    track.encoded_speeds.append([track.speeds[i], track.gfv[i], track.gfl[i]])
                if predict_targets:
                    assert hasattr(track, "target_values"), "track.target_values missing for predict_targets"
                    track.encoded_target_values.append(np.asarray(track.target_values[i], dtype=np.float32))

        if learned_end:
            track.encoded_elements.append(stop_token)
            track.encoded_speeds.append([0, 0, 0])
            if predict_targets:
                if track.encoded_target_values:
                    track.encoded_target_values.append(track.encoded_target_values[-1].copy())
                else:
                    track.encoded_target_values.append(np.zeros((TARGET_FEATURE_DIM,), dtype=np.float32))

        if grid_model:
            grid_steps = len(next(iter(track.encoded_grids.values())))
            track.training_example_mask, track.continuation_weights = _build_grid_training_example_metadata(
                track.encoded_elements,
                grid_steps,
                piece_based,
                False,
            )

        if not grid_model:
            # padding for tracks shorter than < 500
            cur_len = len(track.block_pieces) if piece_based else len(track.elements)
            if learned_end:
                cur_len += 1
            num_missing = max_len - cur_len
            track.encoded_elements = [0] * (num_missing//2) + track.encoded_elements
            track.encoded_elements.extend([0] * (num_missing - num_missing//2))
            track.encoded_speeds = [[0, 0, 0]] * (num_missing//2) + track.encoded_speeds
            track.encoded_speeds.extend([[0, 0, 0]] * (num_missing - num_missing//2))
            if predict_targets:
                zero_targets = [np.zeros((TARGET_FEATURE_DIM,), dtype=np.float32) for _ in range(num_missing // 2)]
                trailing_zero_targets = [
                    np.zeros((TARGET_FEATURE_DIM,), dtype=np.float32)
                    for _ in range(num_missing - num_missing // 2)
                ]
                track.encoded_target_values = zero_targets + track.encoded_target_values
                track.encoded_target_values.extend(trailing_zero_targets)

            # padding for after window size
            for i in range(window_size):
                track.encoded_elements.append(0)
                track.encoded_speeds.append([0, 0, 0])
                if predict_targets:
                    track.encoded_target_values.append(np.zeros((TARGET_FEATURE_DIM,), dtype=np.float32))

        all_elements.extend(track.encoded_elements)

    element_labels = np.asarray(all_elements, dtype=np.int64)
    if element_labels.size == 0:
        raise ValueError(f"Cannot compute class weights; received {len(tracks)} tracks.")

    observed_classes = np.unique(element_labels)
    #print(list(observed_classes))
    #print(list(range(max(all_elements)+1)))

    observed_weights = compute_class_weight(class_weight='balanced', classes=observed_classes, y=element_labels)
    class_weights = np.zeros(int(element_labels.max()) + 1, dtype=np.float32)
    class_weights[observed_classes] = observed_weights.astype(np.float32)
    print(len(class_weights))
    return class_weights

def balanced_class_weights_from_training_labels(labels, num_classes):
    labels = np.asarray(labels, dtype=np.int64).reshape((-1,))
    num_classes = int(num_classes)
    assert num_classes > 0, num_classes
    if labels.size == 0:
        raise ValueError("Cannot compute class weights from an empty training split")
    assert np.all(labels >= 0), labels
    assert np.all(labels < num_classes), (labels, num_classes)
    class_counts = np.bincount(labels, minlength=num_classes)
    observed = class_counts > 0
    num_observed = int(observed.sum())
    class_weights = np.zeros((num_classes,), dtype=np.float32)
    class_weights[observed] = (labels.size / (num_observed * class_counts[observed].astype(np.float64))).astype(np.float32)
    return class_weights

def grid_test_unfiltered_metric_weight_totals(encoded_tracks, class_weights, shift_piece_targets, max_retained_examples=None, stop_token=None):
    encoded_tracks = list(encoded_tracks)
    random.Random(TRAIN_VAL_TEST_SPLIT_SEED).shuffle(encoded_tracks)
    class_weights = np.asarray(class_weights, dtype=np.float64).reshape((-1,))
    if max_retained_examples is not None:
        max_retained_examples = int(max_retained_examples)
        assert max_retained_examples >= 1, max_retained_examples

    train_end = len(encoded_tracks) * 0.7
    validation_end = train_end + len(encoded_tracks) * 0.15
    test_tracks = [
        track
        for track_index, track in enumerate(encoded_tracks)
        if track_index >= validation_end
    ]
    totals = {
        "class_weighted": {"retained": 0.0, "excluded": 0.0},
        "continuation_class_weighted": {"retained": 0.0, "excluded": 0.0},
    }
    retained_examples = 0
    stop = False
    for track in tqdm(test_tracks, desc="Computing unfiltered test metric weights", unit="track", disable=None):
        assert hasattr(track, "training_example_mask"), "training_example_mask missing for MLTrackGen test track"
        assert hasattr(track, "continuation_weights"), "continuation_weights missing for MLTrackGen test track"
        grid_steps = len(next(iter(track.encoded_grids.values())))
        max_target_index = min(len(track.encoded_elements) - 1, grid_steps)
        for target_index in range(1, max_target_index + 1):
            if max_retained_examples is not None and retained_examples >= max_retained_examples:
                stop = True
                break
            encoded_target = int(track.encoded_elements[target_index])
            if stop_token is not None and encoded_target == int(stop_token):
                continue
            if shift_piece_targets:
                assert encoded_target > 0, encoded_target
                target_class = encoded_target - 1
            else:
                target_class = encoded_target
            assert 0 <= target_class < len(class_weights), (target_class, len(class_weights))
            class_weight = float(class_weights[target_class])
            continuation_weight = float(track.continuation_weights[target_index])
            retained = bool(track.training_example_mask[target_index])
            bucket = "retained" if retained else "excluded"
            totals["class_weighted"][bucket] += class_weight
            totals["continuation_class_weighted"][bucket] += class_weight * continuation_weight
            if retained:
                retained_examples += 1
        if stop:
            break
    if max_retained_examples is None:
        assert retained_examples > 0, retained_examples
    else:
        assert retained_examples == max_retained_examples, (retained_examples, max_retained_examples)
    return totals

def _structure_length(data):
    if isinstance(data, dict):
        first_value = next(iter(data.values()))
        return _structure_length(first_value)
    if isinstance(data, (list, tuple)):
        if not data:
            raise ValueError("Cannot infer length from empty sequence")
        return _structure_length(data[0])
    return len(data)

def _slice_structure(data, indices):
    if isinstance(data, dict):
        return {key: _slice_structure(value, indices) for key, value in data.items()}
    if isinstance(data, list):
        return [_slice_structure(value, indices) for value in data]
    if isinstance(data, tuple):
        return tuple(_slice_structure(value, indices) for value in data)
    return data[indices]

def truncate_training_split(*arrays, max_examples=None, fraction=None):
    if max_examples is not None:
        max_examples = int(max_examples)
        assert max_examples >= 1, max_examples
    first_array = next((arr for arr in arrays if arr is not None and hasattr(arr, "__len__")), None)
    if first_array is None:
        return arrays, 0
    size = _structure_length(first_array)
    limit = size
    if fraction is not None:
        limit = min(limit, max(1, math.ceil(size * fraction)))
    if max_examples is not None:
        limit = min(limit, max_examples)
    if fraction is None and max_examples is None:
        return arrays, size
    indices = np.arange(limit, dtype=np.int32)
    truncated = tuple(
        _slice_structure(arr, indices)
        if arr is not None and hasattr(arr, "__len__") and _structure_length(arr) == size else arr
        for arr in arrays
    )
    return truncated, limit

def get_train_test_split(encoded_tracks, window_size, speed=False, grid_model=False, skip_padding_targets=False, split_stop_targets=False, stop_token=None, shift_piece_targets=False, split_physics_targets=False, sequence_window_size=None, split_target_outputs=False, continuation_weighting=False):
    encoded_tracks = list(encoded_tracks)
    if continuation_weighting and not grid_model:
        raise ValueError("Continuation weighting requires grid_model=True")
    random.Random(TRAIN_VAL_TEST_SPLIT_SEED).shuffle(encoded_tracks)

    train_xs, train_ys, val_xs, val_ys, test_xs, test_ys = [], [], [], [], [], []
    train_speed_xs, val_speed_xs, test_speed_xs = [], [], []
    train_physics_ys, val_physics_ys, test_physics_ys = [], [], []
    train_target_xs, val_target_xs, test_target_xs = [], [], []
    train_target_ys, val_target_ys, test_target_ys = [], [], []
    train_stop_ys, val_stop_ys, test_stop_ys = [], [], []
    train_piece_weights, val_piece_weights, test_piece_weights = [], [], []
    train_continuation_weights = []
    val_continuation_weights = []
    test_continuation_weights = []
    train_pct = 0.7
    train_ind = (0, len(encoded_tracks) * train_pct)
    val_pct = 0.15
    val_ind = (train_ind[1], train_ind[1] + (len(encoded_tracks) * val_pct))
    #test_pct = 0.3
    test_ind = (val_ind[1], len(encoded_tracks))

    #if grid_model:
    #    train_xs_parts, val_xs_parts, test_xs_parts = [], [], []
    if grid_model:
        grid_input_names = list(encoded_tracks[0].encoded_grids)
        sparse_grid_inputs = (
            "global_coords" in encoded_tracks[0].encoded_grids
            and (
                "local_coords" in encoded_tracks[0].encoded_grids
                or "global_features" in encoded_tracks[0].encoded_grids
            )
        )
        num_arrays = len(grid_input_names)
        train_xs, val_xs, test_xs = [[] for i in range(num_arrays)], [[] for i in range(num_arrays)], [[] for i in range(num_arrays)]
        train_seq_xs, val_seq_xs, test_seq_xs = [], [], []
        for t, track in enumerate(tqdm(encoded_tracks, desc="Splitting training examples", disable=None)):
            if t < train_ind[1]:
                xs, xss, ys = train_xs, train_speed_xs, train_ys
                seq_xs = train_seq_xs
                stop_ys, piece_weights = train_stop_ys, train_piece_weights
                physics_ys = train_physics_ys
                target_xs, target_ys = train_target_xs, train_target_ys
                continuation_weights = train_continuation_weights
            elif t < val_ind[1]:
                xs, xss, ys =   val_xs,   val_speed_xs,   val_ys
                seq_xs = val_seq_xs
                stop_ys, piece_weights = val_stop_ys, val_piece_weights
                physics_ys = val_physics_ys
                target_xs, target_ys = val_target_xs, val_target_ys
                continuation_weights = val_continuation_weights
            else:
                xs, xss, ys =  test_xs,  test_speed_xs,  test_ys
                seq_xs = test_seq_xs
                stop_ys, piece_weights = test_stop_ys, test_piece_weights
                physics_ys = test_physics_ys
                target_xs, target_ys = test_target_xs, test_target_ys
                continuation_weights = test_continuation_weights

            grid_steps = len(next(iter(track.encoded_grids.values())))
            max_target_index = min(len(track.encoded_elements) - 1, grid_steps)
            assert hasattr(track, "training_example_mask"), "training_example_mask missing for grid-model training track"
            assert len(track.training_example_mask) == len(track.encoded_elements), (len(track.training_example_mask),len(track.encoded_elements))
            if continuation_weighting:
                assert hasattr(track, "continuation_weights"), "continuation_weights missing for MLTrackGen training track"
                assert len(track.continuation_weights) == len(track.encoded_elements), (len(track.continuation_weights),len(track.encoded_elements))
            if split_target_outputs:
                assert hasattr(track, "encoded_target_values") and track.encoded_target_values is not None, "encoded_target_values missing for split_target_outputs"
            for i in range(1, max_target_index + 1):
                if not bool(track.training_example_mask[i]):
                    continue
                if continuation_weighting:
                    continuation_weights.append(float(track.continuation_weights[i]))
                for n, name in enumerate(track.encoded_grids): # each data type...n=0,name='grid';n=1,name='chain'
                    x = track.encoded_grids[name][i-1] #[i-window_size : i]   # 16 lists of 10 lists
                    #assert len(x) == window_size, f"{x}-{len(x)}"
                    xs[n].append(x)
                y = track.encoded_elements[i]  # 10
                if split_stop_targets:
                    assert stop_token is not None
                    if y == stop_token:
                        ys.append(0)
                        stop_ys.append(1.0)
                        piece_weights.append(0.0)
                    else:
                        assert y > 0, y
                        ys.append(y - 1 if shift_piece_targets else y)
                        stop_ys.append(0.0)
                        piece_weights.append(1.0)
                else:
                    if shift_piece_targets:
                        assert y > 0, y
                        ys.append(y - 1)
                    else:
                        ys.append(y)
                if sequence_window_size is not None:
                    seq_x = np.asarray(
                        track.encoded_elements[max(0, i-sequence_window_size): i],
                        dtype=np.int32,
                    ).reshape((-1,))
                    if len(seq_x) > sequence_window_size:
                        seq_x = seq_x[-sequence_window_size:]
                    if len(seq_x) < sequence_window_size:
                        seq_x = np.pad(seq_x, (sequence_window_size - len(seq_x), 0), mode="constant")
                    seq_xs.append(seq_x)
                if speed:
                    if sequence_window_size is not None:
                        seq_speed = np.asarray(
                            track.encoded_speeds[max(0, i-sequence_window_size): i],
                            dtype=np.float32,
                        ).reshape((-1, 3))
                        if len(seq_speed) > sequence_window_size:
                            seq_speed = seq_speed[-sequence_window_size:]
                        if len(seq_speed) < sequence_window_size:
                            seq_speed = np.pad(seq_speed, ((sequence_window_size - len(seq_speed), 0), (0, 0)), mode="constant")
                        xss.append(seq_speed)
                    else:
                        xss.append(track.encoded_speeds[i-1])
                if split_physics_targets:
                    physics_ys.append(track.encoded_speeds[i])
                if split_target_outputs:
                    target_xs.append(np.asarray(track.encoded_target_values[i - 1], dtype=np.float32))
                    target_ys.append(np.asarray(track.encoded_target_values[i], dtype=np.float32))
    else:
        for t, track in enumerate(tqdm(encoded_tracks, desc="Splitting training examples", disable=None)):
            if t < train_ind[1]:
                xs, xss, ys = train_xs, train_speed_xs, train_ys
                stop_ys, piece_weights = train_stop_ys, train_piece_weights
                physics_ys = train_physics_ys
                target_xs, target_ys = train_target_xs, train_target_ys
            elif t < val_ind[1]:
                xs, xss, ys = val_xs, val_speed_xs, val_ys
                stop_ys, piece_weights = val_stop_ys, val_piece_weights
                physics_ys = val_physics_ys
                target_xs, target_ys = val_target_xs, val_target_ys
            else:
                xs, xss, ys = test_xs, test_speed_xs, test_ys
                stop_ys, piece_weights = test_stop_ys, test_piece_weights
                physics_ys = test_physics_ys
                target_xs, target_ys = test_target_xs, test_target_ys

            for i in range(window_size, len(track.encoded_elements)):
                if split_target_outputs:
                    assert hasattr(track, "encoded_target_values") and track.encoded_target_values is not None, "encoded_target_values missing for split_target_outputs"
                x = track.encoded_elements[i-window_size : i]   # 16 lists of 10 lists
                #print(len(x))
                y = track.encoded_elements[i]  # 10
                if skip_padding_targets and y == 0:
                    continue
                if split_stop_targets:
                    assert stop_token is not None
                    if y == stop_token:
                        ys.append(0)
                        stop_ys.append(1.0)
                        piece_weights.append(0.0)
                    else:
                        assert y > 0, y
                        ys.append(y - 1 if shift_piece_targets else y)
                        stop_ys.append(0.0)
                        piece_weights.append(1.0)
                else:
                    if shift_piece_targets:
                        assert y > 0, y
                        ys.append(y - 1)
                    else:
                        ys.append(y)
                #print(len(y))
                #input()
                if speed:
                    z = track.encoded_speeds[i-window_size : i]
                    xss.append(z)
                if split_physics_targets:
                    physics_ys.append(track.encoded_speeds[i])
                if split_target_outputs:
                    target_xs.append(np.asarray(track.encoded_target_values[i - 1], dtype=np.float32))
                    target_ys.append(np.asarray(track.encoded_target_values[i], dtype=np.float32))
                assert len(x) == window_size
                #assert len(z) == window_size

                xs.append(x)

    #print(test_ind, test_xs)

    print("Converting to array form")
    if grid_model:
        for name, xs in [('train', train_xs), ('val', val_xs), ('test', test_xs)]:
            for i in range(num_arrays):
                '''
                lens = set()
                lens2 = set()

                for k in xs[i]:
                    lens.add(len(k))
                    for j in k:
                        lens2.add(j.shape)
                '''
                print(name, i, "stack")
                #print(len(xs[1]))

                if sparse_grid_inputs and grid_input_names[i] in {"global_coords", "local_coords"}:
                    xs[i] = SparseGridList(xs[i], width=3)
                elif sparse_grid_inputs and grid_input_names[i] == "global_features":
                    xs[i] = SparseGridList(xs[i])
                else:
                    xs[i] = np.stack(xs[i], axis=0)
        if sequence_window_size is not None:
            train_xs.append(np.stack(train_seq_xs, axis=0))
            val_xs.append(np.stack(val_seq_xs, axis=0))
            test_xs.append(np.stack(test_seq_xs, axis=0))
        train_speed_xs = np.stack(train_speed_xs, axis=0) if speed else []
        val_speed_xs = np.stack(val_speed_xs, axis=0) if speed else []
        test_speed_xs = np.stack(test_speed_xs, axis=0) if speed else []
        train_target_xs = np.stack(train_target_xs, axis=0) if split_target_outputs else []
        val_target_xs = np.stack(val_target_xs, axis=0) if split_target_outputs else []
        test_target_xs = np.stack(test_target_xs, axis=0) if split_target_outputs else []
        print("Train: length", len(train_xs))
        print("Lengths 0-10:", [len(x) for x in train_xs])
        print("Shapes 0-10:", [x.shape for x in train_xs])
        #input()
    else:
        train_xs = np.stack(train_xs, axis=0)
        train_speed_xs = np.stack(train_speed_xs, axis=0) if speed else []
        #print([len(j) for j in train_speed_xs])
        val_xs = np.stack(val_xs, axis=0)
        val_speed_xs = np.stack(val_speed_xs, axis=0) if speed else []
        test_xs = np.stack(test_xs, axis=0)
        test_speed_xs = np.stack(test_speed_xs, axis=0) if speed else []
        train_target_xs = np.stack(train_target_xs, axis=0) if split_target_outputs else []
        val_target_xs = np.stack(val_target_xs, axis=0) if split_target_outputs else []
        test_target_xs = np.stack(test_target_xs, axis=0) if split_target_outputs else []
        print("Done train xs:", train_xs.shape)

    train_ys = np.asarray(train_ys, dtype=np.int32).reshape((-1,))
    val_ys = np.asarray(val_ys, dtype=np.int32).reshape((-1,))
    test_ys = np.asarray(test_ys, dtype=np.int32).reshape((-1,))
    train_stop_ys = np.asarray(train_stop_ys, dtype=np.float32).reshape((-1,))
    val_stop_ys = np.asarray(val_stop_ys, dtype=np.float32).reshape((-1,))
    test_stop_ys = np.asarray(test_stop_ys, dtype=np.float32).reshape((-1,))
    train_physics_ys = np.asarray(train_physics_ys, dtype=np.float32).reshape((-1, 3))
    val_physics_ys = np.asarray(val_physics_ys, dtype=np.float32).reshape((-1, 3))
    test_physics_ys = np.asarray(test_physics_ys, dtype=np.float32).reshape((-1, 3))
    train_target_ys = np.asarray(train_target_ys, dtype=np.float32).reshape((-1, TARGET_FEATURE_DIM))
    val_target_ys = np.asarray(val_target_ys, dtype=np.float32).reshape((-1, TARGET_FEATURE_DIM))
    test_target_ys = np.asarray(test_target_ys, dtype=np.float32).reshape((-1, TARGET_FEATURE_DIM))
    train_piece_weights = np.asarray(train_piece_weights, dtype=np.float32).reshape((-1,))
    val_piece_weights = np.asarray(val_piece_weights, dtype=np.float32).reshape((-1,))
    test_piece_weights = np.asarray(test_piece_weights, dtype=np.float32).reshape((-1,))
    if continuation_weighting:
        train_continuation_weights = np.asarray(train_continuation_weights, dtype=np.float32).reshape((-1,))
        val_continuation_weights = np.asarray(val_continuation_weights, dtype=np.float32).reshape((-1,))
        test_continuation_weights = np.asarray(test_continuation_weights, dtype=np.float32).reshape((-1,))
        if len(train_continuation_weights) == 0:
            raise ValueError("No MLTrackGen training continuation weights were produced")
        continuation_weight_mean = float(train_continuation_weights.mean())
        assert continuation_weight_mean > 0.0, continuation_weight_mean
        train_continuation_weights /= continuation_weight_mean
        val_continuation_weights /= continuation_weight_mean
        test_continuation_weights /= continuation_weight_mean
        print(
            "MLTrackGen continuation weights: "
            f"training mean before normalization={continuation_weight_mean:.4f}, "
            f"normalized range="
            f"{float(train_continuation_weights.min()):.4f}-"
            f"{float(train_continuation_weights.max()):.4f}"
        )
    else:
        train_continuation_weights = None
        val_continuation_weights = None
        test_continuation_weights = None
    return train_xs, train_ys, val_xs, val_ys, test_xs, test_ys, train_speed_xs, val_speed_xs, test_speed_xs, train_physics_ys, val_physics_ys, test_physics_ys, train_target_xs, val_target_xs, test_target_xs, train_target_ys, val_target_ys, test_target_ys, train_stop_ys, val_stop_ys, test_stop_ys, train_piece_weights, val_piece_weights, test_piece_weights, train_continuation_weights, val_continuation_weights, test_continuation_weights
