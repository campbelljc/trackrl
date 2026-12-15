# trackrl

"""Read and write individual TD9 track designs."""

import os
from operator import attrgetter
from collections import defaultdict, namedtuple

import dill

from openrct2 import *
from geo import Point, Vector
from paths import RCT2_TRACKS_DIR

EntranceExit = namedtuple('EntranceExit', ['type', 'pt', 'direction'])

DIRS = {
    (-1, 0): 1,
    (0, 1):  0,
    (1, 0):  3,
    (0, -1): 2,
}

class Track:
    def add_entrance_exit(self, pt_dicts, require_opposite_pair=False):
        first_point = pt_dicts[0]['pt']
        second_point = pt_dicts[1]['pt']

        sign = lambda v: (v > 0) - (v < 0)
        has_entrance, has_exit = False, False
        self.entrances = []
        for e, elmt in enumerate(self.entrances):
            if bool(elmt.direction >> 7): # exit
                #print("Exit", elmt.pt.y//32, elmt.pt.x//32, elmt.pt.z, elmt.direction)
                self.exit = EntranceExit('exit', (elmt.pt.y//32, elmt.pt.x//32, elmt.pt.z), elmt.direction & 0x7F)
                # get indicator delta between exit and origin (first track coordinate)
                self.exit_delta = ((elmt.pt.y - first_point.y)//32, (elmt.pt.x - first_point.x)//32)
                # turn into indicator (-1, 0, or 1)
                self.exit_delta = (sign(self.exit_delta[0]), sign(self.exit_delta[1]))
                #print("Exit delta:", self.exit_delta)
                has_exit = True
            else: # entrance
                #print("Found entrance:", elmt)
                #print("Entrance", elmt.pt.y//32, elmt.pt.x//32, elmt.pt.z, elmt.direction)
                self.entrance = EntranceExit('entrance', (elmt.pt.y//32, elmt.pt.x//32, elmt.pt.z), elmt.direction & 0x7F)
                self.entrance_delta = ((elmt.pt.y - first_point.y)//32, (elmt.pt.x - first_point.x)//32)
                self.entrance_delta = (sign(self.entrance_delta[0]), sign(self.entrance_delta[1]))
                #print("Entrance delta:", self.entrance_delta)
                has_entrance = True

        #if int(has_exit) + int(has_entrance) == 1:
        #    print("Warning: only one of entrance/exit found for track:", path, "has_entrance:", has_entrance, "has_exit:", has_exit)
        #    continue

        if not has_exit or not has_entrance:
            # must create.
            def sign(x): return (x > 0) - (x < 0)

            # 1) Collect station tiles (in track order)
            station_idxs = [i for i, piece in enumerate(self.elements) if "STATION" in SEGMENTS[piece[0]]]
            station_pts = [pt_dicts[i]["pt"] for i in station_idxs]
            if len(station_pts) < 2:
                raise RuntimeError("Need at least two station tiles.")

            # 2) Determine station axis (along) from the first two station tiles
            p0, p1 = station_pts[0], station_pts[1]
            dy, dx = sign(p1.y - p0.y), sign(p1.x - p0.x)
            along = (dy, 0) if abs(dy) >= abs(dx) else (0, dx)
            assert along != (0, 0), "Station axis is zero vector."

            # Consistent "one side" perpendicular to station axis (right-hand rule)
            perp = (0, along[0]) if along[0] != 0 else (along[1], 0)

            # 3) Compare vertical clearance on the building tiles. An outward
            # path is separate from placing/testing the ride in OpenRCT2.
            track_blocks = [
                block
                for seg_num, _ in self.elements
                for block in TRACK_BLOCKS[seg_num]
                if block != TRACK_BLOCK_END
            ]
            occupied = defaultdict(list)
            for i, pd in enumerate(pt_dicts):
                pt = pd["pt"]
                clearance_height = 3  # Wooden coaster vehicle clearance, in height units.
                if "segment" in pd and "block_index" in pd:
                    block = TRACK_BLOCKS[pd["segment"][0]][pd["block_index"]]
                    clearance_height += block.clearanceZ // 8
                elif len(track_blocks) == len(pt_dicts):
                    clearance_height += track_blocks[i].clearanceZ // 8
                occupied[(pt.y, pt.x)].append((pt.z, pt.z + clearance_height))
            base_z = station_pts[0].z

            def placement_is_clear(station_pt, side, height):
                entrance_y = station_pt.y + side[0]
                entrance_x = station_pt.x + side[1]
                return not any(
                    lower_z < base_z + height and upper_z > base_z
                    for lower_z, upper_z in occupied[(entrance_y, entrance_x)]
                )

            def choose_paired_placements(station_points, preferred_side):
                opposite_side = (-preferred_side[0], -preferred_side[1])
                for entrance_side in (preferred_side, opposite_side):
                    exit_side = (-entrance_side[0], -entrance_side[1])
                    for station_pt in station_points:
                        if (
                            # OpenRCT2's entrance/exit clearances are 7/5 units.
                            placement_is_clear(station_pt, entrance_side, 7)
                            and placement_is_clear(station_pt, exit_side, 5)
                        ):
                            entrance_tile = (
                                station_pt.y + entrance_side[0],
                                station_pt.x + entrance_side[1],
                                base_z,
                            )
                            exit_tile = (
                                station_pt.y + exit_side[0],
                                station_pt.x + exit_side[1],
                                base_z,
                            )
                            return entrance_tile, entrance_side, exit_tile, exit_side
                return None

            # Put the entrance and exit directly across the same station
            # platform piece. Try platform pieces in track order until both
            # building volumes are clear.
            placements = choose_paired_placements(station_pts, perp)
            if placements is None and not require_opposite_pair:
                # Try distinct building tiles along the platform, including
                # two tiles on the same side.
                candidates = [
                    ((pt.y + side[0], pt.x + side[1], base_z), side, pt)
                    for side in (perp, (-perp[0], -perp[1]))
                    for pt in station_pts
                ]
                for entrance_tile, entrance_side, entrance_pt in candidates:
                    if not placement_is_clear(entrance_pt, entrance_side, 7):
                        continue
                    for exit_tile, exit_side, exit_pt in candidates:
                        if entrance_tile == exit_tile:
                            continue
                        if placement_is_clear(exit_pt, exit_side, 5):
                            placements = entrance_tile, entrance_side, exit_tile, exit_side
                            break
                    if placements is not None:
                        break
            if placements is None:
                return False
            (
                entrance_tile,
                entrance_side,
                exit_tile,
                exit_side,
            ) = placements

            self.entrance_delta = entrance_side
            entrance_dir = DIRS[self.entrance_delta]
            self.entrance = EntranceExit(
                "entrance",
                (entrance_tile[0], entrance_tile[1], entrance_tile[2]),  # tile coords
                entrance_dir
            )

            self.exit_delta = exit_side
            exit_dir = DIRS[self.exit_delta]
            self.exit = EntranceExit(
                "exit",
                (exit_tile[0], exit_tile[1], exit_tile[2]),              # tile coords
                exit_dir
            )

        # Retained for bridge compatibility. When the buildings are on opposite
        # sides there is no shared side vector, so use the entrance-facing side.
        self.e_delta = self.entrance_delta

        coords = []
        for pt_dict in pt_dicts:
            coords.append((pt_dict['pt'].y, pt_dict['pt'].x, pt_dict['pt'].z))
        self.coords = coords

        return True

FIELDS = [
    'type',
    'vehicle_type',
    'cost',
    'flags',
    'ride_mode',
    'track_flags',
    'colour_scheme',
    'entrance_style',
    'total_air_time',
    'depart_flags',
    'number_of_trains',
    'number_of_cars_per_train',
    'min_waiting_time',
    'max_waiting_time',
    'operation_setting',
    'max_speed',
    'average_speed',
    'ride_length',
    'max_positive_vertical_g',
    'max_negative_vertical_g',
    'max_lateral_g',
    'inversions',
    'drops',
    'highest_drop_height',
    'excitement',
    'intensity',
    'nausea',
    'upkeep_cost',
    'flags2',
    'vehicle_object_flags',
    'space_required_x',
    'space_required_y',
    'lift_hill_speed',
    'num_circuits',
    'num_track_elements'
]
FIELDS = dict(list(enumerate(FIELDS)))

TYPE_WOODEN_RC = 52
TYPE_MAZE = 20

brakes = defaultdict(int)
def load_track_data(path, data, ride_type=TYPE_WOODEN_RC, check_ride_type=True):
    assert type(data) is list, f"Data must be a list of lines, got {type(data)}"
    #print(path)
    track = Track()
    track.name = path.split('/')[-1].split('.')[0]
    track.elements = []
    track.entrances = []
    track.scenery = []
    mode = 0
    for i, line in enumerate(data):
        line = line.strip()
        if i < len(FIELDS):
            vars(track)[FIELDS[i]] = line
            if FIELDS[i] == 'type':
                if check_ride_type and line != str(ride_type):
                    print(f"Track {track.name} is not a wooden roller coaster, but type {line}. Skipping.")
                    return None
        else: # track elements
            #print(i, line)
            if line.startswith('ENT'):
                mode = 1
                continue
            elif 'SCEN' in line:
                mode = 2
                continue
            if mode == 1:
                #print(line)
                z, d, x, y = line.split(',')
                track.entrances.append(Vector(Point(int(x), int(y), int(z)), int(d)))
                #print(z, d, x, y)
            elif mode == 2:
                track.scenery.append(line.split(','))
            else:
                if ride_type == TYPE_WOODEN_RC:
                    assert ',' in line
                    parts = line.split(',')
                    if len(parts) == 2:
                        seg_num, seg_flag = parts
                        brake_booster_speed = None
                    elif len(parts) == 3:
                        seg_num, seg_flag, brake_booster_speed = parts
                    else:
                        raise ValueError(f"Expected 2 or 3 comma-separated track element fields, got {line!r}")
                    seg_num, seg_flag = int(seg_num), int(seg_flag)
                    if brake_booster_speed is not None:
                        brake_booster_speed = int(brake_booster_speed)
                    seg_name = SEGMENTS[seg_num]

                    if seg_name == "ELEM_BRAKES":
                        if brake_booster_speed is None:
                            #seg_flag = findNextPowerOf2(seg_flag)
                            for i in range(4, 6+1): # color, color, inverted:
                                if seg_flag & (1 << i):
                                    seg_flag ^= (1 << i)
                        else:
                            seg_flag = brake_booster_speed

                        brakes[seg_flag] += 1
                        track.elements.append((seg_num, seg_flag))
                        continue
                    elif 'STATION' in seg_name:
                        seg_flag = 0 if 'END' not in seg_name else 1<<3
                        track.elements.append((seg_num, seg_flag))
                        continue

                    for i in range(4, 6+1): # color, color, inverted:
                        if seg_flag & (1 << i):
                            seg_flag ^= (1 << i)

                    if seg_flag & (1 << 2):
                        seg_flag ^= (1 << 2)

                    if seg_flag & CHAIN_LIFT_FLAGS:
                        track_flags = TRACK_FLAGS[seg_num]
                        #assert track_flags & TRACK_ELEM_FLAG_ALLOW_LIFT_HILL
                        #assert not (track_flags & TRACK_ELEM_FLAG_CURVE_ALLOWS_LIFT)
                        seg_flag = CHAIN_LIFT_FLAGS
                        track_def = TRACK_DEFINITIONS[seg_num]
                        if track_def.vangle_start in [TRACK_SLOPE_DOWN_25, TRACK_SLOPE_DOWN_60, TRACK_SLOPE_DOWN_90] or track_def.vangle_end in [TRACK_SLOPE_DOWN_25, TRACK_SLOPE_DOWN_60, TRACK_SLOPE_DOWN_90]:
                            seg_flag = 0

                    if seg_flag not in [0, 1<<7]:
                        #print(SEGMENTS[seg_num], [i for i in range(8) if seg_flag & (1 << i)])
                        for i in range(1, 6+1):
                            if seg_flag & (1 << i):
                                seg_flag ^= (1 << i)

                    track.elements.append((seg_num, seg_flag))
                elif ride_type == TYPE_MAZE:
                    #print(line, line.split(','))
                    x, y, t, d = line.split(',')
                    x, y, t, d = int(x), int(y), int(t), int(d)
                    track.elements.append((x, y, t, d))

    if any(e[0] >= len(SEGMENTS) for e in track.elements):
        print("*** Bad track pieces:", [e[0] for e in track.elements if e[0] > len(SEGMENTS)])

    track.excitement = float(track.excitement[:-1] + '.' + track.excitement[-1])
    track.intensity = float(track.intensity[:-1] + '.' + track.intensity[-1])
    track.nausea = float(track.nausea[:-1] + '.' + track.nausea[-1])

    if float(track.cost) > 0:
        track.cost = round(350000 - float(track.cost)/10, 2)

    #print(track.name, track.cost)

    track.block_pieces = []
    track.num_coords = 0
    for seg_num, seg_flags in track.elements:
        seg_name = SEGMENTS[seg_num]
        for piece in TRACK_BLOCK_TO_BLOCK_PIECES[seg_num]:
            action = BLOCK_PIECE_TO_INDEX[piece.to_tuple()]
            track.block_pieces.append(action)
        for piece in TRACK_BLOCKS[seg_num]:
            if piece != TRACK_BLOCK_END:
                track.num_coords += 1

    return track

def load_track(path, ride_type=TYPE_WOODEN_RC, check_ride_type=True):
    with open(path) as stream:
        track = load_track_data(path, stream.readlines(), ride_type=ride_type, check_ride_type=check_ride_type)
    if track is not None:
        track.td9_filepath = path
    return track

def ensure_track_block_pieces(track):
    if hasattr(track, "block_pieces"):
        return

    rebuild_track_block_pieces(track)

def rebuild_track_block_pieces(track):
    track.block_pieces = []
    for seg_num, _ in track.elements:
        for piece in TRACK_BLOCK_TO_BLOCK_PIECES[seg_num]:
            action = BLOCK_PIECE_TO_INDEX[piece.to_tuple()]
            track.block_pieces.append(action)

def save_track(track, name=None, track_dir=RCT2_TRACKS_DIR, run_collisions=True, with_entrances=True, stage_for_generation=False):
    track.entrances = []
    if run_collisions:
        from collisions import CollisionData, get_collision_for_segment

        col_datas = [CollisionData.new()]
        for elmt in track.elements[:3]:
            col_datas.append(get_collision_for_segment(elmt, col_datas[-1]))

        #vectors = get_vectors(track.elements, k=3)
        # get station elements
        #stations = vectors #[:3]
        diff_x = col_datas[0].v.pt.x - col_datas[-1].v.pt.x
        diff_y = col_datas[0].v.pt.y - col_datas[-1].v.pt.y
        # get direction perpendicular...
        #print(diff_x, diff_y)
        if with_entrances:
            if diff_y != 0:
                track.entrances.append(Vector(Point(100*32, -32, 0), 1))
                track.entrances.append(Vector(Point(101*32, -32, 0), 1))
            else:
                track.entrances.append(Vector(Point(-32, 100*32, 0), 1)) #2*32
                track.entrances.append(Vector(Point(-32, 101*32, 0), 1)) #3*32
    else:
        if with_entrances:
            track.entrances.append(Vector(Point(100*32, -32, 0), 1))
            track.entrances.append(Vector(Point(101*32, -32, 0), 1))

    os.makedirs(track_dir, exist_ok=True)
    path = f"{track_dir}/{track.name if name is None else name}.td9"
    suffix = '.pending' if stage_for_generation else ''
    track.num_track_elements = str(len(track.elements))
    with open(path + suffix, 'w') as f:
        for attr in attrgetter(*FIELDS.values())(track):
            if type(attr) is float:
                attr = str(attr).replace('.', '')
            f.write(attr + "\n")
        for i, elem in enumerate(track.elements):
            if len(elem) == 3:
                seg_num, seg_name, seg_flag = elem
            else:
                seg_num, seg_flag = elem
            if SEGMENTS[seg_num] == "ELEM_END_STATION":
                seg_flag = 1<<3
            f.write(f'{seg_num},{seg_flag}\n')
            #if i < len(track.elements)-1:
            #    f.write('\n')
        f.write('ENT\n')
        for i, ent in enumerate(track.entrances):
            f.write(f'{ent.pt.z},{ent.direction},{ent.pt.x},{ent.pt.y}')
            f.write('\n')
        f.write('SCEN\n')
        for i, scen in enumerate(track.scenery):
            f.write(','.join([str(s) for s in scen]))
            if i < len(track.scenery)-1:
                f.write('\n')
        if stage_for_generation:
            f.flush()
            os.fsync(f.fileno())
    track.td9_filepath = path
    with open(path[:-3]+'.dill' + suffix, 'wb') as f:
        dill.dump(track, f)
        if stage_for_generation:
            f.flush()
            os.fsync(f.fileno())
    return path
