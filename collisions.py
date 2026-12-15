# trackrl

import sys
import copy
import dill
import os, traceback, math
from collections import defaultdict, OrderedDict
from functools import lru_cache

from tqdm import tqdm
from glob import glob
from tabulate import tabulate
import numpy as np
np.set_printoptions(threshold=sys.maxsize)

from geo import *
from openrct2 import *

LEGACY_WOODEN_VEHICLE_SPACING = 174320
LEGACY_WOODEN_VEHICLE_MASS = 350
OPENRCT_WOODEN_VEHICLE_Z_OFFSET = 8
OPENRCT_WOODEN_VEHICLE_SPACING = 208896
OPENRCT_WOODEN_VEHICLE_MASS = 540
COLLISION_PHYSICS_VERSION = 2
CURVE_TIME_BASIS = 'elapsed_ticks_v1'

def get_ride_rating_vehicle_z(track_location, move_info):
    raw_z = (
        track_location['pt'].z * COORDS_Z_STEP
        + move_info.pt.z
        + OPENRCT_WOODEN_VEHICLE_Z_OFFSET
    )
    return c_div_pos(raw_z, COORDS_Z_STEP)

def copy_vars(_vars):
    vars_copy = _vars.copy()
    cars = []
    for car in _vars['cars']:
        car_copy = car.copy()
        car_copy['update_flags'] = car['update_flags'].copy()
        cars.append(car_copy)
    vars_copy['cars'] = cars
    vars_copy['ProximityScores'] = _vars['ProximityScores'].copy()
    vars_copy['speeds'] = _vars['speeds'].copy()
    vars_copy['speeds_mph'] = _vars['speeds_mph'].copy()
    return vars_copy

def init_cars(vars_copy, col_data):
    for car in vars_copy['cars']:
        car['next_segment'] = False
        car['looping'] = False
        if car['TrackLocation'] is None:
            car['TrackLocation'] = col_data.points[0]
            car['TrackDirection'] = col_data.points[0]['v'].direction
            car['TrackType'] = col_data.points[0]['segment'][0]
            car['cur_block'] = 0
            car['SegName'] = col_data.points[0]['seg_name']
            car['SegFlags'] = col_data.points[0]['seg_flags']
            car['s'] = 0

class CollisionData:
    def __init__(self, collided, col_d, v, speed, gfV, gfL, s, max_gfL, pieces, num_consecutive_flat_segments, _vars, cur_p, points, blocks, new_points, speed_mph, costs, speeds_dict, use_openrct_vehicle_physics=False, point_times=None):
        self.collided = collided
        self.col_d = col_d
        self.v = v
        self.speed = speed
        self.speed_mph = speed_mph
        self.gfV = gfV
        self.gfL = gfL
        self.s = s
        self.max_gfL = max_gfL
        self.pieces = pieces
        self.num_consecutive_flat_segments = num_consecutive_flat_segments
        self._vars = _vars
        
        self.cur_p = cur_p
        self.points = points
        self.blocks = blocks
        self.new_points = new_points
        self.err_msg = ""
        self.costs = costs
        self.speeds_dict = speeds_dict
        self.point_times = {} if point_times is None else point_times
        self.use_openrct_vehicle_physics = bool(use_openrct_vehicle_physics)
    
    def copy(self):
        col_d = copy.copy(self.col_d)
        for k in col_d:
            col_d[k] = list(col_d[k])
        v = Vector(self.v)
        vars_copy = copy_vars(self._vars)
        
        return CollisionData(self.collided, col_d, v, self.speed, self.gfV, self.gfL, s=self.s, max_gfL=self.max_gfL, pieces=list(self.pieces), num_consecutive_flat_segments=self.num_consecutive_flat_segments, _vars=vars_copy, cur_p=self.cur_p, points=dict(self.points), blocks=list(self.blocks), new_points=list(self.new_points), speed_mph=self.speed_mph, costs=list(self.costs), speeds_dict=dict(self.speeds_dict), use_openrct_vehicle_physics=self.use_openrct_vehicle_physics, point_times=dict(vars(self).get('point_times', {})))
    
    @classmethod
    def new(cls, pt=None, use_openrct_vehicle_physics=False, record_timing=False):
        #assert pt is None or type(pt) is Point, type(pt)
        cars = []
        
        if pt is None:
            start_pt = Point()
        else:
            start_pt = Point.from_Point(pt)
        vehicle_spacing = LEGACY_WOODEN_VEHICLE_SPACING
        vehicle_mass = LEGACY_WOODEN_VEHICLE_MASS
        if use_openrct_vehicle_physics:
            vehicle_spacing = OPENRCT_WOODEN_VEHICLE_SPACING
            vehicle_mass = OPENRCT_WOODEN_VEHICLE_MASS
        
        # CreateVehicles
        remainingDistance = 0;
        chosenLoc = Point.from_Point(start_pt) #1000, 1000, 500)
        # vehicle_create_trains
        #for (vehicleIndex = 0; vehicleIndex < ride->num_vehicles; vehicleIndex++):
            #train_ref train = vehicle_create_train(rideIndex, trainsPos, vehicleIndex, &remainingDistance, trackElement);
            # vehicle_create_train
        for i in range(3): # (carIndex = 0; carIndex < ride->num_cars_per_train; carIndex++):
            #auto vehicle = ride_entry_get_vehicle_at_position(ride->subtype, ride->num_cars_per_train, carIndex);       
            #rct_ride_entry* rideEntry = get_ride_entry(rideEntryIndex);
            #if (position == 0 && rideEntry->front_vehicle != 255)
            #    return rideEntry->front_vehicle;
            #_legacyType.FrontCar = Json::GetNumber<uint8_t>(headCars[0], 0xFF);
            
            #auto car = vehicle_create_car(
            #    rideIndex, 0, carIndex, vehicleIndex, trainPos, remainingDistance, trackElement)
            # vehicle_create_car
            
            edx = vehicle_spacing >> 1
            remainingDistance -= edx
            cars.append({
                'remaining_distance': remainingDistance,
                'mass': vehicle_mass,
                'velocity': 0,
                'acceleration': 0,
                'sub_state': 0,
                'Pitch': 0,
                'bank_rotation': 0,
                'TrackLocation': None,
                'pt': Point.from_Point(chosenLoc),
                'track_progress': 31,
                'status': STATUS_DEPARTING, #MOVINGTOENDOFSTATION,
                'update_flags': [],
                #'seg_num': 0,
            })
            remainingDistance -= edx
            delta = Point(-word_9A2A60[0][0]/32, -word_9A2A60[0][1]/32, 0)
            #print(type(delta), type(chosenLoc))
            chosenLoc += delta #8//8)
            
        _vars = {
            'status': STATUS_MOVINGTOENDOFSTATION,
            '_vehicleVelocityF64E08': 0, # set in UpdateVelocity
            '_vehicleVelocityF64E0C': 0, # set in UpdateVelocity
            '_vehicleStationIndex': None,
            'cars': cars,
            
            # measurements
            'average_speed_test_timeout': 0,
            'max_speed': 0,
            'average_speed': 0,
            'max_speed_mph': 0,
            'average_speed_mph': 0,
            'speeds': [],
            'speeds_mph': [], 
            'SegmentTime': 0,
            'elapsed_ticks': 0,
            'record_timing': bool(record_timing),
            'SegmentLength': 0,
            'previous_vertical_g': 0,
            'previous_lateral_g': 0,
            'total_air_time': 0,
            'max_positive_vertical_g': FIXED_2DP(1, 0),
            'max_negative_vertical_g': FIXED_2DP(1, 0),
            'max_lateral_g': 0,
            'CurTestTrackLocation': None,
            'testing_flags': 0,
            'drops': 0,
            'special_track_elements': 0,
            'turn_count_default': 0,
            'turn_count_banked': 0,
            'turn_count_sloped': 0,
            'highest_drop_height': 0,
            'start_drop_height': 0,
            '_vehicle_rating_z': 0,
            'collision_physics_version': COLLISION_PHYSICS_VERSION,
            'use_openrct_vehicle_physics': bool(use_openrct_vehicle_physics),
            'inversions': 0,
            'num_cars_per_train': 3,
            'ProximityScores': [0] * 26,
            'min_z': pt.z if pt is not None else 0, #1000,
        }
        return cls(collided=False,
                     col_d=defaultdict(list),
                     v=Vector(start_pt, 0), # 1000, 1000, 500
                     speed=6, speed_mph=6,
                     gfV=0, gfL=0, s=0, max_gfL=0,
                     pieces=[], num_consecutive_flat_segments=0,
                     _vars=_vars, cur_p=0, points=dict(), blocks=[], new_points=[], costs=[], speeds_dict={}, use_openrct_vehicle_physics=use_openrct_vehicle_physics)
    
    def __hash__(self):
        return hash(tuple((self.v.pt.x, self.v.pt.y, self.v.pt.z, self.v.direction))) #self.v.pt.d, 
    
    def __lt__(self, other):
        if self.pieces[-1] == 'ELEM_FLAT':
            return True
        elif other.pieces[-1] == 'ELEM_FLAT':
            return False
        else:
            return len(self.col_d) < len(other.col_d)
    
    def __eq__(self, other):
        return self.pieces[-1][0] == other.pieces[-1][0] and self.v.direction == other.v.direction and self.v.pt.x == other.v.pt.x and self.v.pt.y == other.v.pt.y and self.v.pt.z == other.v.pt.z

    def get_ordered_points(self):
        pts = {}
        for pt_to_reserve, lst in self.col_d.items():
            for s, segment, seg_name, seg_flags, v, base_z, clearance_z, quarters, k in lst:
                pts[s] = {
                    'segment': segment,
                    'seg_name': seg_name,
                    'seg_flags': seg_flags,
                    'v': v,
                    'pt': Point(pt_to_reserve[0], pt_to_reserve[1], base_z),
                }
        return pts

# These process-global caches are shared by every episode in a rollout worker.
# Their keys include position or continuously varying physics state, so they must
# be bounded for long-running training jobs.
PTS_TO_RESERVE_CACHE_MAX_SIZE = 10_000
SPEED_CACHE_MAX_SIZE = 4_096

def _store_bounded_cache(cache, key, value, max_size):
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > max_size:
        cache.popitem(last=False)

pts_to_reserve_cache = OrderedDict()
def get_pts_to_reserve(seg_num, cur_v, ignore_preview=False):
    assert not ignore_preview
    
    data = (seg_num, cur_v.pt.tuple(), cur_v.direction)
    if data in pts_to_reserve_cache:
        return pts_to_reserve_cache[data]
    
    blocks = TRACK_BLOCKS[seg_num]
    coords = TRACK_COORDINATES[seg_num]
    temp_z = -coords.z_begin//8 + coords.z_end//8
    
    support_cost = 0 # no scenery to clear
    pts_to_reserve = []
    for k, block in enumerate(blocks):
        if block == TRACK_BLOCK_END:
            break
        #if ignore_preview and block.flags & RCT_PREVIEW_TRACK_FLAG_0:
        #    continue
        rot = Point(-block.x//32, -block.y//32).Rotate(cur_v.direction)
        rot.z = block.z//8
        map_loc = cur_v.pt + rot
        assert int(block.z/8) == block.z//8
    
        base_z = floor2(map_loc.z, 1)
        if temp_z < 0:
            base_z += temp_z

        clearance_z = block.clearanceZ + 3*8 # keep multiplied by 8 so floorZ will work with fractional values
        # ***** 4*8
        clearance_z = floor2(clearance_z, 1)//8 + base_z
        
        support_height = block.z # since we are building on flat land
        #assert support_height >= 0
        support_cost += ((support_height / (2 * 8)) * WOODEN_ROLLER_COASTER_RTD['BuildCosts']['SupportPrice'])
        
        quarters = block.quarters.Rotate(cur_v.direction & 3)
        pts_to_reserve.append((map_loc, base_z, clearance_z, quarters, k, len(blocks), block.flags & RCT_PREVIEW_TRACK_FLAG_0))
    
    _store_bounded_cache(
        pts_to_reserve_cache,
        data,
        (pts_to_reserve, support_cost),
        PTS_TO_RESERVE_CACHE_MAX_SIZE,
    )
    return pts_to_reserve, support_cost

def _advance_segment_vector(v, seg_num):
    coords = TRACK_COORDINATES[seg_num]
    delta = Point(coords.x//32, coords.y//32).Rotate(v.direction^2)
    v.pt = v.pt + delta
    v.pt.z = v.pt.z - coords.z_begin//8 + coords.z_end//8
    v.direction = ((v.direction & 3) + coords.rotation_end - coords.rotation_begin) & 3
    if coords.rotation_end & 4:
        v.direction |= 4
    else:
        v.pt = v.pt + Point(-CoordsDirectionDelta[v.direction].x//32, -CoordsDirectionDelta[v.direction].y//32)

speed_cache = OrderedDict()
@lru_cache(maxsize=None)
def collision_point_progress(seg_num):
    """Map collision block centres to vehicle path positions in block order."""
    # Canonical orientation keeps this mapping independent of world position.
    # Vehicle offsets and raw block offsets are in world units; collision pt
    # coordinates instead use mirrored tiles (XY) and height steps (Z).
    path = np.array([(v.pt.x, v.pt.y, v.pt.z) for v in TrackVehicleInfoListDefault[seg_num << 2]], dtype=float)
    coords = TRACK_COORDINATES[seg_num]
    z_offset = min(0, coords.z_end - coords.z_begin)
    blocks = [block for block in TRACK_BLOCKS[seg_num] if block != TRACK_BLOCK_END]
    centres = np.array([(block.x + 16, block.y + 16, block.z + z_offset) for block in blocks], dtype=float)
    distances = ((centres[:, None, :] - path[None, :, :]) ** 2).sum(axis=2)

    # Minimum-distance monotone assignment. Preview blocks are retained and
    # may share a representative position with another collision block.
    cost = distances[0]
    parents = []
    indices = np.arange(len(path))
    for distance in distances[1:]:
        prefix_cost = np.minimum.accumulate(cost)
        improved = np.r_[True, cost[1:] < prefix_cost[:-1]]
        parent = np.maximum.accumulate(np.where(improved, indices, 0))
        parents.append(parent)
        cost = distance + prefix_cost
    progress = [int(np.argmin(cost))]
    for parent in reversed(parents):
        progress.append(int(parent[progress[-1]]))
    return tuple(reversed(progress))

def collision_point_ticks(seg_num, element_index, motion_trace, terminal_tick=None):
    samples = [(progress, tick) for tick, element, progress in motion_trace if element == element_index]
    targets = np.asarray(collision_point_progress(seg_num))
    if not samples:
        if terminal_tick is not None:
            return [terminal_tick] * len(targets)
        raise ValueError(f'Missing vehicle traversal for element {element_index}')
    progress, ticks = np.asarray(samples, dtype=float).T
    if np.any(np.diff(ticks) < 0):
        raise ValueError('Vehicle timestamps must be chronological')
    # Initial train placement can back up within the first station element.
    # Use first passage, including positions already reached at tick zero.
    progress = np.maximum.accumulate(progress)
    if targets.max() > progress[-1] and terminal_tick is None:
        raise ValueError(f'Incomplete vehicle traversal for element {element_index}')
    indices = np.searchsorted(progress, targets, side='left')
    # The simulator ends on entry to the return station. Remaining station
    # viewpoints are terminal observations, all at the arrival tick.
    if terminal_tick is not None:
        ticks = np.r_[ticks, terminal_tick]
    return ticks[indices].astype(int).tolist()

def normalized_point_times(col_data):
    if not col_data._vars.get('record_timing', False):
        raise ValueError('Collision data has no point timing; rebuild the collision cache')
    point_ids = list(col_data.points)
    if set(point_ids) != set(col_data.point_times):
        raise ValueError('Collision point timestamps are incomplete')
    ticks = np.array([col_data.point_times[point_id] for point_id in point_ids], dtype=float)
    end_tick = col_data._vars['elapsed_ticks']
    if end_tick <= 0 or not len(ticks) or np.any(np.diff(ticks) < 0) or ticks[0] < 0 or ticks[-1] > end_tick:
        raise ValueError('Invalid collision point timing')
    # All curves share simulation start (tick zero) and simulation end, even
    # when the last viewpoint occurs before the end of the ride.
    return ticks / end_tick

def build_point_samples(col_data, element_ticks, excitements):
    norm_times = normalized_point_times(col_data)
    ticks = [col_data.point_times[point_id] for point_id in col_data.points]
    element_ticks = np.asarray(element_ticks, dtype=float)
    excitements = np.asarray(excitements, dtype=float)
    if len(element_ticks) != len(excitements) or np.any(np.diff(element_ticks) < 0):
        raise ValueError('Invalid element rating timestamps')
    # Keep the last rating when multiple element boundaries share a tick.
    keep = np.r_[np.diff(element_ticks) > 0, True]
    point_excitements = np.interp(ticks, element_ticks[keep], excitements[keep])
    return {
        'time_basis': CURVE_TIME_BASIS,
        'point_ids': list(col_data.points),
        'times': ticks,
        'norm_times': norm_times.tolist(),
        'excitements': point_excitements.tolist(),
        'ride_start_tick': 0,
        'ride_end_tick': col_data._vars['elapsed_ticks'],
    }

def get_collision_for_segment(segment, col_data, update=True, verbose=False, stop_early=False, skip_flat=False, copy=True, ignore_preview=False, limit_intensity=False):
    if copy:
        col_data = col_data.copy()
    col_data.err_msg = ""

    #verboseprint = print if verbose else lambda *a, **k: print(*a, **k) if any(isinstance(k, Iterable) and '***' in k for k in a) else ''
    verboseprint = print if verbose else lambda *a, **k: ''
    
    if verbose: print("ADDING PIECE", SEGMENTS[segment[0]])
    col_data.pieces.append(segment)
    if len(segment) > 2:
        seg_num, seg_name, seg_flags = segment
    else:
        seg_num, seg_flags = segment
    seg_name = SEGMENTS[seg_num]
    coords = TRACK_COORDINATES[seg_num]
    track_def = TRACK_DEFINITIONS[seg_num]
    
    #if verbose:
    #    verboseprint("\nCOLLISION DETECTION FOR PLACED SEGMENT")
    #    #for i, piece in enumerate(col_data.pieces):
    #    print(len(col_data.pieces)-1, SEGMENTS[col_data.pieces[-1][0]])
    #verboseprint(col_data.s, seg_name)
    if verbose:
        print("\n\n***\n\n", col_data.s, "Start analysis of full segment", seg_name, segment) #col_data.s)
        #print(col_data.s, seg_name, segment)
    
    
    ####
    ## Flat pieces (not strictly collision)
    ####
    
    col_data.num_consecutive_flat_segments += 1
    if track_def.vangle_end != TRACK_SLOPE_NONE:
        col_data.num_consecutive_flat_segments = 0
    
    if col_data.num_consecutive_flat_segments > 10 and 'STATION' not in seg_name and not skip_flat:
        col_data.collided = True
        col_data.err_msg = "*** COLLISION: More than 10 consec flat segments."
        verboseprint(col_data.err_msg)
        if stop_early:
            return col_data
    
    ####
    ## Find coordinates to reserve for this track piece
    ####
    
    v = col_data.v # alias

    pts_to_reserve, cost = get_pts_to_reserve(seg_num, v, ignore_preview=ignore_preview)
    
    # TrackPlaceAction.cpp::396
    price = WOODEN_ROLLER_COASTER_RTD['BuildCosts']['TrackPrice']
    price *= TRACK_PRICES[seg_num]
    price >>= 16
    cost += price
    col_data.costs.append(cost)
    
    ####
    ## Update the current vector.
    ####
    _advance_segment_vector(v, seg_num)
    
    ####
    ## Try to reserve the coordinates.
    ####
    
    coords = []
    col_data.new_points = []
    for map_loc, base_z, clearance_z, quarters, k, _, preview_flag in pts_to_reserve:
        pt_to_reserve = (map_loc.x, map_loc.y) #, z)
        verboseprint(f"Piece {col_data.s} {seg_name} reserving {pt_to_reserve} from {base_z} to {clearance_z} quarters {quarters}")
        
        #for col_pt in :
        #if len(col_data.col_d[pt_to_reserve]) > 0:
        # get the potentially colliding points.
        #col_pts = col_data.col_d[pt_to_reserve]
        collided = False
        for s_, _, seg_name_, _, _, base_z_, clearance_z_, quarters_, _ in col_data.col_d[pt_to_reserve]:
            if s_ in [col_data.s, col_data.s-1]:
                continue
            if base_z < clearance_z_ and clearance_z > base_z_:
                if quarters_.tileQuarter & quarters.tileQuarter:
                    collided = True
                    break
    
        if collided:
            data_s = tabulate([[col_data.s, segment, seg_name, seg_flags, col_data.v, base_z, clearance_z, quarters, k], *col_data.col_d[pt_to_reserve]])
            col_data.collided = True
            col_data.err_msg = f"\n\n*** COLLISION at block {k} for position {pt_to_reserve}\n{data_s}"
            verboseprint(col_data.err_msg)
            if stop_early:
                #print("Collision reserving coordinates, returning early")
                return col_data #.set_collision(copy)

        if update:
            #reserved.add(pt_to_reserve)
            copy_v = Vector(col_data.v)
            col_data.col_d[pt_to_reserve].append((col_data.s, segment, seg_name, seg_flags, copy_v, base_z, clearance_z, quarters, k))
            col_data.points[col_data.cur_p] = {
                'element_index': col_data.s,
                'block_index': k,
                'segment': segment,
                'seg_name': seg_name,
                'seg_flags': seg_flags,
                'v': copy_v,
                'pt': Point(pt_to_reserve[0], pt_to_reserve[1], base_z),
                'def': TRACK_DEFINITIONS[seg_num],
                'preview': preview_flag,
                'block_piece_index': (
                    BLOCK_PIECE_TO_INDEX[
                        TRACK_BLOCK_TO_BLOCK_PIECES[seg_num][k].to_tuple()
                    ]
                    if k < len(TRACK_BLOCK_TO_BLOCK_PIECES[seg_num])
                    else 0
                ),
            }
            coords.append(col_data.points[col_data.cur_p])
            col_data.new_points.append((col_data.cur_p, col_data.points[col_data.cur_p]))
            #print("Setting", cur_p)
            col_data.cur_p += 1
    
    
    ####
    ## Speed + G-forces calculation
    ####
    
    #'''
    vars_copy = copy_vars(col_data._vars)
    init_cars(vars_copy, col_data)
        
    #print("Checking speed for cur segment", seg_name, seg_flags)
    #print("Vars:", col_data.points, vars_copy, col_data.col_d, col_data.blocks)
    
    prev_piece = col_data.pieces[-2] if len(col_data.pieces) > 1 else None
    prev_piece_name = SEGMENTS[prev_piece[0]] if prev_piece is not None else "(start)"
    use_openrct_vehicle_physics = bool(col_data._vars.get('use_openrct_vehicle_physics', False))
    data = (use_openrct_vehicle_physics, prev_piece, col_data._vars['cars'][0]['velocity']//10, col_data._vars['cars'][0]['acceleration']//10, col_data._vars['cars'][0]['remaining_distance']//10, col_data.speed_mph, (seg_num, seg_flags))
    if verbose: print("*** Calculating speed for", data)
    if verbose: print(prev_piece_name, "-->", SEGMENTS[seg_num], seg_num, seg_flags)
    
    ct = 0
    speed = 0
    orig_vars = col_data._vars
    speeds_dict = {}
    motion_trace = None
    if vars_copy.get('record_timing', False):
        car = vars_copy['cars'][0]
        motion_trace = [(vars_copy['elapsed_ticks'], car['cur_block'], car['track_progress'])]
    while not vars_copy['cars'][0]['next_segment']: # car has surpassed current seg num.
        ct += 1
        if ct > 1000:
            #print(vars_copy['cars'][0]['velocity'])
            #assert False
            col_data.collided = True
            col_data.err_msg = f"Bad speed?"
            verboseprint(col_data.err_msg)
            break
        if vars_copy['cars'][0]['velocity'] <= 0:
            vars_copy['cars'][0]['velocity'] = 50000
            vars_copy['cars'][0]['acceleration'] = 50000
        
        vars_copy = copy_vars(vars_copy)
        err = False
        try:
            if get_bad_speeds_for_segment(col_data.points, vars_copy, col_data.col_d, col_data.blocks+[coords], speeds_dict, verbose=verbose, at_end='stop', motion_trace=motion_trace):
                break
        except ValueError:
            #verboseprint(traceback.format_exc())
            err = True
            col_data.err_msg = traceback.format_exc()
        cur_seg_num, speed = vars_copy['cars'][0]['cur_block'], vars_copy['cars'][0]['velocity'] #???
        #verboseprint("Speed:", speed, rct2speed_to_mph(verbose, speed))        
        if err or (speed <= 0 and cur_seg_num > 0 and vars_copy['status'] == STATUS_TRAVELLING):
            col_data.collided = True
            #print(type(col_data.pieces[-2]))
            #print(col_data.pieces[-2])
            if type(col_data.pieces[-2]) == tuple:
                prev_seg_name = SEGMENTS[col_data.pieces[-2][0]]
            else:
                prev_seg_name = str(col_data.pieces[-2])
            col_data.err_msg = f"*** COLLISION: Velocity too low. Err: {err}; speed: {speed}. Seg: {seg_name}; previous: {prev_seg_name}; traceback: {col_data.err_msg}"
            verboseprint(col_data.err_msg)            
            col_data.speed = -1
            col_data.speed_mph = -1
            
            if verbose:
                print("New:", (True, vars_copy, orig_vars))
            if stop_early:
                #print("Bad speed, returning early")
                return col_data #.set_collision(copy)
    #pprint(coords)
    #pprint(speeds_dict)
    #input("AB")
    col_data._vars = vars_copy
    if motion_trace is not None:
        terminal_tick = vars_copy['elapsed_ticks'] if vars_copy['status'] == STATUS_ARRIVING and 'STATION' in seg_name else None
        point_ticks = collision_point_ticks(seg_num, col_data.s, motion_trace, terminal_tick=terminal_tick)
        assert len(point_ticks) == len(col_data.new_points)
        col_data.point_times.update((point_id, tick) for (point_id, _), tick in zip(col_data.new_points, point_ticks))
    col_data.speeds_dict.update(speeds_dict)
    ride_ratings_calc(col_data._vars, col_data.col_d, verbose=verbose)
        
    col_data.speed = speed
    col_data.speed_mph = rct2speed_to_mph(True, speed)
    col_data._vars['max_speed_mph'] = max(col_data._vars['max_speed_mph'], col_data.speed_mph)
    col_data._vars['speeds_mph'].append(col_data.speed_mph)
    col_data.gfV, col_data.gfL = col_data._vars['previous_vertical_g'], col_data._vars['previous_lateral_g']
    
    verboseprint("Speed:", col_data.speed, col_data.speed_mph)     
    verboseprint(f"G-forces: +{col_data.gfV/2} vertical, +{col_data.gfL/2} lateral")
    
    verboseprint(f"Excitement: {col_data._vars['excitement']}; intensity: {col_data._vars['intensity']}; nausea: {col_data._vars['nausea']}")
    verboseprint(f"Total value: {col_data._vars['value']}")
    
    if limit_intensity and col_data._vars['intensity'] > 1000:
        col_data.collided = True
        col_data.err_msg = f"*** COLLISION: Intensity too high ({col_data._vars['intensity']})"
        verboseprint(col_data.err_msg)
        if stop_early:
            return col_data
    
    verboseprint("End analysis of", seg_name, col_data.s, "\n")
    col_data.s += 1
    col_data.blocks.append(coords)
    if verbose: print("ADDING BLOCK", coords[-1]['seg_name'])
    assert len(col_data.blocks) == col_data.s, f"The number of recorded block sets ({len(col_data.blocks)}) does not match the current segment number ({col_data.s}). Current blocks are: {[[SEGMENTS[d['segment'][0]] for d in lst] for lst in col_data.blocks]}"
    
    col_data.max_gfL = max(col_data.max_gfL, col_data.gfL)
        
    return col_data

def _normalize_bounds(max_size):
    if max_size is None:
        return None
    if type(max_size) is int:
        return (0, max_size, 0, max_size, 0, math.inf)
    if len(max_size) == 3:
        return (0, max_size[0], 0, max_size[1], 0, max_size[2])
    if len(max_size) == 6:
        return tuple(max_size)
    raise ValueError(f"Expected max_size as int, 3-tuple, or 6-tuple, got {max_size}")

def _point_out_of_bounds(max_size, x, y, z, ignore_z=False):
    bounds = _normalize_bounds(max_size)
    if bounds is None:
        return False
    min_x, max_x, min_y, max_y, min_z, max_z = bounds
    if x < min_x or x >= max_x or y < min_y or y >= max_y:
        return True
    if not ignore_z and (z < min_z or z >= max_z):
        return True
    return False

def check_point_collision(seg_name, max_size, col_d, s, map_loc, base_z, clearance_z, quarters, cur_d, cur_block_num, total_blocks, start_v, verbose, ignore_z=False):
    if base_z < 0 and not ignore_z:
        #if verbose: print(f"Skipping {seg_name} (outside of grid: z={base_z})")
        return True
    if _point_out_of_bounds(max_size, map_loc.x, map_loc.y, base_z, ignore_z=ignore_z):
        #if verbose: print(f"Skipping {seg_name} (outside of grid: {map_loc.x, map_loc.y, base_z})")
        return True
    
    pt_to_reserve = (map_loc.x, map_loc.y)
    for s_, _, seg_name_, _, _, base_z_, clearance_z_, quarters_, _ in col_d[pt_to_reserve]:
        if s_ == s-1:
            continue
        if seg_name_ == "ELEM_BEGIN_STATION" and cur_d == start_v.direction and cur_block_num >= total_blocks-1:
            continue
        if base_z < clearance_z_ and clearance_z > base_z_:
            #if seg_name_ == "ELEM_BEGIN_STATION":
            #    print(v.direction, start_v.direction, "begin")
            #    #input()
            if quarters_.tileQuarter & quarters.tileQuarter:
                #if verbose: print(f"Skipping {seg_name} (obstructed by {s_} {seg_name_} between {base_z}-{clearance_z} to {base_z_}-{clearance_z_})")
                return True
    return False

def check_point_collision2(col_d, pt_to_reserve, s, v, start_v, ending_piece, base_z, clearance_z, quarters, seg_name, verbose):
    # check this point against any other points on the same (x, y) spot.
    for s_, _, seg_name_, _, _, base_z_, clearance_z_, quarters_, _ in col_d[pt_to_reserve]:
        if s_ == s-1:
            continue
        if seg_name_ == "ELEM_BEGIN_STATION" and v.direction == start_v.direction and ending_piece:
            continue
        if base_z < clearance_z_ and clearance_z > base_z_:
            if quarters_.tileQuarter & quarters.tileQuarter:
                #if verbose: print(f"Skipping (obstructed by {s_} {seg_name_} between {base_z}-{clearance_z} to {base_z_}-{clearance_z_})")
                return True
    return False

def _blocks_have_compatible_angle_bank_transitions(blocks, verbose=False):
    for i in range(len(blocks) - 1):
        if not blocks[i] or not blocks[i + 1]:
            continue
        cur_seg_num = blocks[i][0]['segment'][0]
        next_seg_num = blocks[i + 1][0]['segment'][0]
        cur_def = TRACK_DEFINITIONS[cur_seg_num]
        next_def = TRACK_DEFINITIONS[next_seg_num]
        if (next_def.vangle_start, next_def.bank_start) != (cur_def.vangle_end, cur_def.bank_end):
            if verbose:
                print(
                    "Bad: simulated block angle/bank transition",
                    SEGMENTS[cur_seg_num],
                    "->",
                    SEGMENTS[next_seg_num],
                    (cur_def.vangle_end, cur_def.bank_end),
                    (next_def.vangle_start, next_def.bank_start),
                )
            return False
    return True

def get_next_segment_validities(elmt_mapping, col_data, verbose=False, max_size=None, constraint_dict=None, forbidden=[], max_flats=math.inf, start_v=None, prefer_no_chain_lift=True, chain_lift_flat_continuation=False):
    pieces, v, col_d, s, _vars, cur_speed_mph = col_data.pieces, col_data.v, col_data.col_d, col_data.s, col_data._vars, col_data.speed_mph
    use_openrct_vehicle_physics = bool(_vars.get('use_openrct_vehicle_physics', False))
    if verbose:
        print("Pieces:")
        for p in pieces:
            print("SEG", SEGMENTS[p[0]])
    assert col_data.blocks[-1][-1]['seg_name'] == SEGMENTS[pieces[-1][0]], f"{col_data.blocks[-1][-1]['seg_name']} vs {SEGMENTS[pieces[-1][0]]}"
    max_size = _normalize_bounds(max_size)
    #print("Getting next segment validities for", SEGMENTS[pieces[-1][0]])
    vars_copy = copy_vars(_vars)
    
    assert len(pieces) > 0 # starts with stations(?)
    init_cars(vars_copy, col_data)
        
    #pieces_tup = tuple(pieces)
    
    next_segment_validities = np.zeros(len(elmt_mapping)+1, dtype=int)
    elmt_ct = 0
    elmts = list(elmt_mapping.items())
    while elmt_ct < len(elmts):
        (seg_num, seg_flags), i = elmts[elmt_ct]
        elmt_ct += 1
        #for (seg_num, seg_flags), i in elmt_mapping.items():
        cur_p = col_data.cur_p
        points = dict(col_data.points)
        
        seg_name = SEGMENTS[seg_num]
        
        if (seg_num, seg_flags) in forbidden: #[pieces_tup]: #or seg_num in forbidden[1][pieces_tup]):
            #if verbose: print(f"Skipping {seg_name} since it was previously tried and did not work.")
            continue
        
        if "STATION" in seg_name:
            #if verbose: print(f"Skipping {seg_name} (station)")
            continue
        if seg_name == "ELEM_ON_RIDE_PHOTO" and any(SEGMENTS[segment[0]] == "ELEM_ON_RIDE_PHOTO" for segment in pieces):
            #if verbose: print(f"Skipping {seg_name} (more than one already present)")
            continue
        if constraint_dict != None and len(pieces) > 0 and pieces[-1] in constraint_dict and (seg_num, seg_flags) not in constraint_dict[pieces[-1]]:
            #if verbose: print(f"Skipping {seg_name} because it is not in the constraint dictionary for {SEGMENTS[pieces[-1][0]]}")
            continue
                
        track_def = TRACK_DEFINITIONS[seg_num]
        #if ending:
        #    if v.pt.z > 0 and track_def.vangle_end in [TRACK_SLOPE_UP_25, TRACK_SLOPE_UP_60, TRACK_SLOPE_UP_90]:
        #         if verbose: print("Skipping {seg_name} since we are ending and it is an up-angled piece.")
        #        continue
        #    elif v.pt.z < 0 and track_def.vangle_end in [TRACK_SLOPE_DOWN_25, TRACK_SLOPE_DOWN_60, TRACK_SLOPE_DOWN_90]:
        #        if verbose: print("Skipping {seg_name} since we are ending and it is a down-angled piece.")
        #        continue
        if track_def.vangle_end == TRACK_SLOPE_NONE and col_data.num_consecutive_flat_segments+1 >= max_flats:
            #if verbose: print(f"Skipping {seg_name}: >= {max_flats} flat segments.")
            continue

        #if reached_max_length and coords.rotation_begin == coords.rotation_end and (len(pieces) < max_track_segments or track_def.vangle_end not in [TRACK_SLOPE_DOWN_25, TRACK_SLOPE_DOWN_60, TRACK_SLOPE_DOWN_90]):
        #    if verbose: print(f"Skipping {seg_name} since we have reached max length and it is a straight piece.")
        #    continue
        
        if len(pieces) > 0:
            seg_name_prev = SEGMENTS[pieces[-1][0]]
            track_def_prev = TRACK_DEFINITIONS[pieces[-1][0]]
            #print(track_def_prev.vangle_end, track_def_prev.bank_end, "(", seg_name_prev, ")->", track_def.vangle_start, track_def.bank_start, "(", seg_name, ")")
            if (track_def.vangle_start, track_def.bank_start) != (track_def_prev.vangle_end, track_def_prev.bank_end):
                #if verbose: print(f"Skipping {seg_name} (angle/banking does not match)")
                continue

            next_starts_diagonal = False
            if seg_name in TRACK_DESCRIPTORS:
                next_starts_diagonal = TRACK_DESCRIPTORS[seg_name].starts_diagonal
            prev_ends_diagonal = (v.direction & (1<<2)) != 0
            if prev_ends_diagonal != next_starts_diagonal:
                #if verbose: print(f"Skipping {seg_name} (diagonal does not match)")
                continue
        
            if "S_BEND" in seg_name_prev or seg_name_prev == "ELEM_END_STATION":
                '''
                uint8_t startSlope = _previousTrackSlopeEnd;
                uint8_t endSlope = _currentTrackSlopeEnd;
                uint8_t startBank = _previousTrackBankEnd;
                uint8_t endBank = _currentTrackBankEnd;
                '''
                if track_def_prev.vangle_end != TRACK_SLOPE_NONE or track_def.vangle_start != TRACK_SLOPE_NONE:
                    #if verbose: print(f"Skipping {seg_name} (501)")
                    continue
                if track_def_prev.bank_end != TRACK_BANK_NONE or track_def.bank_start != TRACK_BANK_NONE:
                    #if verbose: print(f"Skipping {seg_name} (504)")
                    continue
            if "VERTICAL_LOOP" in seg_name_prev:
                if track_def_prev.bank_end != TRACK_BANK_NONE or track_def.bank_start != TRACK_BANK_NONE:
                    #if verbose: print(f"Skipping {seg_name} (508)")
                    continue
                if track_def_prev.vangle_end != TRACK_SLOPE_UP_25:
                    #if verbose: print(f"Skipping {seg_name} (511)")
                    continue
        
        # check if next block can fit.
        collided = False
        pts_to_reserve, _ = get_pts_to_reserve(seg_num, v)
                
        coords_ = []
        for map_loc, base_z, clearance_z, quarters, block_num, total_blocks, _ in pts_to_reserve:
            if check_point_collision(seg_name, max_size, col_d, s, map_loc, base_z, clearance_z, quarters, v.direction, block_num, total_blocks, start_v=start_v, verbose=verbose):
                collided = True
                break
            
            # did not collide -- add to points
            points[cur_p] = {
                'segment': (seg_num, seg_flags),
                'seg_name': seg_name,
                'seg_flags': seg_flags,
                'v': v,
                'pt': Point(map_loc.x, map_loc.y, base_z),
                'def': track_def
            }
            coords_.append(points[cur_p])
            cur_p += 1
        
        if collided:
            #print(i, 'd', seg_num, seg_flags, seg_name)
            continue
        
        # calculate final coordinate
        coords = TRACK_COORDINATES[seg_num]
        pt = v.pt + Point(coords.x//32, coords.y//32).Rotate(v.direction^2)
        pt.z = pt.z - coords.z_begin//8 + coords.z_end//8
        d = v.direction
        d &= 3
        d = (d + coords.rotation_end - coords.rotation_begin) & 3
        if coords.rotation_end & 4:
            d |= 4
        if not (d & 4):
            pt = pt + Point(-CoordsDirectionDelta[d].x//32, -CoordsDirectionDelta[d].y//32)   
        
        if check_point_collision(seg_name, max_size, col_d, s, pt, pt.z, pts_to_reserve[-1][2], pts_to_reserve[-1][3], d, 0, 1, start_v, verbose):
            continue
        
        #pt = v.pt + Point(32//32, 32//32).Rotate(v.direction^2)
        #d = v.direction
        #d &= 3
        #d = (d + coords.rotation_end - coords.rotation_begin) & 3
        #if coords.rotation_end & 4:
        #    d |= 4
        #if not (d & 4):
        #    pt2 = pt + Point(-CoordsDirectionDelta[d].x//32, -CoordsDirectionDelta[d].y//32)   
        
        #if check_point_collision(seg_name, max_size, col_d, s, pt2, pt2.z, pts_to_reserve[-1][2], pts_to_reserve[-1][3]):
        #    continue
        # check if final coordinate is outside of grid
        #if max_size is not None:
        #    x, y = pt.x, pt.y #-1000, pt.y-1000
        #    #print(x, y, max_size)
        #    if x < 0 or x+1 >= max_size[0] or y < 0 or y+1 >= max_size[1]:
        #        if verbose: print(f"Skipping {seg_name} (next piece would go outside of grid: {x, y})")
        #        continue
        
        
        # speed
        #assert not seg_flags & CHAIN_LIFT_FLAGS
        track_flags = TRACK_FLAGS[seg_num]
        special_track = seg_name in ["ELEM_WATER_SPLASH", "ELEM_LEFT_VERTICAL_LOOP", "ELEM_RIGHT_VERTICAL_LOOP"]
        cur_piece_up = ((track_flags & TRACK_ELEM_FLAG_UP) or (coords.z_begin < coords.z_end)) and not (seg_flags & CHAIN_LIFT_FLAGS)
        last_piece_up = (TRACK_FLAGS[pieces[-1][0]] & TRACK_ELEM_FLAG_UP) and not (pieces[-1][1] & CHAIN_LIFT_FLAGS)
        if special_track or cur_piece_up or last_piece_up:
            # need speed to clear these track pieces.
            if verbose: print("Checking speed for", SEGMENTS[pieces[-1][0]], " --> speed for", SEGMENTS[seg_num], seg_num, seg_flags)
            #if (((track_flags & TRACK_ELEM_FLAG_UP) or (coords.z_begin < coords.z_end) or (TRACK_FLAGS[pieces[-1][0]] & TRACK_ELEM_FLAG_UP and not (pieces[-1][1] & CHAIN_LIFT_FLAGS))) and not (seg_flags & CHAIN_LIFT_FLAGS):
            # check cache.
            #data = (pieces[-1], cur_speed_mph, (seg_num, seg_flags))
            data = (use_openrct_vehicle_physics, pieces[-1], _vars['cars'][0]['velocity']//10, cur_speed_mph, (seg_num, seg_flags))
            
            if data not in speed_cache:
                #print("Not in cache: ", pieces[-1], cur_speed_mph, (seg_num, seg_flags))
                if verbose: print("Not in cache: ", data)
                vars_copy2 = copy_vars(vars_copy)
                
                # add a compatible piece after the one under the analysis
                # to make sure the end of the car can traverse the current piece.
                new_v = Vector(pt, d)                
                # ending angle and banking will determine next piece...
                continuation = get_next_piece_to_flat(
                    coords,
                    track_def,
                    chain_lift_flat_continuation=chain_lift_flat_continuation,
                )[0]
                continuing_seg_num, continuing_seg_flags = SEGMENT_NUMS[continuation[0]], continuation[1]
                continuing_seg_name = SEGMENTS[continuing_seg_num]
                
                if verbose: print("Adding the continuing segment", SEGMENTS[continuing_seg_num], continuing_seg_flags, "to end")
                pts_to_reserve, _ = get_pts_to_reserve(continuing_seg_num, new_v)
                #assert len(pts_to_reserve) > 0
                coords_2 = []
                for map_loc, base_z, clearance_z, quarters, k, _, preview_flag in pts_to_reserve:
                    pt_to_reserve = (map_loc.x, map_loc.y)
                    # ignore collisions
                    points[cur_p] = {
                        'segment': (continuing_seg_num, continuing_seg_flags),
                        'seg_name': SEGMENTS[continuing_seg_num],
                        'seg_flags': continuing_seg_flags,
                        'v': new_v,
                        'pt': Point(pt_to_reserve[0], pt_to_reserve[1], base_z),
                        'def': TRACK_DEFINITIONS[continuing_seg_num],
                        'preview': preview_flag,
                    }
                    coords_2.append(points[cur_p])
                    cur_p += 1
                
                ct = 0
                while (not vars_copy2['cars'][-1]['next_segment']) or vars_copy2['cars'][-1]['SegName'] != continuing_seg_name:
                    #while not vars_copy2['cars'][-1]['next_segment']:
                    ct += 1
                    if ct > 2000:
                        print(f"{seg_name} taking a while...")
                        if ct > 20000:
                            collided = True
                            break
                    #assert ct <= 1000
                    
                    err = False
                    try:
                        block_attempt = col_data.blocks+[coords_]+[coords_2]
                        if verbose:
                            for ic, c in enumerate(block_attempt):
                                for ib, block in enumerate(c):
                                    print(ic, ib, block['seg_name'])
                        if get_bad_speeds_for_segment(points, vars_copy2, col_d, block_attempt, {}, verbose=False, at_end='stop', measurements=False):
                            break
                    except ValueError:
                        err = True
                    
                    # must check speed on car[0].
                    cur_seg_num, speed = vars_copy2['cars'][0]['cur_block'], vars_copy2['cars'][0]['velocity'] #???
                    #verboseprint("Speed:", speed, rct2speed_to_mph(verbose, speed))        
                    if err or (speed <= 0 and cur_seg_num > 0 and vars_copy2['status'] == STATUS_TRAVELLING):
                        #verboseprint("*** COLLISION: Velocity too low.")
                        collided = True
                        break
                #print(speed)
                _store_bounded_cache(
                    speed_cache,
                    data,
                    collided,
                    SPEED_CACHE_MAX_SIZE,
                )
            #else:
            #    print("*** already in cache:", data, speed_cache[data])
            collided = speed_cache[data]
        
        if collided:
            #if verbose: print(f"Skipping {seg_name} (speed is no good)")
            continue
        
        if verbose: print(f"*** VALID: {seg_name} {seg_flags}")
        # x[i] -> 1 if action valid else 0
        next_segment_validities[i] = 1
        
        # this was allowed, so disallow chain lift, if applicable.
        if prefer_no_chain_lift and not (seg_flags & CHAIN_LIFT_FLAGS) and (track_flags & TRACK_ELEM_FLAG_ALLOW_LIFT_HILL) and not (track_flags & TRACK_ELEM_FLAG_CURVE_ALLOWS_LIFT) and not (track_flags & TRACK_ELEM_FLAG_DOWN) and not (track_flags & TRACK_ELEM_FLAG_IS_STEEP_UP):
            (seg_num_, seg_flags_), i = elmts[elmt_ct]
            elmt_ct += 1
            #print(f"{seg_name} {seg_flags} was good, so we will skip {SEGMENTS[seg_num_]} with flags {seg_flags_}")
            # chain lift will remain at 0.
    return next_segment_validities

def get_collision_for_block_piece(block_piece, seg_num, seg_flags, col_data, verbose=False, skip_flat=False, limit_intensity=False, ignore_z=False, start_v=None):
    # if track_element is not None, then we are at the end of a full track piece.
    
    #if copy:
    #    col_data = col_data.copy()
    #col_data.err_msg = ""

    #verboseprint = print if verbose else lambda *a, **k: print(*a, **k) if any(isinstance(k, Iterable) and '***' in k for k in a) else ''
    verboseprint = print if verbose else lambda *a, **k: ''
    
    #col_data.pieces.append(block_piece) #segment)
        
    seg_name = SEGMENTS[seg_num]
    #verboseprint("\n", col_data.s, block_piece.associated_segments, SEGMENT_NUMS.get(seg_num, ""))
    #if verbose: print("Start analysis of partial piece", seg_name, col_data.s)
    #if verbose: print("full piece:", full_piece)
    if verbose:
        print("\n", col_data.s, "Start analysis of single block piece", seg_name, seg_num, seg_flags) #col_data.s)
        print("Associated segments:", block_piece.associated_segments)
    
    ####
    ## Flat pieces (not strictly collision)
    ####
    '''
    col_data.num_consecutive_flat_segments += 1
    if block_piece.vangle_end != TRACK_SLOPE_NONE:
        col_data.num_consecutive_flat_segments = 0
    
    if col_data.num_consecutive_flat_segments > 10 and 'STATION' not in seg_name and not skip_flat:
        col_data.collided = True
        col_data.err_msg = "*** COLLISION: More than 10 consec flat segments."
        verboseprint(col_data.err_msg)
        if stop_early:
            return col_data
    '''
    ####
    ## Find coordinates to reserve for this track piece
    ####
    
    copy_v = Vector(col_data.v)

    rot = Point(-block_piece.x//32, -block_piece.y//32).Rotate(copy_v.direction)
    rot.z = block_piece.z//8
    map_loc = copy_v.pt + rot
    if verbose: print("new pt", map_loc)
    #input()
    '''
    if max_size is not None and (map_loc.x < 0 or map_loc.x >= max_size[0] or map_loc.y < 0 or map_loc.y >= max_size[1]):
        col_data.collided = True
        col_data.err_msg = f"\n\n*** out of grid bounds"
        verboseprint(col_data.err_msg)
        if stop_early:
            #print("Collision reserving coordinates, returning early")
            return col_data #.set_collision(copy)
    '''
    base_z = floor2(map_loc.z, 1)
    temp_z = block_piece.temp_z
    if temp_z < 0:
        base_z += temp_z
    if base_z < 0 and not ignore_z: # or (max_size is not None and base_z >= max_size[2]):
        return None, True, f"\n\n*** out of grid bounds"
        #col_data.collided = True
        #col_data.err_msg = 
        #verboseprint(col_data.err_msg)
        #if stop_early:
        #    #print("Collision reserving coordinates, returning early")
        #    return col_data #.set_collision(copy)
    
    clearance_z = block_piece.clearanceZ + 3*8 # ***** 4*8 # keep multiplied by 8 so floorZ will work with fractional values
    clearance_z = floor2(clearance_z, 1)//8 + base_z
    quarters = block_piece.quarters.Rotate(copy_v.direction & 3)
    
    '''
    def check_point_collision(col_d, pt_to_reserve, s, v, base_z, clearance_z, quarters, seg_name):
        # check this point against any other points on the same (x, y) spot.
        for s_, _, seg_name_, _, _, base_z_, clearance_z_, quarters_, _ in col_d[pt_to_reserve]:
            if s_ == s-1:
                continue
            #if seg_name_ == "ELEM_BEGIN_STATION" and (start_v is not None and v.direction == start_v.direction) and next_piece.ending_piece:
            #    continue
            if base_z < clearance_z_ and clearance_z > base_z_:
                if quarters_.tileQuarter & quarters.tileQuarter:
                    return True
        return False
    '''
    ####
    ## Try to reserve the coordinates.
    ####
    
    coords = []
    #col_data.new_points = []
    pt_to_reserve = Point(map_loc.x, map_loc.y)
    #def check_point_collision2(col_d, pt_to_reserve, s, v, start_v, next_piece, base_z, clearance_z, quarters, seg_name, verbose):
    
    if check_point_collision2(col_data.col_d, pt_to_reserve, col_data.s, copy_v, start_v, False, base_z, clearance_z, quarters, seg_name, verbose):
        data_s = tabulate([[col_data.s, '', seg_name, '', col_data.v, base_z, clearance_z, quarters, block_piece.block_index], *col_data.col_d[pt_to_reserve]])
        return None, True, f"\n\n*** COLLISION at block {block_piece.block_index} for position {pt_to_reserve}\n{data_s}"
        #verboseprint(col_data.err_msg)
        #if stop_early:
        #    #print("Collision reserving coordinates, returning early")
        #    return col_data #.set_collision(copy)
    
    #seg_num, seg_flags = segment
    #coords_t = TRACK_COORDINATES[seg_num]
    track_def = TRACK_DEFINITIONS[seg_num]
    #seg_flags = 0 # TODO
    
    #reserved.add(pt_to_reserve)
    #col_data.col_d[pt_to_reserve].append((col_data.s, '', seg_name, '', copy_v, base_z, clearance_z, quarters, 0))
    #col_data.points[col_data.cur_p] = {
    new_point = {
        'segment': (seg_num, seg_flags),
        'seg_name': seg_name,
        'seg_flags': seg_flags,
        'v': copy_v,
        'pt': Point(pt_to_reserve.x, pt_to_reserve.y, base_z),
        'def': track_def,
        'preview': 0, #TODO preview_flag,
        'full_piece': False,
        'block_piece_index': BLOCK_PIECE_TO_INDEX[block_piece.to_tuple()],
    }
    #coords.append(new_point) #col_data.points[col_data.cur_p])
    #col_data.new_points.append((col_data.cur_p, col_data.points[col_data.cur_p]))
    #print("Setting", cur_p)
    #col_data.cur_p += 1
    
    #copy_v.pt = pt_to_reserve
    '''
    #orig_pt = Point.from_Point(v.pt)
    delta = Point(coords.x//32, coords.y//32).Rotate(v.direction^2)
    v.pt = v.pt + delta
    v.pt.z = v.pt.z - coords.z_begin//8 + coords.z_end//8
    
    v.direction &= 3
    v.direction = (v.direction + coords.rotation_end - coords.rotation_begin) & 3
    if coords.rotation_end & 4:
        v.direction |= 4
    
    #verboseprint(f"Orig: {orig_pt} and new: {v.pt}, direction: {v.direction}")
    '''
    #if not full_piece:
    verboseprint("End analysis of partial piece", seg_name, col_data.s)
    
    return new_point, False, ""

def _get_coordinate_speed_preview(col_data, seg_num, pts_to_reserve, pt, d, chain_lift_flat_continuation):
    # Only speed-cache misses need temporary point dictionaries and a continuation.
    cur_p = col_data.cur_p
    points = dict(col_data.points)
    seg_name = SEGMENTS[seg_num]
    track_def = TRACK_DEFINITIONS[seg_num]
    coords_ = []
    for map_loc, base_z, clearance_z, quarters, block_num, total_blocks, _ in pts_to_reserve:
        points[cur_p] = {
            'segment': (seg_num, 0),
            'seg_name': seg_name,
            'seg_flags': 0,
            'v': col_data.v,
            'pt': Point(map_loc.x, map_loc.y, base_z),
            'def': track_def
        }
        coords_.append(points[cur_p])
        cur_p += 1

    new_v = Vector(pt, d)
    continuation = get_next_piece_to_flat(
        TRACK_COORDINATES[seg_num],
        track_def,
        chain_lift_flat_continuation=chain_lift_flat_continuation,
    )[0]
    continuing_seg_num, continuing_seg_flags = SEGMENT_NUMS[continuation[0]], continuation[1]
    continuing_seg_name = SEGMENTS[continuing_seg_num]
    pts_to_reserve, _ = get_pts_to_reserve(continuing_seg_num, new_v)
    coords_2 = []
    for map_loc, base_z, clearance_z, quarters, k, _, preview_flag in pts_to_reserve:
        points[cur_p] = {
            'segment': (continuing_seg_num, continuing_seg_flags),
            'seg_name': continuing_seg_name,
            'seg_flags': continuing_seg_flags,
            'v': new_v,
            'pt': Point(map_loc.x, map_loc.y, base_z),
            'def': TRACK_DEFINITIONS[continuing_seg_num],
            'preview': preview_flag,
        }
        coords_2.append(points[cur_p])
        cur_p += 1
    assert len(coords_2) > 0
    block_attempt = col_data.blocks + [coords_] + [coords_2]
    return points, coords_, block_attempt, continuing_seg_name

def get_next_coordinate_validities(partial_block_piece_sequence, last_piece_tup, pieces, col_data_of_last_full_piece, verbose=True, max_size=None, forbidden=[], max_flats=math.inf, start_v=None, ignore_z=False, chain_lifts=None, chain_lift_flat_continuation=False, validate_speed_preview_transitions=False):
    v, col_d, s, _vars, cur_speed_mph = col_data_of_last_full_piece.v, col_data_of_last_full_piece.col_d, col_data_of_last_full_piece.s, col_data_of_last_full_piece._vars, col_data_of_last_full_piece.speed_mph
    use_openrct_vehicle_physics = bool(_vars.get('use_openrct_vehicle_physics', False))
    
    max_size = _normalize_bounds(max_size)
    vars_copy = None
    
    #assert len(pieces) > 0 # starts with stations(?)
    
    seg_num_prev, seg_flags_prev = 0, 0
    if len(pieces) > 0:
        seg_num_prev = pieces[-1][0]
        seg_name_prev = SEGMENTS[seg_num_prev]
        seg_flags_prev = pieces[-1][1]
        track_def_prev = TRACK_DEFINITIONS[seg_num_prev]
        prev_ends_diagonal = (v.direction & (1<<2)) != 0
    
    #if verbose:
    if verbose: print("\nGetting coordinate validities...\n")
    
    next_coordinate_validities = np.zeros(len(BLOCK_PIECES)+1, dtype=bool)
        
    if len(partial_block_piece_sequence) > 0:
        next_pieces = NEXT_PIECES_FOR_SEQUENCE[partial_block_piece_sequence]
    else:
        next_pieces = BLOCK_PIECE_CONSTRAINTS[last_piece_tup]
        chain_lifts = np.zeros(len(BLOCK_PIECES)+1, dtype=bool)
    
    assert len(next_pieces) > 0, f"no next pieces for partial sequence: {partial_block_piece_sequence}, {last_piece_tup}"
    for next_piece in next_pieces:
        next_piece_tuple = next_piece.to_tuple()
        seg_names = [name for num, name in next_piece.associated_segments]
        if verbose: print("\tPossible:", seg_names, next_piece)
        if all(name == "ELEM_ON_RIDE_PHOTO" for name in seg_names) and any(SEGMENTS[segment[0]] == "ELEM_ON_RIDE_PHOTO" for segment in pieces):
            if verbose: print("Bad: photo")
            continue
        if all("STATION" in name for name in seg_names):
            if verbose: print("Bad: all station")
            continue
        
        if next_piece in forbidden:
            #all_forbidden = True
            #for num, _ in next_piece.associated_segments:
            #    if num not in forbidden:
            #        all_forbidden = False
            #        break
            #if all_forbidden:
            if verbose: print("Bad: forbidden")
            continue
        
        if not next_piece.ending_piece:
            rot = Point(-next_piece.x//32, -next_piece.y//32).Rotate(v.direction)
            rot.z = next_piece.z//8
            map_loc = v.pt + rot
            if _point_out_of_bounds(max_size, map_loc.x, map_loc.y, map_loc.z, ignore_z=True):
                if verbose: print("Bad: out of grid x,y", max_size, map_loc)
                continue
            
            base_z = floor2(map_loc.z, 1)
            if next_piece.temp_z < 0:
                base_z += next_piece.temp_z
            #if base_z < 0 or (max_size is not None and base_z >= max_size[2]):
            if (base_z < 0 and not ignore_z) or _point_out_of_bounds(max_size, map_loc.x, map_loc.y, base_z, ignore_z=ignore_z):
                if verbose: print("Bad: out of grid z")
                continue
        else:
            map_loc = Point(v.pt)
            base_z = floor2(map_loc.z, 1)
        
        clearance_z = next_piece.clearanceZ + 3*8 # ***** 4*8 # keep multiplied by 8 so floorZ will work with fractional values
        clearance_z = floor2(clearance_z, 1)//8 + base_z
        quarters = next_piece.quarters.Rotate(v.direction & 3)
        
        if not next_piece.ending_piece:
            pt_to_reserve = (map_loc.x, map_loc.y)
            for seg_num, seg_name in next_piece.associated_segments:
                if verbose: print("\t\tChecking", seg_num, seg_name, "(middle piece)")
                if check_point_collision2(col_d, pt_to_reserve, s, v, start_v, next_piece, base_z, clearance_z, quarters, seg_name, verbose):
                    if verbose: print("Bad: point collision 1")
                    continue
                
                next_coordinate_validities[BLOCK_PIECE_TO_INDEX[next_piece_tuple]] = 1
                if verbose: print("OK!")
                break            
        else:
            for seg_num, seg_name in next_piece.associated_segments:
                if verbose: print("\t\tChecking", seg_num, seg_name, "(ending piece)")
                coords = TRACK_COORDINATES[seg_num]
                track_def = TRACK_DEFINITIONS[seg_num]
                if len(pieces) > 0:
                    seg_name_prev = SEGMENTS[pieces[-1][0]]
                    track_def_prev = TRACK_DEFINITIONS[pieces[-1][0]]
                    if (track_def.vangle_start, track_def.bank_start) != (track_def_prev.vangle_end, track_def_prev.bank_end):
                        if verbose: print("Bad: angle/banking does not match")
                        continue

                    next_starts_diagonal = False
                    if seg_name in TRACK_DESCRIPTORS:
                        next_starts_diagonal = TRACK_DESCRIPTORS[seg_name].starts_diagonal
                    prev_ends_diagonal = (v.direction & (1<<2)) != 0
                    if prev_ends_diagonal != next_starts_diagonal:
                        if verbose: print("Bad: diagonal does not match")
                        continue

                    if "S_BEND" in seg_name_prev or seg_name_prev == "ELEM_END_STATION":
                        if track_def_prev.vangle_end != TRACK_SLOPE_NONE or track_def.vangle_start != TRACK_SLOPE_NONE:
                            if verbose: print("Bad: S-bend/station slope transition")
                            continue
                        if track_def_prev.bank_end != TRACK_BANK_NONE or track_def.bank_start != TRACK_BANK_NONE:
                            if verbose: print("Bad: S-bend/station bank transition")
                            continue
                    if "VERTICAL_LOOP" in seg_name_prev:
                        if track_def_prev.bank_end != TRACK_BANK_NONE or track_def.bank_start != TRACK_BANK_NONE:
                            if verbose: print("Bad: vertical loop bank transition")
                            continue
                        if track_def_prev.vangle_end != TRACK_SLOPE_UP_25:
                            if verbose: print("Bad: vertical loop slope transition")
                            continue
                
                # check if next block can fit.
                collided = False
                pts_to_reserve, _ = get_pts_to_reserve(seg_num, v)
                
                seg_flags = 0
                for map_loc, base_z, clearance_z, quarters, block_num, total_blocks, _ in pts_to_reserve:
                    if check_point_collision(seg_name, max_size, col_data_of_last_full_piece.col_d, col_data_of_last_full_piece.s, map_loc, base_z, clearance_z, quarters, col_data_of_last_full_piece.v.direction, block_num, total_blocks, start_v, verbose=verbose, ignore_z=ignore_z):
                        collided = True
                        break
                    
                if collided:
                    #print(i, 'd', seg_num, seg_flags, seg_name)
                    continue
                
                # calculate final coordinate
                pt = col_data_of_last_full_piece.v.pt + Point(coords.x//32, coords.y//32).Rotate(col_data_of_last_full_piece.v.direction^2)
                pt.z = pt.z - coords.z_begin//8 + coords.z_end//8
                d = col_data_of_last_full_piece.v.direction
                d &= 3
                d = (d + coords.rotation_end - coords.rotation_begin) & 3
                if coords.rotation_end & 4:
                    d |= 4
                if not (d & 4):
                    pt = pt + Point(-CoordsDirectionDelta[d].x//32, -CoordsDirectionDelta[d].y//32)   
                
                if check_point_collision(seg_name, max_size, col_data_of_last_full_piece.col_d, col_data_of_last_full_piece.s, pt, pt.z, pts_to_reserve[-1][2], pts_to_reserve[-1][3], d, 0, 1, start_v, verbose=verbose, ignore_z=ignore_z):
                    continue
                '''
                if check_point_collision(col_d, pt_to_reserve, s, v, start_v, next_piece, base_z, clearance_z, quarters, seg_name):
                    print("Bad: point collision 2")
                    continue
                '''
                # speed
                collided = False
                points = None
                track_flags = TRACK_FLAGS[seg_num]
                special_track = seg_name in ["ELEM_WATER_SPLASH", "ELEM_LEFT_VERTICAL_LOOP", "ELEM_RIGHT_VERTICAL_LOOP"]
                cur_piece_up = (track_flags & TRACK_ELEM_FLAG_UP) or (coords.z_begin < coords.z_end) #and not (seg_flags & CHAIN_LIFT_FLAGS)
                
                # 87, 88 = ELEM_LEFT_HALF_BANKED_HELIX_UP_SMALL, ELEM_RIGHT_HALF_BANKED_HELIX_UP_SMALL
                last_piece_up = len(pieces) > 0 and ((TRACK_FLAGS[seg_num_prev] & TRACK_ELEM_FLAG_UP) or seg_num in [87, 88, 91, 92]) and not (seg_flags_prev & CHAIN_LIFT_FLAGS)
                # TODO: verify first condition
                if verbose and len(pieces) > 0:
                    print("Speed conditions:", chain_lifts[BLOCK_PIECE_TO_INDEX[next_piece_tuple]], special_track, cur_piece_up, last_piece_up)
                    print("LPU", len(pieces) > 0, TRACK_FLAGS[seg_num_prev] & TRACK_ELEM_FLAG_UP, not (seg_flags_prev & CHAIN_LIFT_FLAGS))
                    print("Checking speed for", SEGMENTS[pieces[-1][0]], "-->", SEGMENTS[seg_num], seg_num, seg_flags)
                    print(_vars['cars'][0]['velocity']//100, _vars['cars'][0]['acceleration']//100, _vars['cars'][0]['remaining_distance']//100)
                    print(_vars['cars'][0])
                if not chain_lifts[BLOCK_PIECE_TO_INDEX[next_piece_tuple]] and (special_track or cur_piece_up or last_piece_up):
                    #if (((track_flags & TRACK_ELEM_FLAG_UP) or (coords.z_begin < coords.z_end) or (TRACK_FLAGS[pieces[-1][0]] & TRACK_ELEM_FLAG_UP and not (pieces[-1][1] & CHAIN_LIFT_FLAGS))) and not (seg_flags & CHAIN_LIFT_FLAGS):
                    # check cache.
                    #data = (pieces[-1], cur_speed_mph, (seg_num, seg_flags))
                    if verbose: print("Speed conditions satisfied")
                    seg_flags = 0
                    data = (use_openrct_vehicle_physics, pieces[-1], _vars['cars'][0]['velocity']//10, _vars['cars'][0]['acceleration']//10, _vars['cars'][0]['remaining_distance']//10, cur_speed_mph, (seg_num, seg_flags))
                    if data not in speed_cache:
                        #print("Not in cache: ", pieces[-1], cur_speed_mph, (seg_num, seg_flags))
                        if verbose: print("Not in cache: ", data)
                        points, coords_, block_attempt, continuing_seg_name = _get_coordinate_speed_preview(
                            col_data_of_last_full_piece, seg_num, pts_to_reserve, pt, d,
                            chain_lift_flat_continuation,
                        )
                        if vars_copy is None:
                            vars_copy = copy_vars(_vars)
                            init_cars(vars_copy, col_data_of_last_full_piece)
                        vars_copy2 = copy_vars(vars_copy)
                        
                        if verbose: print("Checking speed for", SEGMENTS[pieces[-1][0]], "-->", SEGMENTS[seg_num], "-->", continuing_seg_name, seg_num, seg_flags)
                        if validate_speed_preview_transitions and not _blocks_have_compatible_angle_bank_transitions(block_attempt, verbose=verbose):
                            collided = True
                            _store_bounded_cache(
                                speed_cache,
                                data,
                                collided,
                                SPEED_CACHE_MAX_SIZE,
                            )
                            if verbose:
                                print("Bad: speed-check block attempt has invalid transition")
                            continue
                        ct = 0
                        while (not vars_copy2['cars'][-1]['next_segment']) or vars_copy2['cars'][-1]['SegName'] != continuing_seg_name:
                            if verbose: print('.', end='')
                            ct += 1
                            if ct > 2000:
                                print(f"{seg_name} taking a while...")
                                if ct > 20000:
                                    collided = True
                                    break
                            #assert ct <= 1000
                        
                            err = False
                            try:
                                if get_bad_speeds_for_segment(points, vars_copy2, col_data_of_last_full_piece.col_d, block_attempt, {}, verbose=verbose, at_end='stop', measurements=False):
                                    break
                            except ValueError:
                                err = True
                
                            # must check speed on car[0].
                            cur_seg_num, speed = vars_copy2['cars'][0]['cur_block'], vars_copy2['cars'][0]['velocity'] #???
                            #verboseprint("Speed:", speed, rct2speed_to_mph(verbose, speed))        
                            if err or (speed <= 0 and cur_seg_num > 0 and vars_copy2['status'] == STATUS_TRAVELLING):
                                #verboseprint("*** COLLISION: Velocity too low.")
                                collided = True
                                break
                        #print(speed)
                        _store_bounded_cache(
                            speed_cache,
                            data,
                            collided,
                            SPEED_CACHE_MAX_SIZE,
                        )
                        if verbose:
                            print("Added to cache:", collided)# (collided, vars_copy2, vars_copy))
                            print("Original cars:", [(car['next_segment'], car['SegName'], car['velocity']) for car in vars_copy['cars']])
                            print("Result cars:", [(car['next_segment'], car['SegName'], car['velocity']) for car in vars_copy2['cars']])
                    else:
                        if verbose: print("*** already in cache:", data, speed_cache[data])
                    collided = speed_cache[data]
                
                if collided:
                    #if verbose: print(f"Skipping {seg_name} (speed is no good)")
                    can_have_chain_lift = (track_flags & TRACK_ELEM_FLAG_ALLOW_LIFT_HILL) and not (track_flags & TRACK_ELEM_FLAG_CURVE_ALLOWS_LIFT) and not (track_flags & TRACK_ELEM_FLAG_DOWN) and not (track_flags & TRACK_ELEM_FLAG_IS_STEEP_UP)
                    if not can_have_chain_lift:
                        if verbose: print("Bad: speed and can't have chain lift")
                        continue
                    
                    # try again, with a chain lift this time.
                    collided = False
                    seg_flags = CHAIN_LIFT_FLAGS
                    data = (use_openrct_vehicle_physics, pieces[-1], _vars['cars'][0]['velocity']//10, _vars['cars'][0]['acceleration']//10, _vars['cars'][0]['remaining_distance']//10, cur_speed_mph, (seg_num, seg_flags))
                    if data not in speed_cache:
                        #print("Not in cache: ", pieces[-1], cur_speed_mph, (seg_num, seg_flags))
                        if verbose: print("Not in cache: ", data)
                        # A cached unpowered failure may be followed by a chain-lift
                        # cache miss, so build the preview here as well when needed.
                        if points is None:
                            points, coords_, block_attempt, continuing_seg_name = _get_coordinate_speed_preview(
                                col_data_of_last_full_piece, seg_num, pts_to_reserve, pt, d,
                                chain_lift_flat_continuation,
                            )
                        for preview_point in coords_:
                            preview_point['seg_flags'] = seg_flags
                        if vars_copy is None:
                            vars_copy = copy_vars(_vars)
                            init_cars(vars_copy, col_data_of_last_full_piece)
                        vars_copy2 = copy_vars(vars_copy)
                        if verbose: print("Checking speed for", SEGMENTS[pieces[-1][0]], "-->", SEGMENTS[seg_num], "-->", continuing_seg_name, seg_num, seg_flags)
                        if validate_speed_preview_transitions and not _blocks_have_compatible_angle_bank_transitions(block_attempt, verbose=verbose):
                            collided = True
                            _store_bounded_cache(
                                speed_cache,
                                data,
                                collided,
                                SPEED_CACHE_MAX_SIZE,
                            )
                            if verbose:
                                print("Bad: chain-lift speed-check block attempt has invalid transition")
                            continue
                        ct = 0
                        while (not vars_copy2['cars'][-1]['next_segment']) or vars_copy2['cars'][-1]['SegName'] != continuing_seg_name:
                            ct += 1
                            if ct > 2000:
                                print(f"{seg_name} taking a while...")
                                if ct > 20000:
                                    collided = True
                                    break
                            #assert ct <= 1000
                        
                            err = False
                            try:
                                if get_bad_speeds_for_segment(points, vars_copy2, col_data_of_last_full_piece.col_d, block_attempt, {}, verbose=False, at_end='stop', measurements=False):
                                    break
                            except ValueError:
                                err = True
                
                            # must check speed on car[0].
                            cur_seg_num, speed = vars_copy2['cars'][0]['cur_block'], vars_copy2['cars'][0]['velocity'] #???
                            #verboseprint("Speed:", speed, rct2speed_to_mph(verbose, speed))        
                            if err or (speed <= 0 and cur_seg_num > 0 and vars_copy2['status'] == STATUS_TRAVELLING):
                                #verboseprint("*** COLLISION: Velocity too low.")
                                collided = True
                                break
                        #print(speed)
                        _store_bounded_cache(
                            speed_cache,
                            data,
                            collided,
                            SPEED_CACHE_MAX_SIZE,
                        )
                        if verbose: print("Added to cache:", collided, vars_copy2, vars_copy)
                    else:
                        if verbose: print("*** already in cache:", data, speed_cache[data])
                    collided = speed_cache[data]
                    
                    if not collided:
                        if verbose: print("OK with chain lift")
                        chain_lifts[BLOCK_PIECE_TO_INDEX[next_piece_tuple]] = True
                    else:
                        if verbose: print("Still bad even with chain lift")
                        #input()
                        continue
        
                next_coordinate_validities[BLOCK_PIECE_TO_INDEX[next_piece_tuple]] = 1
                if verbose: print("OK!")
                break
            
        if next_piece.starting_piece and next_coordinate_validities[BLOCK_PIECE_TO_INDEX[next_piece_tuple]]:
            # verify that at least one of the compatible last piece(s) of the block can be placed.
            compatible_ending_pieces = next_piece.compatible_ending_pieces
            found_compatible_ending_piece = False
            for ending_piece in compatible_ending_pieces:
                # check that the points can be reserved.
                for seg_num, seg_name in ending_piece.associated_segments:
                    #if verbose: print("\t\tChecking", seg_num, seg_name, "(ending piece)")
                    #cur_p = col_data_of_last_full_piece.cur_p
                    #points = dict(col_data_of_last_full_piece.points)
                
                    coords = TRACK_COORDINATES[seg_num]
                    track_def = TRACK_DEFINITIONS[seg_num]
                    if len(pieces) > 0:
                        track_def_prev = TRACK_DEFINITIONS[pieces[-1][0]]
                        if (track_def.vangle_start, track_def.bank_start) != (track_def_prev.vangle_end, track_def_prev.bank_end):
                            continue
                
                    # check if next block can fit.
                    collided = False
                    pts_to_reserve, _ = get_pts_to_reserve(seg_num, v)
                    for map_loc, base_z, clearance_z, quarters, block_num, total_blocks, _ in pts_to_reserve:
                        if check_point_collision(seg_name, max_size, col_data_of_last_full_piece.col_d, col_data_of_last_full_piece.s, map_loc, base_z, clearance_z, quarters, col_data_of_last_full_piece.v.direction, block_num, total_blocks, start_v, verbose=verbose, ignore_z=ignore_z):
                            collided = True
                            break
                    if collided:
                        continue
                    
                    # calculate final coordinate
                    pt = col_data_of_last_full_piece.v.pt + Point(coords.x//32, coords.y//32).Rotate(col_data_of_last_full_piece.v.direction^2)
                    pt.z = pt.z - coords.z_begin//8 + coords.z_end//8
                    d = col_data_of_last_full_piece.v.direction
                    d &= 3
                    d = (d + coords.rotation_end - coords.rotation_begin) & 3
                    if coords.rotation_end & 4:
                        d |= 4
                    if not (d & 4):
                        pt = pt + Point(-CoordsDirectionDelta[d].x//32, -CoordsDirectionDelta[d].y//32)   
                
                    if check_point_collision(seg_name, max_size, col_data_of_last_full_piece.col_d, col_data_of_last_full_piece.s, pt, pt.z, pts_to_reserve[-1][2], pts_to_reserve[-1][3], d, 0, 1, start_v, verbose=verbose, ignore_z=ignore_z):
                        continue
                    
                    found_compatible_ending_piece = True
                    break
                if found_compatible_ending_piece:
                    break
            if not found_compatible_ending_piece:
                next_coordinate_validities[BLOCK_PIECE_TO_INDEX[next_piece_tuple]] = 0
        
    if verbose: print("Done coordinate validities.")
    return next_coordinate_validities, chain_lifts

clamp = lambda x, l, u: max(l, min(u, x))
clamp_int16 = lambda x: clamp(x, -32768, 32767)
clamp_int32 = lambda x: clamp(x, -2147483648, 2147483647)

VEHICLE_INFO_CACHE = {}

def c_div(a: int, b: int) -> int:
    assert b != 0
    if b > 0:
        if a >= 0:
            return a // b
        return -((-a) // b)
    if a >= 0:
        return -(a // (-b))
    return (-a) // (-b)

def c_div_pos(a: int, b: int) -> int:
    assert b > 0
    if a >= 0:
        return a // b
    return -((-a) // b)

def u16(x: int) -> int:
    """Match C++ uint16_t cast."""
    return x & 0xFFFF

def i16(x: int) -> int:
    """Match C++ int16_t cast."""
    x &= 0xFFFF
    return x - 0x10000 if x & 0x8000 else x

def get_bad_speeds_for_segment(points, vars, col_d, blocks, speeds_dict, verbose=False, at_end='loop', measurements=True, motion_trace=None):
    # Note: Updates vars.
    #verboseprint = print if verbose else lambda *a, **k: print(*a, **k) if any(isinstance(k, Iterable) and '***' in k for k in a) else ''
    verboseprint = print if verbose else lambda *a, **k: ''
    use_openrct_vehicle_physics = bool(vars.get('use_openrct_vehicle_physics', False))
    
    
    # Notes
    #
    
    def GetAccelerationDecrease2(velocity, totalMass):
        accelerationDecrease2 = velocity >> 8;
        accelerationDecrease2 *= accelerationDecrease2;
        if velocity < 0:
            accelerationDecrease2 = -accelerationDecrease2;
        accelerationDecrease2 >>= 4;
        if totalMass != 0:
            return c_div_pos(accelerationDecrease2, totalMass) #int(accelerationDecrease2 // totalMass)
        return accelerationDecrease2
    
    def UpdateTrackMotionForwardsGetNewTrack(car, vars):
        # accessed: car['cur_block'], car['TrackType'], len(blocks), blocks[car['cur_block']+1][0]['segment'], ...
        # modified: car['cur_block'], car['looping'], car['next_segment']
        #TileElement* tileElement = map_get_track_element_at_of_type_seq(TrackLocation, trackType, 0);

        #int32_t curZ, direction;
        #CoordsXYE xyElement = { TrackLocation, tileElement };
        #if (!track_block_get_next(&xyElement, &xyElement, &curZ, &direction))
        #{
        #    return false;
        #}
        #tileElement = xyElement.element;
        
        #if car['seg_num']+1 >= len(points):
        #print(car['cur_block']+1, len(blocks))
        if car['cur_block']+1 >= len(blocks):
            if at_end == 'loop':
                #car['seg_num'] = 0
                car['cur_block'] = 0
                car['looping'] = True
                car['next_segment'] = True
                return False
            elif at_end == 'stop':
                #print("should stop here, reached end of segment")
                #return False
                car['next_segment'] = True
                return False
            else:
                raise Exception("bad arg for at_end:", at_end)
            
        #location = points[car['seg_num']+1] # { xyElement, curZ, static_cast<Direction>(direction) };
        #track_def2 = TRACK_DEFINITIONS[points[car['seg_num']+1]['segment'][0]]
        

        #track_def = TRACK_DEFINITIONS[car['TrackType']]
        cur_block = blocks[car['cur_block']]
        cur_block_seg_num = cur_block[0]['segment'][0]
        track_def = TRACK_DEFINITIONS[cur_block_seg_num]
        next_block = blocks[car['cur_block']+1]
        next_block_seg_num = next_block[0]['segment'][0]
        track_def2 = TRACK_DEFINITIONS[next_block_seg_num]

        error_msg = f"Angles ({track_def.vangle_end}, {track_def2.vangle_start}) and/or banks ({track_def.bank_end, track_def2.bank_start}) did not match for segments {SEGMENTS[cur_block_seg_num]} {SEGMENTS[next_block_seg_num]}."
        
        #n1 = SEGMENTS[blocks[car['cur_block']+1][0]['segment'][0]]
        #n2 = SEGMENTS[next_block['segment'][0]]
        #if n1 != n2:
        #    print(n1, n2)
        #    input("N")

        #c1 = SEGMENTS[blocks[car['cur_block']][0]['segment'][0]]
        #c2 = SEGMENTS[car['TrackType']]
        #if c1 != c2:
        #    print(c1, c2)
        #    input("C")
        
        assert (track_def2.vangle_start, track_def2.bank_start) == (track_def.vangle_end, track_def.bank_end), error_msg
        #f"angles/banks did not match: {SEGMENTS[blocks[car['cur_block']][0]['segment'][0]]} {track_def.vangle_end},{track_def.bank_end}, --> {SEGMENTS[blocks[car['cur_block']+1][0]['segment'][0]]}  {track_def2.vangle_start},{track_def2.bank_start}"
                
        #curZ, direction = None, None
        #xyElement = (v.pt, tileElement)
        #if (!track_block_get_next(&xyElement, &xyElement, &curZ, &direction)):
        #    return false;

        #tileElement = xyElement.element; # NEXT element...
        #location = Point(xyElement.x, xyElement.z, curZ, direction)
        #car['seg_num'] += 1
        car['cur_block'] += 1
        car['TrackLocation'] = blocks[car['cur_block']][0] #points[car['seg_num']]
        # TrackLocation = location
        car['TrackDirection'] = blocks[car['cur_block']][0]['v'].direction #points[car['seg_num']]['v'].direction
        car['TrackType'] = blocks[car['cur_block']][0]['segment'][0] # points[car['seg_num']]['segment'][0]
        car['SegName'] = blocks[car['cur_block']][0]['seg_name'] # points[...]
        #print("Changing to block", car['cur_block'], "name", car['SegName'])
        car['SegFlags'] = blocks[car['cur_block']][0]['seg_flags'] # points[...]

        # for surface proximity check
        if car['TrackLocation']['pt'].z < vars['min_z']:
            vars['min_z'] = car['TrackLocation']['pt'].z
                
        # loc_6DB500
        if VEHICLE_UPDATE_FLAG_ON_LIFT_HILL in car['update_flags']:
            car['update_flags'].remove(VEHICLE_UPDATE_FLAG_ON_LIFT_HILL)
        if car['SegFlags'] & CHAIN_LIFT_FLAGS:
            car['update_flags'].append(VEHICLE_UPDATE_FLAG_ON_LIFT_HILL)
            #verboseprint("Setting lift hill")
        
        if "BRAKES" in car['SegName']: # points[car['seg_num']]['seg_name']:
            car['brake_speed'] = car['SegFlags']
            verboseprint("brakes:", car['SegFlags'], car['brake_speed'])

        return True;
    
    def UpdateTrackMotionForwards(car, vars):
        # accessed: 
        # modified: 
        #print(car)
        #print(vars)
        #input()
        #x=False
        ct = 0
        vehicle_info_lists = TrackVehicleInfoListDefault
        subposition_distances = SubpositionTranslationDistances
        acceleration_from_pitch = AccelerationFromPitch
        min_remaining_distance = 0x368A
        lead_car = vars['cars'][0]
        cur_position = vars['_vehicleCurPosition']
        while True:
            ct += 1
            assert ct <= 1000
            if car['SegName'] == "ELEM_BRAKES": # points[car['seg_num']]['seg_name']
                brakeSpeed = car['brake_speed'] << 16;
                verboseprint("brake speed:", brakeSpeed, "and velF64:", vars['_vehicleVelocityF64E08'])
                if brakeSpeed < vars['_vehicleVelocityF64E08']:
                    car['acceleration'] = -vars['_vehicleVelocityF64E08'] * 16;
                    verboseprint("Changing car acc (brake speed)", rct2speed_to_mph(verbose, car['acceleration']))

            newTrackProgress = car['track_progress'] + 1;
                        
            trackType = car['TrackType'] #points[car['seg_num']]['segment'][0]
            direction = car['TrackDirection'] #points[car['seg_num']]['v'].direction
            
            #trackTotalProgress = vehicle_get_move_info_size(TrackSubposition, GetTrackType(), GetTrackDirection());
            #typeAndDirection = (type << 2) | (direction & 3);
            #gTrackVehicleInfo[static_cast<uint8_t>(trackSubposition)][typeAndDirection]->size;
            
            vehicle_info = vehicle_info_lists[(trackType << 2) | (direction & 3)]
            trackTotalProgress = len(vehicle_info)
            #print(f"progress: {newTrackProgress} of {trackTotalProgress}")
            if newTrackProgress >= trackTotalProgress:
                #print(" "*10, "next track?")
                if at_end == 'loop' and 'looping' in car and car['looping']:
                    return
                if not UpdateTrackMotionForwardsGetNewTrack(car, vars):
                    if car['next_segment']:
                        #print("at end of this segment")
                        return
                    vars['_vehicleMotionTrackFlags'] |= VEHICLE_UPDATE_MOTION_TRACK_FLAG_5;
                    vars['_vehicleVelocityF64E0C'] -= car['remaining_distance'] + 1;
                    car['remaining_distance'] = -1;
                    print("utmfGNT was false")
                    assert False
                    return False
                newTrackProgress = 0;
                trackType = car['TrackType'] #points[car['seg_num']]['segment'][0]
                direction = car['TrackDirection'] #points[car['seg_num']]['v'].direction
                vehicle_info = vehicle_info_lists[(trackType << 2) | (direction & 3)]

            car['track_progress'] = newTrackProgress;
            if measurements and motion_trace is not None and car is lead_car:
                motion_trace.append((vars['elapsed_ticks'], car['cur_block'], newTrackProgress))

            #def vehicle_get_move_info(type_, direction, offset):
            #    typeAndDirection = (type_ << 2) | (direction & 3)
            #    return TrackVehicleInfoListDefault[typeAndDirection][offset];

            # loc_6DB706
            #print(SEGMENTS[blocks[car['cur_block']-1][0]['segment'][0]], "-->", SEGMENTS[blocks[car['cur_block']][0]['segment'][0]])
            
            moveInfo = vehicle_info[newTrackProgress]
            #moveInfo = vehicle_get_move_info(0, GetTrackType(), GetTrackDirection(), track_progress);
            
            track_pt = car['TrackLocation']['pt']
            move_pt = moveInfo.pt
            speeds_dict[track_pt] = lead_car['velocity']
            nextVehiclePosition = Point(
                track_pt.x + move_pt.x,
                track_pt.y + move_pt.y,
                track_pt.z + move_pt.z,
            )
            # Measurements follow the front car's track transitions, so its
            # height must not be overwritten by trailing cars.
            if use_openrct_vehicle_physics and car is lead_car:
                raw_rating_z = track_pt.z * COORDS_Z_STEP + move_pt.z + OPENRCT_WOODEN_VEHICLE_Z_OFFSET
                vars['_vehicle_rating_z'] = raw_rating_z // COORDS_Z_STEP if raw_rating_z >= 0 else -((-raw_rating_z) // COORDS_Z_STEP)

            remainingDistanceFlags = 0;
            if (nextVehiclePosition.x != cur_position.x):
                remainingDistanceFlags |= 1;
            if (nextVehiclePosition.y != cur_position.y):
                remainingDistanceFlags |= 2;
            if (nextVehiclePosition.z != cur_position.z):
                remainingDistanceFlags |= 4;
        
            # loc_6DB8A5
            car['remaining_distance'] -= subposition_distances[remainingDistanceFlags];
            cur_position = nextVehiclePosition
            vars['_vehicleCurPosition'] = cur_position #Point.from_Point()
            #sprite_direction = moveInfo->direction;
            car['bank_rotation'] = moveInfo.bank_rotation
            car['Pitch'] = moveInfo.Pitch;
            
            moveInfovehicleSpriteType = moveInfo.Pitch;
            
            if car['remaining_distance'] < min_remaining_distance:
                return True

            car['acceleration'] += acceleration_from_pitch[moveInfovehicleSpriteType];
            #if x:
            #    print("Adding acc from pitch UTMF:", rct2speed_to_mph(verbose, car['acceleration']))
            vars['_vehicleUnkF64E10'] += 1
    
    def Sub6DBF3E(car, vars):
        car['acceleration'] = c_div_pos(car['acceleration'], vars['_vehicleUnkF64E10'])
        #car['acceleration'] = int(car['acceleration'] // vars['_vehicleUnkF64E10'])
        #verboseprint("Car acc in sub:", rct2speed_to_mph(verbose, car['acceleration']))

        if 'STATION' in car['SegName']: # points[car['seg_num']]['seg_name']:
            vars['_vehicleMotionTrackFlags'] |= VEHICLE_UPDATE_MOTION_TRACK_FLAG_3;
            
            if vars['_vehicleStationIndex'] is None:
                vars['_vehicleStationIndex'] = car['cur_block'] #points[car['seg_num']]

            if car['SegName'] == "ELEM_END_STATION" and ((vars['_vehicleVelocityF64E08'] < 0 and car['track_progress'] <= 22) or car['track_progress'] > 17):
                # *** OR this != gCurrentVehicle
                
                vars['_vehicleMotionTrackFlags'] |= VEHICLE_UPDATE_MOTION_TRACK_FLAG_VEHICLE_AT_STATION;
        
    def UpdateTrackMotion(vars):
        def CheckAndApplyBlockSectionStopSite(vars):
            def ApplyNonStopBlockBrake(vars):
                if vars['cars'][0]['velocity'] >= 0:
                    if vars['cars'][0]['velocity'] <= BLOCK_BRAKE_BASE_SPEED:
                        vars['cars'][0]['velocity'] = BLOCK_BRAKE_BASE_SPEED # boost
                        vars['cars'][0]['acceleration'] = 0
                    else:
                        vars['cars'][0]['velocity'] -= vars['cars'][0]['velocity'] >> 4
                        vars['cars'][0]['acceleration'] = 0
            if vars['cars'][0]['SegName'] == "ELEM_BLOCK_BRAKES":
                ApplyNonStopBlockBrake(vars)
                verboseprint("Vehicle after brake", rct2speed_to_mph(verbose, vars['cars'][0]['velocity']), rct2speed_to_mph(verbose, vars['cars'][0]['acceleration']))
    
        def UpdateVelocity(vars):
            nextVelocity = vars['cars'][0]['acceleration'] + vars['cars'][0]['velocity']
            #verboseprint("Next velocity: A", rct2speed_to_mph(verbose, vars['cars'][0]['acceleration']), "+ V", rct2speed_to_mph(verbose, vars['cars'][0]['velocity']), "=", rct2speed_to_mph(verbose, nextVelocity))
            vars['cars'][0]['velocity'] = nextVelocity
            #verboseprint("Vehicle velocity in updateVel:", vars['cars'][0]['velocity'], rct2speed_to_mph(verbose, vars['cars'][0]['velocity']))
            vars['_vehicleVelocityF64E08'] = nextVelocity;
            vars['_vehicleVelocityF64E0C'] = (nextVelocity >> 10) * 42;
        
        def UpdateTrackMotionBackwardsGetNewTrack(car, vars, trackType, *, at_end="loop"):
            # --- pick previous block (or loop/stop at ends) ---
            if True:
                if car['cur_block'] - 1 < 0:
                    if at_end == "loop":
                        car['cur_block'] = len(blocks) - 1
                        car['looping'] = True
                    elif at_end == "stop":
                        car['next_segment'] = True
                        return False, 0
                    else:
                        raise ValueError(f"bad arg for at_end: {at_end}")
                else:
                    car['cur_block'] -= 1

            # --- update track state from your block representation ---
            blk0 = blocks[car['cur_block']][0]
            car['TrackLocation'] = blk0
            car['TrackDirection'] = blk0['v'].direction
            car['TrackType'] = blk0['segment'][0]
            car['SegName'] = blk0['seg_name']
            car['SegFlags'] = blk0['seg_flags']

            # --- lift hill / chain handling (closest analogue to C++ chain logic) ---
            if VEHICLE_UPDATE_FLAG_ON_LIFT_HILL in car['update_flags']:
                car['update_flags'].remove(VEHICLE_UPDATE_FLAG_ON_LIFT_HILL)
            if car['SegFlags'] & CHAIN_LIFT_FLAGS:
                # C++ only sets OnLiftHill in certain backwards/negative-velocity conditions,
                # but in your sim you use this flag to indicate "currently on chain lift".
                car['update_flags'].append(VEHICLE_UPDATE_FLAG_ON_LIFT_HILL)

            # --- brakes metadata ---
            # C++: PopulateBrakeSpeed(...)
            if "BRAKES" in car['SegName']:
                car['brake_speed'] = car['SegFlags']

            # --- compute progress = trackTotalProgress - 1 (C++ says there are 2 bytes before move info list;
            #     in your python you already do trackTotalProgress = len(moveInfoList)) ---
            trackType = car['TrackType']
            direction = car['TrackDirection']
            vehicle_info_key = (trackType, direction)
            if vehicle_info_key not in VEHICLE_INFO_CACHE:
                VEHICLE_INFO_CACHE[vehicle_info_key] = TrackVehicleInfoListDefault[(trackType << 2) | (direction & 3)]
            trackTotalProgress = len(VEHICLE_INFO_CACHE[vehicle_info_key])

            progress = (trackTotalProgress - 1) & 0xFFFF
            return True, progress

        def UpdateTrackMotionBackwards(car, vars, *, at_end="loop"):
            otherVehicleIndex = None  # EntityId::GetNull()

            while True:
                trackType = car['TrackType']  # GetTrackType()

                if "BRAKES" in car['SegName']:
                    brakeSpeed = car['brake_speed']
                    if (-(brakeSpeed << 16)) > vars['_vehicleVelocityF64E08']:
                        car['acceleration'] = vars['_vehicleVelocityF64E08'] * -16

                # newTrackProgress = track_progress - 1 (uint16 wrap)
                newTrackProgress = (car['track_progress'] - 1) & 0xFFFF
                if newTrackProgress == 0xFFFF:
                    # UpdateCrossings() omitted

                    ok, newTrackProgress = UpdateTrackMotionBackwardsGetNewTrack(
                        car, vars, trackType, at_end=at_end
                    )
                    if not ok:
                        vars['_vehicleMotionTrackFlags'] |= VEHICLE_UPDATE_MOTION_TRACK_FLAG_5
                        vars['_vehicleVelocityF64E0C'] -= (car['remaining_distance'] - 0x368A)
                        car['remaining_distance'] = 0x368A
                        return False

                # Loc6DBD42
                car['track_progress'] = newTrackProgress

                # moveInfo = GetMoveInfo()
                trackType = car['TrackType']
                direction = car['TrackDirection']
                vehicle_info_key = (trackType, direction)
                if vehicle_info_key not in VEHICLE_INFO_CACHE:
                    VEHICLE_INFO_CACHE[vehicle_info_key] = TrackVehicleInfoListDefault[(trackType << 2) | (direction & 3)]
                moveInfo = VEHICLE_INFO_CACHE[vehicle_info_key][car['track_progress']]

                # nextVehiclePosition = TrackLocation + moveInfo (+ VehicleZOffset in C++; omitted in your sim)
                nextVehiclePosition = car['TrackLocation']['pt'] + moveInfo.pt
                if use_openrct_vehicle_physics and car is vars['cars'][0]:
                    vars['_vehicle_rating_z'] = get_ride_rating_vehicle_z(car['TrackLocation'], moveInfo)

                remainingDistanceFlags = 0
                if nextVehiclePosition.x != vars['_vehicleCurPosition'].x:
                    remainingDistanceFlags |= 1
                if nextVehiclePosition.y != vars['_vehicleCurPosition'].y:
                    remainingDistanceFlags |= 2
                if nextVehiclePosition.z != vars['_vehicleCurPosition'].z:
                    remainingDistanceFlags |= 4

                car['remaining_distance'] += SubpositionTranslationDistances[remainingDistanceFlags]

                vars['_vehicleCurPosition'] = nextVehiclePosition
                # car['Orientation'] = moveInfo.direction  # you don’t store this explicitly elsewhere
                car['bank_rotation'] = moveInfo.bank_rotation
                car['Pitch'] = moveInfo.Pitch
                moveInfoVehicleAnimationGroup = moveInfo.Pitch

                # swing reset omitted (visual + special flag)

                # collision detection omitted

                # Loc6DBE3F
                if car['remaining_distance'] >= 0:
                    return True

                car['acceleration'] += AccelerationFromPitch[moveInfoVehicleAnimationGroup]
                vars['_vehicleUnkF64E10'] += 1

        def UpdateTrackMotionPreUpdate(car, vars):
            acceleration_from_pitch = AccelerationFromPitch
            min_remaining_distance = 0x368A
            car['acceleration'] = acceleration_from_pitch[car['Pitch']];
            vars['_vehicleUnkF64E10'] = 1;
            remaining_distance = car['remaining_distance'] + vars['_vehicleVelocityF64E0C'];
            car['remaining_distance'] = remaining_distance;
            vars['_vehicleCurPosition'] = car['pt']
            #if 0 <= remaining_distance < min_remaining_distance:
            #    return

            ct = 0
            while True:
                ct += 1
                assert ct < 1000
                if (car['remaining_distance'] < 0):
                    # Backward loop
                    if UpdateTrackMotionBackwards(car, vars):
                        break;

                    if (car['remaining_distance'] < min_remaining_distance):
                        break;
                    car['acceleration'] += acceleration_from_pitch[car['Pitch']];
                    vars['_vehicleUnkF64E10'] += 1
                    continue;

                if (car['remaining_distance'] < min_remaining_distance):
                    # Location found
                    return;
                if UpdateTrackMotionForwards(car, vars):
                    break;
                if (car['remaining_distance'] >= 0):
                    break;

                car['acceleration'] = acceleration_from_pitch[car['Pitch']];
                vars['_vehicleUnkF64E10'] += 1
            
            # Loc6DBF20
            car['pt'] = vars['_vehicleCurPosition']

        vars['_vehicleStationIndex'] = None
        vars['_vehicleMotionTrackFlags'] = 0
        CheckAndApplyBlockSectionStopSite(vars)
        UpdateVelocity(vars)
        
        if vars['_vehicleVelocityF64E08'] < 0:
            raise ValueError
    
        for c, car in enumerate(vars['cars']):
            UpdateTrackMotionPreUpdate(car, vars)
            '''
            if True: # c == 0: # if car->Entry() == nullptr
                car['acceleration'] = AccelerationFromPitch[car['Pitch']];
                #verboseprint("Changing car acc (pitch in UTM)", rct2speed_to_mph(verbose, car['acceleration']))
                #assert type(car['acceleration']) is int
                vars['_vehicleUnkF64E10'] = 1
                car['remaining_distance'] += vars['_vehicleVelocityF64E0C'];
                
                vars['_vehicleCurPosition'] = car['pt'] # Point.from_Point
                update_dist = True
                ct = 0
                while True:
                    ct += 1
                    assert ct <= 1000
                    #print(c, car['SegName'], car['remaining_distance'])
                    #assert car['remaining_distance'] >= 0 or "STATION" in car['SegName'] or not car['full_piece'], "going backward?"
                    if (car['remaining_distance'] < 0x368A):
                        # Location found
                        update_dist = False
                        #print("update dist false")
                        break;
                    if UpdateTrackMotionForwards(car, vars):
                        #print("UTMF true")
                        break;
                    #print("UTMF was false")
                    if car['next_segment']:
                        break

                    if (car['remaining_distance'] >= 0):
                        break;
                    car['acceleration'] = AccelerationFromPitch[car['Pitch']];
                    verboseprint("Changing car acc (pitch in UTM after forwards)", rct2speed_to_mph(verbose, car['acceleration']))                
                    vars['_vehicleUnkF64E10'] += 1
                if update_dist:
                    car['pt'] = vars['_vehicleCurPosition'] # Point.from_Point( # car->MoveTo(_vehicleCurPosition);
            '''
            #if car['next_segment']:
            #    continue
                    
            Sub6DBF3E(car, vars)
            
            if VEHICLE_UPDATE_FLAG_ON_LIFT_HILL in car['update_flags']:
                vars['_vehicleMotionTrackFlags'] |= VEHICLE_UPDATE_MOTION_TRACK_FLAG_VEHICLE_ON_LIFT_HILL;
                #verboseprint("Car is on chain lift. Vehicle?", bool(vars['_vehicleMotionTrackFlags'] & VEHICLE_UPDATE_MOTION_TRACK_FLAG_VEHICLE_ON_LIFT_HILL))
            
            if vars['_vehicleVelocityF64E08'] < 0:
                raise ValueError
        
        totalAcceleration = 0
        totalMass = 0
        numVehicles = 0
        for car in vars['cars']:
            numVehicles += 1
            totalMass += car['mass']
            totalAcceleration += car['acceleration']
        
        newAcceleration = c_div_pos(totalAcceleration, numVehicles) * 21
        #newAcceleration = int(totalAcceleration // numVehicles) * 21;
        if newAcceleration < 0:
            newAcceleration += 511;
        newAcceleration >>= 9;

        curAcceleration = newAcceleration;
        curAcceleration -= c_div_pos(vars['cars'][0]['velocity'], 4096)
        #curAcceleration -= int(vars['cars'][0]['velocity'] // 4096)
        curAcceleration -= GetAccelerationDecrease2(vars['cars'][0]['velocity'], totalMass);
    
        if curAcceleration <= 0 and curAcceleration >= -500:
            if vars['cars'][0]['velocity'] <= 0x8000 and vars['cars'][0]['velocity'] >= 0:
                # Vehicle is creeping forwards very slowly (less than ~2km/h), boost speed a bit.
                verboseprint("Vehicle is creeping forwards very slowly (less than ~2km/h), boost speed a bit.")
                curAcceleration += 400;
        
        if vars['cars'][0]['SegName'] == "ELEM_WATER_SPLASH":
            if vars['cars'][0]['track_progress'] >= 48 and vars['cars'][0]['track_progress'] <= 128:
                curAcceleration -= vars['cars'][0]['velocity'] >> 6
        
        vars['cars'][0]['acceleration'] = curAcceleration
        #verboseprint("Changing vehicle acc to cur", rct2speed_to_mph(verbose, vars['cars'][0]['acceleration']))
        #assert type(vars['cars'][0]['acceleration']) is int, vars['cars'][0]['acceleration']
        
        return vars['_vehicleMotionTrackFlags']
    
    def UpdateMovingToEndOfStation(vars):
        verboseprint("\nMoving to end of station")
        if (vars['cars'][0]['velocity'] <= 131940):
            vars['cars'][0]['acceleration'] = 3298;
            verboseprint("Changing vehicle (velocity too low at end of station)", rct2speed_to_mph(verbose, vars['cars'][0]['velocity']), rct2speed_to_mph(verbose, vars['cars'][0]['acceleration']))
        if (vars['cars'][0]['velocity'] > 131940):
            vars['cars'][0]['velocity'] -= c_div_pos(vars['cars'][0]['velocity'], 16)
            #vars['cars'][0]['velocity'] -= int(vars['cars'][0]['velocity'] / 16)
            vars['cars'][0]['acceleration'] = 0;
            verboseprint("Changing vehicle (velocity too high at end of station)", rct2speed_to_mph(verbose, vars['cars'][0]['velocity']), rct2speed_to_mph(verbose, vars['cars'][0]['acceleration']))
        assert type(vars['cars'][0]['acceleration']) is int, vars['cars'][0]['acceleration']

        #station = None
        curFlags = UpdateTrackMotion(vars) #&station);

        if (curFlags & VEHICLE_UPDATE_MOTION_TRACK_FLAG_1):
            vars['cars'][0]['velocity'] = 0;
            vars['cars'][0]['acceleration'] = 0;
            vars['cars'][0]['sub_state'] += 1
            verboseprint("Changing vehicle (flag1)", rct2speed_to_mph(verbose, vars['cars'][0]['velocity']), rct2speed_to_mph(verbose, vars['cars'][0]['acceleration']))
        else:
            if (vars['cars'][0]['velocity'] > 98955):
                vars['cars'][0]['sub_state'] = 0;

        if not (curFlags & VEHICLE_UPDATE_MOTION_TRACK_FLAG_VEHICLE_AT_STATION):
            return;

        #current_station = StationIndex::FromUnderlying(station);
        vars['current_station'] = vars['cars'][0]['cur_block'] #['seg_num']
        vars['cars'][0]['velocity'] = 0;
        vars['cars'][0]['acceleration'] = 0;
        verboseprint("Changing vehicle (to 0 - departing)", rct2speed_to_mph(verbose, vars['cars'][0]['velocity']), rct2speed_to_mph(verbose, vars['cars'][0]['acceleration']))
        vars['status'] = STATUS_DEPARTING
    
    def UpdateDeparting(vars):
        #verboseprint("\nDeparting")
        if (vars['cars'][0]['velocity'] <= 131940):
            vars['cars'][0]['acceleration'] = 3298;
            verboseprint("Changing vehicle acc (velocity too low when departing)", rct2speed_to_mph(verbose, vars['cars'][0]['acceleration']))
        curFlags = UpdateTrackMotion(vars);

        if (curFlags & VEHICLE_UPDATE_MOTION_TRACK_FLAG_VEHICLE_ON_LIFT_HILL):
            if vars['cars'][0]['velocity'] <= LIFT_HILL_SPEED * 31079:
                vars['cars'][0]['acceleration'] = 15539;
                verboseprint("Changing vehicle acc (lift hill at end of station)", rct2speed_to_mph(verbose, vars['cars'][0]['acceleration']))

        if (not (curFlags & VEHICLE_UPDATE_MOTION_TRACK_FLAG_3)) or vars['_vehicleStationIndex'] != vars['current_station']:
            vars['status'] = STATUS_TRAVELLING
            if (vars['cars'][0]['velocity'] < 0):
                vars['cars'][0]['sub_state'] = 0;
            
    def UpdateTravelling(vars):
        #verboseprint("\nTravelling, current car0 coord:", vars['cars'][0]['TrackLocation']['pt'], "and progress", vars['cars'][0]['track_progress'])
        if (vars['cars'][0]['sub_state'] == 2):
            vars['cars'][0]['velocity'] = 0;
            vars['cars'][0]['acceleration'] = 0;
            verboseprint("Changing vehicle (travelling substate0)", rct2speed_to_mph(verbose, vars['cars'][0]['velocity']), rct2speed_to_mph(verbose, vars['cars'][0]['acceleration']))
            #? var_C0--;
            #? if (var_C0 == 0):
            vars['cars'][0]['sub_state'] = 0;

        curFlags = UpdateTrackMotion(vars);
        if vars['cars'][0]['cur_block'] >= len(blocks) and at_end == "stop":
            return

        if (curFlags & (VEHICLE_UPDATE_MOTION_TRACK_FLAG_5 | VEHICLE_UPDATE_MOTION_TRACK_FLAG_12)):
            #if (sub_state != 0):
            #    UpdateCrashSetup();
            #    return;
            sub_state = 1;
            velocity = 0;

        if (curFlags & VEHICLE_UPDATE_MOTION_TRACK_FLAG_VEHICLE_ON_LIFT_HILL):
            if vars['cars'][0]['velocity'] <= LIFT_HILL_SPEED * 31079:
                vars['cars'][0]['acceleration'] = 15539;
                #verboseprint("Vehicle on lift hill. Changing acc.", rct2speed_to_mph(verbose, vars['cars'][0]['acceleration']))
            #else:
            #    #verboseprint("Vehicle on lift hill, but velocity larger than", rct2speed_to_mph(verbose, LIFT_HILL_SPEED*31079))
        #else:
        #    verboseprint("lift hill flag not set")

        if not (curFlags & VEHICLE_UPDATE_MOTION_TRACK_FLAG_3) or vars['cars'][0]['SegName'] != 'ELEM_BEGIN_STATION':
            return;

        vars['status'] = STATUS_ARRIVING
        vars['current_station'] = vars['_vehicleStationIndex'];
        #var_C0 = 0;
        if (vars['cars'][0]['velocity'] < 0):
            vars['cars'][0]['sub_state'] = 1;
    
    def UpdateMeasurements(vars):
        #const auto& currentStation = curRide->GetStation(curRide->current_test_station);
        #if (!currentStation.Entrance.IsNull())
        #uint8_t test_segment = vars['current_test_segment'];
        #StationIndex stationIndex = StationIndex::FromUnderlying(test_segment);
        #auto& stationForTestSegment = curRide->GetStation(stationIndex);

        car0 = vars['cars'][0]
        def current_rating_z():
            if use_openrct_vehicle_physics:
                return vars['_vehicle_rating_z']
            return vars['_vehicleCurPosition'].z
        vars['average_speed_test_timeout'] += 1
        if (vars['average_speed_test_timeout'] >= 32):
            vars['average_speed_test_timeout'] = 0;

        absVelocity = abs(car0['velocity']);
        if (absVelocity > vars['max_speed']):
            vars['max_speed'] = absVelocity;

        if (vars['average_speed_test_timeout'] == 0 and absVelocity > 0): #x8000):
            vars['average_speed'] = clamp_int32(vars['average_speed'] + absVelocity)
            vars['SegmentTime'] += 1
            vars['speeds'].append(absVelocity)

        distance = abs(((car0['velocity'] + car0['acceleration']) >> 10) * 42);
        #if (NumLaps == 0)
        vars['SegmentLength'] = clamp_int32(vars['SegmentLength'] + distance)

        def GetGForces(car, absVelocity):
            Pitch, bank_rotation, track_progress = car['Pitch'], car['bank_rotation'], car['track_progress']
            
            gForceVert = (0x280000 * Unk9A37E4[Pitch]) >> 32;
            #assert type(0x280000 * Unk9A37E4[Pitch]) is int
            gForceVert = (gForceVert * Unk9A39C4[bank_rotation]) >> 32;
            #assert type(gForceVert) is int
            
            ttype = car['SegName'] #points[vars['cars'][0]['seg_num']]['seg_name']
            vertFactor = GFORCE_VERT.get(ttype, 0)
            lateralFactor = GFORCE_LAT.get(ttype, 0)
            
            # special checks for track progress
            if ttype == "ELEM_S_BEND_LEFT":
                lateralFactor = 98 if track_progress < 48 else -98
            elif ttype == "ELEM_S_BEND_RIGHT":
                lateralFactor = -98 if track_progress < 48 else 98
            elif ttype == "ELEM_WATER_SPLASH":
                vertFactor = -150;
                if (track_progress >= 32):
                    vertFactor = 150;
                    if (track_progress >= 64):
                        vertFactor = 0;
                        if (track_progress >= 96):
                            vertFactor = 150;
                            if (track_progress >= 128):
                                vertFactor = -150;
            elif ttype == "ELEM_LEFT_BANK_TO_LEFT_QUARTER_TURN_3_TILES_25_DEG_UP":
                vertFactor = -(track_progress // 2) + 134
                lateralFactor = 90;
            elif ttype == "ELEM_RIGHT_BANK_TO_RIGHT_QUARTER_TURN_3_TILES_25_DEG_UP":
                vertFactor = -(track_progress // 2) + 134
                lateralFactor = -90;
            elif ttype == "ELEM_LEFT_QUARTER_TURN_3_TILES_25_DEG_DOWN_TO_LEFT_BANK":
                vertFactor = -(track_progress // 2) + 134
                lateralFactor = 90;
            elif ttype == "ELEM_RIGHT_QUARTER_TURN_3_TILES_25_DEG_DOWN_TO_RIGHT_BANK":
                vertFactor = -(track_progress // 2) + 134
                lateralFactor = -90;
            elif ttype == "ELEM_LEFT_VERTICAL_LOOP" or ttype == "ELEM_RIGHT_VERTICAL_LOOP":
                vertFactor = abs(track_progress - 155) // 2 + 28
            elif ttype == "ELEM_HALF_LOOP_UP" or ttype == "ELEM_HALF_LOOP_DOWN":
                assert False
            
            if vertFactor != 0:
                gForceVert += c_div(absVelocity * 98, vertFactor)

            if lateralFactor != 0:
                gForceLateral = c_div(absVelocity * 98, lateralFactor)
            else:
                gForceLateral = 0
            
            gForceVert *= 10;
            gForceLateral *= 10;
            gForceVert >>= 16;
            gForceLateral >>= 16;

            return i16(gForceVert), i16(gForceLateral)
                 
        verticalG, lateralG = GetGForces(car0, absVelocity);
        verticalG += vars['previous_vertical_g'];
        lateralG += vars['previous_lateral_g'];
        #gForces['VerticalG'] //= 2;
        #gForces['LateralG'] //= 2;
        verticalG = c_div_pos(verticalG, 2)
        lateralG = c_div_pos(lateralG, 2)

        vars['previous_vertical_g'] = verticalG;
        vars['previous_lateral_g'] = lateralG;
        if (verticalG <= 0):
            vars['total_air_time'] += 1

        if (verticalG > vars['max_positive_vertical_g']):
            vars['max_positive_vertical_g'] = verticalG;

        if (verticalG < vars['max_negative_vertical_g']):
            vars['max_negative_vertical_g'] = verticalG;

        lateralG = abs(lateralG);
        vars['max_lateral_g'] = max(vars['max_lateral_g'], lateralG) #***# #m16(gForces['LateralG']))

        # If we have already evaluated this track piece skip to next section
        if (vars['cars'][0]['TrackLocation']['pt'] != vars['CurTestTrackLocation']):
            vars['CurTestTrackLocation'] = vars['cars'][0]['TrackLocation']['pt'] #Point.from_Point(

            if VEHICLE_UPDATE_FLAG_ON_LIFT_HILL in vars['cars'][0]['update_flags']:
                vars['testing_flags'] |= RIDE_TESTING_POWERED_LIFT;
                if (vars['drops'] + 64 < 0xFF):
                    vars['drops'] += 64;
            else:
                vars['testing_flags'] &= ~RIDE_TESTING_POWERED_LIFT;
            
            if vars['cars'][0]['SegName'] == "ELEM_WATER_SPLASH":
                if vars['cars'][0]['velocity'] >= 0xB0000:
                    vars['special_track_elements'] |= RIDE_ELEMENT_TUNNEL_SPLASH_OR_RAPIDS;

            trackFlags = TRACK_FLAGS[vars['cars'][0]['TrackType']]

            testingFlags = vars['testing_flags'];
            if (testingFlags & RIDE_TESTING_TURN_LEFT and trackFlags & TRACK_ELEM_FLAG_TURN_LEFT):
                # 0x800 as this is masked to CURRENT_TURN_COUNT_MASK
                vars['turn_count_default'] += 0x800;
            elif (testingFlags & RIDE_TESTING_TURN_RIGHT and trackFlags & TRACK_ELEM_FLAG_TURN_RIGHT):
                # 0x800 as this is masked to CURRENT_TURN_COUNT_MASK
                vars['turn_count_default'] += 0x800;
            elif (testingFlags & RIDE_TESTING_TURN_RIGHT or testingFlags & RIDE_TESTING_TURN_LEFT):
                vars['testing_flags'] &= ~(
                    RIDE_TESTING_TURN_LEFT | RIDE_TESTING_TURN_RIGHT | RIDE_TESTING_TURN_BANKED | RIDE_TESTING_TURN_SLOPED);

                def increment_turn_count_1_element(vars, ttype):
                    if ttype == 0:
                        i = 'turn_count_default' 
                    elif ttype == 1:
                        i = 'turn_count_banked' 
                    elif ttype == 2:
                        i = 'turn_count_sloped'
                    else:
                        return
                    
                    value = (vars[i] & TURN_MASK_1_ELEMENT) + 1;
                    vars[i] &= ~TURN_MASK_1_ELEMENT;

                    if (value > TURN_MASK_1_ELEMENT):
                        value = TURN_MASK_1_ELEMENT;
                    vars[i] |= value;
                    
                def increment_turn_count_2_elements(vars, ttype):
                    if ttype == 0:
                        i = 'turn_count_default' 
                    elif ttype == 1:
                        i = 'turn_count_banked' 
                    elif ttype == 2:
                        i = 'turn_count_sloped'
                    else:
                        return
                    
                    value = (vars[i] & TURN_MASK_2_ELEMENTS) + 0x20;
                    vars[i] &= ~TURN_MASK_2_ELEMENTS;

                    if (value > TURN_MASK_2_ELEMENTS):
                        value = TURN_MASK_2_ELEMENTS;
                    vars[i] |= value;

                def increment_turn_count_3_elements(vars, ttype):
                    if ttype == 0:
                        i = 'turn_count_default' 
                    elif ttype == 1:
                        i = 'turn_count_banked' 
                    elif ttype == 2:
                        i = 'turn_count_sloped'
                    else:
                        return
                    
                    value = (vars[i] & TURN_MASK_3_ELEMENTS) + 0x100;
                    vars[i] &= ~TURN_MASK_3_ELEMENTS;

                    if (value > TURN_MASK_3_ELEMENTS):
                        value = TURN_MASK_3_ELEMENTS;
                    vars[i] |= value;

                def increment_turn_count_4_plus_elements(vars, ttype):
                    if ttype in [0, 1]:
                        increment_turn_count_3_elements(vars, ttype)
                        return
                    elif ttype == 2:
                        i = 'turn_count_sloped'
                    else:
                        return
                    
                    value = (vars[i] & TURN_MASK_4_PLUS_ELEMENTS) + 0x800;
                    vars[i] &= ~TURN_MASK_4_PLUS_ELEMENTS;

                    if (value > TURN_MASK_4_PLUS_ELEMENTS):
                        value = TURN_MASK_4_PLUS_ELEMENTS;
                    vars[i] |= value;

                turnType = 1;
                if (not (testingFlags & RIDE_TESTING_TURN_BANKED)):
                    turnType = 2;
                    if (not (testingFlags & RIDE_TESTING_TURN_SLOPED)):
                        turnType = 0;

                x = vars['turn_count_default'] >> 11
                if x == 0:
                    increment_turn_count_1_element(vars, turnType);
                elif x == 1:
                    increment_turn_count_2_elements(vars, turnType);
                elif x == 2:
                    increment_turn_count_3_elements(vars, turnType);
                else:
                    increment_turn_count_4_plus_elements(vars, turnType);
            else:
                if (trackFlags & TRACK_ELEM_FLAG_TURN_LEFT):
                    vars['testing_flags'] |= RIDE_TESTING_TURN_LEFT;
                    vars['turn_count_default'] &= ~CURRENT_TURN_COUNT_MASK;

                    if (trackFlags & TRACK_ELEM_FLAG_TURN_BANKED):
                        vars['testing_flags'] |= RIDE_TESTING_TURN_BANKED;
                    if (trackFlags & TRACK_ELEM_FLAG_TURN_SLOPED):
                        vars['testing_flags'] |= RIDE_TESTING_TURN_SLOPED;

                if (trackFlags & TRACK_ELEM_FLAG_TURN_RIGHT):
                    vars['testing_flags'] |= RIDE_TESTING_TURN_RIGHT;
                    vars['turn_count_default'] &= ~CURRENT_TURN_COUNT_MASK;

                    if (trackFlags & TRACK_ELEM_FLAG_TURN_BANKED):
                        vars['testing_flags'] |= RIDE_TESTING_TURN_BANKED;
                    if (trackFlags & TRACK_ELEM_FLAG_TURN_SLOPED):
                        vars['testing_flags'] |= RIDE_TESTING_TURN_SLOPED;

            if (testingFlags & RIDE_TESTING_DROP_DOWN):
                if (vars['cars'][0]['velocity'] < 0 or not (trackFlags & TRACK_ELEM_FLAG_DOWN)):
                    vars['testing_flags'] &= ~RIDE_TESTING_DROP_DOWN;

                    curZ = current_rating_z() - vars['start_drop_height'];
                    if (curZ < 0):
                        curZ = abs(curZ);
                        if (curZ > vars['highest_drop_height']):
                            vars['highest_drop_height'] = min(curZ, 255) #static_cast<uint8_t>(curZ);
            
            elif (trackFlags & TRACK_ELEM_FLAG_DOWN and vars['cars'][0]['velocity'] >= 0):
                vars['testing_flags'] &= ~RIDE_TESTING_DROP_UP;
                vars['testing_flags'] |= RIDE_TESTING_DROP_DOWN;

                drops = vars['drops'] & 0x3F;
                if (drops != 0x3F):
                    drops += 1
                vars['drops'] &= ~0x3F;
                vars['drops'] |= drops;

                vars['start_drop_height'] = current_rating_z()
                testingFlags &= ~RIDE_TESTING_DROP_UP;

            if (testingFlags & RIDE_TESTING_DROP_UP):
                if (vars['cars'][0]['velocity'] > 0 or not (trackFlags & TRACK_ELEM_FLAG_UP)):
                    vars['testing_flags'] &= ~RIDE_TESTING_DROP_UP;

                    curZ = current_rating_z() - vars['start_drop_height'];
                    if (curZ < 0):
                        curZ = abs(curZ);
                        if (curZ > vars['highest_drop_height']):
                            vars['highest_drop_height'] = min(curZ, 255) #static_cast<uint8_t>(curZ);
            elif (trackFlags & TRACK_ELEM_FLAG_UP and vars['cars'][0]['velocity'] <= 0):
                vars['testing_flags'] &= ~RIDE_TESTING_DROP_DOWN;
                vars['testing_flags'] |= RIDE_TESTING_DROP_UP;

                drops = vars['drops'] & 0x3F;
                if (drops != 0x3F):
                    drops += 1
                vars['drops'] &= ~0x3F;
                vars['drops'] |= drops;

                vars['start_drop_height'] = current_rating_z()

            if (trackFlags & TRACK_ELEM_FLAG_NORMAL_TO_INVERSION):
                if (vars['inversions'] < 31): #OpenRCT2::Limits::MaxInversions)
                    #print(vars['CurTestTrackLocation'])
                    #input("inc inv by 1")
                    vars['inversions'] += 1

            if (trackFlags & TRACK_ELEM_FLAG_HELIX):
                helixes = vars['special_track_elements'] & 0x1F
                if (helixes != 31): #OpenRCT2::Limits::MaxHelices)
                    helixes += 1

                vars['special_track_elements'] &= ~0x1F;
                vars['special_track_elements'] |= helixes;

        # scenery check  (if (sceneryEntry->HasFlag(SMALL_SCENERY_FLAG_FULL_TILE)) above current track)
        # (removed)
        
    def Update(vars):
        if measurements:
            if vars['status'] != STATUS_ARRIVING:
                vars['elapsed_ticks'] = vars.get('elapsed_ticks', 0) + 1
            UpdateMeasurements(vars)
        
        status = vars['status']
        if status == STATUS_MOVINGTOENDOFSTATION:
            UpdateMovingToEndOfStation(vars);
        #if status == Vehicle::Status::WaitingForPassengers:
        #    UpdateWaitingForPassengers();
        #if status == Vehicle::Status::WaitingToDepart:
        #    UpdateWaitingToDepart();
        elif status == STATUS_DEPARTING:
            UpdateDeparting(vars);
        elif status == STATUS_TRAVELLING:
            UpdateTravelling(vars);
        elif status == STATUS_ARRIVING:
            verboseprint("ARRIVED AT STATION")
            return True
        #if status == Vehicle::Status::UnloadingPassengers:
        #    UpdateUnloadingPassengers();
        return False
    
    return Update(vars)

def get_bad_speeds(final_col_d, stop_early=True):
    raise NotImplementedError
    points = final_col_d.get_ordered_points()
    print("pts:", len(points))
    vars = final_col_d._vars
    speeds = []
    bad_speeds = []
    cur_speed_s = -1
    while True:
        err = False
        try:
            vars, done = get_bad_speeds_for_segment(points, vars, final_col_d.col_d, stop_early=stop_early, verbose=True, at_end='loop')
            if done:
                break
        except ValueError:
            print("excep", traceback.format_exc())
            err = True
        s, speed = vars['cars'][0]['cur_block'], vars['cars'][0]['velocity'] #????
        
        if s > cur_speed_s:
            cur_speed_s = s
            speeds.append(rct2speed_to_mph(speed))
        
        if err or (speed <= 0 and s > 0 and vars['status'] == STATUS_TRAVELLING):
            bad_speeds.append(s)
            if stop_early:
                break

        data = points[s]
        print(" "*50, s, data['seg_name'], speed, rct2speed_to_mph(verbose, speed), vars['previous_lateral_g'], vars['previous_vertical_g'])
    
    return speeds, bad_speeds
    
def proximity_score_increment(vars, type_):
    vars['ProximityScores'][type_] += 1

class Ratings:
    def __init__(self, e=0, i=0, n=0):
        self.excitement = e
        self.intensity = i
        self.nausea = n
    def __add__(self, x):
        if type(x) is tuple:
            assert len(x) == 3
            self.excitement += x[0]
            self.intensity += x[1]
            self.nausea += x[2]
        elif type(x) is Ratings:
            self.excitement += x.excitement
            self.intensity += x.intensity
            self.nausea += x.nausea
        else:
            raise Exception
    def __str__(self):
        return f"{self.excitement} {self.intensity} {self.nausea}"

FIXED_XDP = lambda x, whole, fraction: ((whole) * (10 * (x)) + (fraction))
FIXED_2DP = lambda whole, fraction: FIXED_XDP(10, whole, fraction)
RIDE_RATING = lambda whole, fraction: FIXED_2DP(whole, fraction)

def ride_ratings_add(ratings, e, i, n):
    return ratings + (e, i, n)

def ride_ratings_calculate_wooden_roller_coaster(vars, verbose=True, capped=True): #(RideRatingUpdateState& state)
    def ride_ratings_apply_length(ratings, maxLength, excitementMultiplier):
        ride_ratings_add(ratings, (min(vars['SegmentLength'] >> 16, maxLength if capped else math.inf) * excitementMultiplier) >> 16, 0, 0);
    def ride_ratings_apply_train_length(ratings, excitementMultiplier):
        ride_ratings_add(ratings, ((vars['num_cars_per_train'] - 1) * excitementMultiplier) >> 16, 0, 0);
    def ride_ratings_apply_max_speed(ratings, excitementMultiplier, intensityMultiplier, nauseaMultiplier):
        modifier = vars['max_speed'] >> 16;
        ride_ratings_add(ratings, (modifier * excitementMultiplier) >> 16, (modifier * intensityMultiplier) >> 16, (modifier * nauseaMultiplier) >> 16);
    def ride_ratings_apply_average_speed(ratings, excitementMultiplier, intensityMultiplier):
        average_speed = sum(vars['speeds']) // vars['SegmentTime'] if vars['SegmentTime'] > 0 else 0
        vars['average_speed'] = average_speed
        modifier = average_speed >> 16;
        ride_ratings_add(ratings, (modifier * excitementMultiplier) >> 16, (modifier * intensityMultiplier) >> 16, 0);
    def ride_ratings_apply_duration(ratings, maxDuration, excitementMultiplier):
        ride_ratings_add(ratings, (min(vars['SegmentTime'], maxDuration if capped else math.inf) * excitementMultiplier) >> 16, 0, 0);
    def ride_ratings_apply_gforces(ratings, excitementMultiplier, intensityMultiplier, nauseaMultiplier):
        def ride_ratings_get_gforce_ratings(vars):
            result = Ratings(0, 0, 0)

            # Apply maximum positive G force factor
            result.excitement += (vars['max_positive_vertical_g'] * 5242) >> 16;
            result.intensity += (vars['max_positive_vertical_g'] * 52428) >> 16;
            result.nausea += (vars['max_positive_vertical_g'] * 17039) >> 16;

            # Apply maximum negative G force factor
            gforce = clamp_int16(vars['max_negative_vertical_g'])
            result.excitement += (clamp_int16(clamp(gforce, -FIXED_2DP(2, 50), FIXED_2DP(0, 00))) * -15728) >> 16; # *** clamp to int16?
            result.intensity += ((gforce - FIXED_2DP(1, 00)) * -52428) >> 16;
            result.nausea += ((gforce - FIXED_2DP(1, 00)) * -14563) >> 16;

            # Apply lateral G force factor
            result.excitement += (clamp_int16(min(FIXED_2DP(1, 50), vars['max_lateral_g'])) * 26214) >> 16;
            result.intensity += vars['max_lateral_g'];
            result.nausea += (vars['max_lateral_g'] * 21845) >> 16;

            return result;

        subRating = ride_ratings_get_gforce_ratings(vars);
        ride_ratings_add(
            ratings, (subRating.excitement * excitementMultiplier) >> 16, (subRating.intensity * intensityMultiplier) >> 16,
            (subRating.nausea * nauseaMultiplier) >> 16);
    def ride_ratings_apply_turns(ratings, excitementMultiplier, intensityMultiplier, nauseaMultiplier):
        def ride_ratings_get_turns_ratings(vars):
            def get_turn_count_1_element(ttype):
                if ttype == 0:
                    i = 'turn_count_default' 
                elif ttype == 1:
                    i = 'turn_count_banked' 
                elif ttype == 2:
                    i = 'turn_count_sloped'
                else:
                    return 0
                return vars[i] & TURN_MASK_1_ELEMENT;

            def get_turn_count_2_elements(ttype):
                if ttype == 0:
                    i = 'turn_count_default' 
                elif ttype == 1:
                    i = 'turn_count_banked' 
                elif ttype == 2:
                    i = 'turn_count_sloped'
                else:
                    return 0
                return (vars[i] & TURN_MASK_2_ELEMENTS) >> 5

            def get_turn_count_3_elements(ttype):
                if ttype == 0:
                    i = 'turn_count_default' 
                elif ttype == 1:
                    i = 'turn_count_banked' 
                elif ttype == 2:
                    i = 'turn_count_sloped'
                else:
                    return 0
                return (vars[i] & TURN_MASK_3_ELEMENTS) >> 8
            
            def get_turn_count_4_plus_elements(ttype):
                if ttype in [0, 1]:
                    return 0
                elif ttype == 2:
                    i = 'turn_count_sloped'
                else:
                    return 0
                return (vars[i] & TURN_MASK_4_PLUS_ELEMENTS) >> 11
            
            def get_special_track_elements_rating(vars):
                excitement, intensity, nausea = 0, 0, 0

                if vars['special_track_elements'] & RIDE_ELEMENT_TUNNEL_SPLASH_OR_RAPIDS:
                    excitement += 50;
                    intensity += 30;
                    nausea += 20;

                helixSections = vars['special_track_elements'] & 0x1F;

                helixesUpTo9 = min(helixSections, 9);
                excitement += (helixesUpTo9 * 254862) >> 16;

                helixesUpTo11 = min(helixSections, 11);
                intensity += (helixesUpTo11 * 148945) >> 16;

                helixesOver5UpTo10 = clamp(helixSections - 5, 0, 10);
                nausea += (helixesOver5UpTo10 * 0x140000) >> 16;

                return Ratings(clamp_int16(excitement), clamp_int16(intensity), clamp_int16(nausea));
            
            def get_flat_turns_rating():
                num3PlusTurns = get_turn_count_3_elements(0);
                num2Turns = get_turn_count_2_elements(0);
                num1Turns = get_turn_count_1_element(0);

                rating = Ratings()
                rating.excitement = (num3PlusTurns * 0x28000) >> 16;
                rating.excitement += (num2Turns * 0x30000) >> 16;
                rating.excitement += (num1Turns * 63421) >> 16;

                rating.intensity = (num3PlusTurns * 81920) >> 16;
                rating.intensity += (num2Turns * 49152) >> 16;
                rating.intensity += (num1Turns * 21140) >> 16;

                rating.nausea = (num3PlusTurns * 0x50000) >> 16;
                rating.nausea += (num2Turns * 0x32000) >> 16;
                rating.nausea += (num1Turns * 42281) >> 16;

                return rating;
            
            def get_banked_turns_rating():
                num3PlusTurns = get_turn_count_3_elements(1);
                num2Turns = get_turn_count_2_elements(1);
                num1Turns = get_turn_count_1_element(1);

                rating = Ratings()
                rating.excitement = (num3PlusTurns * 0x3C000) >> 16;
                rating.excitement += (num2Turns * 0x3C000) >> 16;
                rating.excitement += (num1Turns * 73992) >> 16;

                rating.intensity = (num3PlusTurns * 0x14000) >> 16;
                rating.intensity += (num2Turns * 49152) >> 16;
                rating.intensity += (num1Turns * 21140) >> 16;

                rating.nausea = (num3PlusTurns * 0x50000) >> 16;
                rating.nausea += (num2Turns * 0x32000) >> 16;
                rating.nausea += (num1Turns * 48623) >> 16;

                return rating;
            
            def get_sloped_turns_rating():
                rating = Ratings()

                num4PlusTurns = get_turn_count_4_plus_elements(2);
                num3Turns = get_turn_count_3_elements(2);
                num2Turns = get_turn_count_2_elements(2);
                num1Turns = get_turn_count_1_element(2);

                rating.excitement = (min(num4PlusTurns, 4) * 0x78000) >> 16;
                rating.excitement += (min(num3Turns, 6) * 273066) >> 16;
                rating.excitement += (min(num2Turns, 6) * 0x3AAAA) >> 16;
                rating.excitement += (min(num1Turns, 7) * 187245) >> 16;
                rating.intensity = 0;
                rating.nausea = (min(num4PlusTurns, 8) * 0x78000) >> 16;

                return rating;
            
            def get_inversions_ratings(inversions):
                rating = Ratings()

                rating.excitement = (min(inversions, 6) * 0x1AAAAA) >> 16;
                rating.intensity = (inversions * 0x320000) >> 16;
                rating.nausea = (inversions * 0x15AAAA) >> 16;

                return rating;
            
            excitement, intensity, nausea = 0, 0, 0

            specialTrackElementsRating = get_special_track_elements_rating(vars);
            excitement += specialTrackElementsRating.excitement;
            intensity += specialTrackElementsRating.intensity;
            nausea += specialTrackElementsRating.nausea;

            flatTurnsRating = get_flat_turns_rating();
            excitement += flatTurnsRating.excitement;
            intensity += flatTurnsRating.intensity;
            nausea += flatTurnsRating.nausea;
            vars['flat_turns'] = get_turn_count_3_elements(0) + get_turn_count_2_elements(0) + get_turn_count_1_element(0)

            bankedTurnsRating = get_banked_turns_rating();
            excitement += bankedTurnsRating.excitement;
            intensity += bankedTurnsRating.intensity;
            nausea += bankedTurnsRating.nausea;
            vars['banked_turns'] = get_turn_count_3_elements(1) + get_turn_count_2_elements(1) + get_turn_count_1_element(1)

            slopedTurnsRating = get_sloped_turns_rating();
            excitement += slopedTurnsRating.excitement;
            intensity += slopedTurnsRating.intensity;
            nausea += slopedTurnsRating.nausea;
            vars['sloped_turns'] = get_turn_count_4_plus_elements(2) + get_turn_count_3_elements(2) + get_turn_count_2_elements(2) + get_turn_count_1_element(2)

            inversionsRating = get_inversions_ratings(vars['inversions']);
            excitement += inversionsRating.excitement;
            intensity += inversionsRating.intensity;
            nausea += inversionsRating.nausea;

            return Ratings(clamp_int16(excitement), clamp_int16(intensity), clamp_int16(nausea));
        
        subRating = ride_ratings_get_turns_ratings(vars);
        ride_ratings_add(
            ratings, (subRating.excitement * excitementMultiplier) >> 16, (subRating.intensity * intensityMultiplier) >> 16,
            (subRating.nausea * nauseaMultiplier) >> 16);
    def ride_ratings_apply_drops(ratings, excitementMultiplier, intensityMultiplier, nauseaMultiplier):
        def ride_ratings_get_drop_ratings(vars):
            result = Ratings()

            # Apply number of drops factor
            drops = vars['drops'] & 0x3F;
            result.excitement += (min(9, drops) * 728177) >> 16;
            result.intensity += (drops * 928426) >> 16;
            result.nausea += (drops * 655360) >> 16;

            # Apply highest drop factor
            ride_ratings_add(
                result, ((vars['highest_drop_height'] * 2) * 16000) >> 16, ((vars['highest_drop_height'] * 2) * 32000) >> 16,
                ((vars['highest_drop_height'] * 2) * 10240) >> 16);

            return result;
        
        subRating = ride_ratings_get_drop_ratings(vars);
        ride_ratings_add(
            ratings, (subRating.excitement * excitementMultiplier) >> 16, (subRating.intensity * intensityMultiplier) >> 16,
            (subRating.nausea * nauseaMultiplier) >> 16);
    def ride_ratings_apply_highest_drop_height_penalty(ratings, minHighestDropHeight, excitementPenalty, intensityPenalty, nauseaPenalty):
        if vars['highest_drop_height'] < minHighestDropHeight:
            ratings.excitement //= excitementPenalty;
            ratings.intensity //= intensityPenalty;
            ratings.nausea //= nauseaPenalty;
    def ride_ratings_apply_max_speed_penalty(ratings, minMaxSpeed, excitementPenalty, intensityPenalty, nauseaPenalty):
        if vars['max_speed'] < minMaxSpeed:
            ratings.excitement //= excitementPenalty;
            ratings.intensity //= intensityPenalty;
            ratings.nausea //= nauseaPenalty;
    def ride_ratings_apply_max_negative_g_penalty(ratings, maxMaxNegativeVerticalG, excitementPenalty, intensityPenalty, nauseaPenalty):
        if vars['max_negative_vertical_g'] >= maxMaxNegativeVerticalG:
            ratings.excitement //= excitementPenalty;
            ratings.intensity //= intensityPenalty;
            ratings.nausea //= nauseaPenalty;
    def ride_ratings_apply_first_length_penalty(ratings, minFirstLength, excitementPenalty, intensityPenalty, nauseaPenalty):
        if vars['SegmentLength'] < minFirstLength:
            ratings.excitement //= excitementPenalty;
            ratings.intensity //= intensityPenalty;
            ratings.nausea //= nauseaPenalty;
    def ride_ratings_apply_num_drops_penalty(ratings, minNumDrops, excitementPenalty, intensityPenalty, nauseaPenalty):
        if ((vars['drops'] & 0x3F) < minNumDrops):
            ratings.excitement //= excitementPenalty;
            ratings.intensity //= intensityPenalty;
            ratings.nausea //= nauseaPenalty;
    def ride_ratings_apply_excessive_lateral_g_penalty(ratings, excitementMultiplier, intensityMultiplier, nauseaMultiplier):
        def ride_ratings_get_excessive_lateral_g_penalty():
            result = Ratings()
            if (vars['max_lateral_g'] > FIXED_2DP(2, 80)):
                result.intensity = FIXED_2DP(3, 75);
                result.nausea = FIXED_2DP(2, 00);

            if (vars['max_lateral_g'] > FIXED_2DP(3, 10)):
                # Remove half of the ride_ratings_get_gforce_ratings
                result.excitement = (vars['max_positive_vertical_g'] * 5242) >> 16;

                # Apply maximum negative G force factor
                gforce = clamp_int16(vars['max_negative_vertical_g'])
                result.excitement += (clamp_int16(clamp(gforce, -FIXED_2DP(2, 50), FIXED_2DP(0, 00))) * -15728) >> 16;

                # Apply lateral G force factor
                result.excitement += (clamp_int16(min(FIXED_2DP(1, 50), vars['max_lateral_g'])) * 26214) >> 16;

                # Remove half of the ride_ratings_get_gforce_ratings
                result.excitement //= 2;
                result.excitement *= -1;
                result.intensity = FIXED_2DP(12, 25);
                result.nausea = FIXED_2DP(6, 00);
            return result;
        subRating = ride_ratings_get_excessive_lateral_g_penalty();
        ride_ratings_add(
            ratings, (subRating.excitement * excitementMultiplier) >> 16, (subRating.intensity * intensityMultiplier) >> 16,
            (subRating.nausea * nauseaMultiplier) >> 16);
    def ride_ratings_apply_intensity_penalty(ratings):
        intensityBounds = [ 1000, 1100, 1200, 1320, 1450 ];
        excitement = ratings.excitement;
        for intensityBound in intensityBounds:
            if (ratings.intensity >= intensityBound):
                excitement -= excitement // 4;
        ratings.excitement = excitement;
    def ride_ratings_apply_adjustments(ratings):
        # Apply ride entry multipliers
        # 52, 33, 8
        #ride_ratings_add(
        #    ratings, ((ratings.excitement) * 52) >> 7,
        #    ((ratings.intensity) * 33) >> 7,
        #    ((ratings.nausea) * 8) >> 7);

        # Apply total air time
        excitementModifier = vars['total_air_time'] // 8;
        nauseaModifier = vars['total_air_time'] // 16;

        ride_ratings_add(ratings, excitementModifier, 0, nauseaModifier);

    def ride_ratings_apply_proximity(ratings, vars, excitementMultiplier):
        def ride_ratings_get_proximity_score(vars):
            def get_proximity_score_helper_1(x, max_, multiplier):
                return (min(x, max_) * multiplier) >> 16;
            def get_proximity_score_helper_2(x, additionIfNotZero, max_, multiplier):
                result = x;
                if (result != 0):
                    result += additionIfNotZero;
                return (min(result, max_) * multiplier) >> 16;
            def get_proximity_score_helper_3(x, resultIfNotZero):
                return 0 if x == 0 else resultIfNotZero;
            
            scores = vars['ProximityScores']
            vars['prox_scores'] = sum(scores)

            result = 0;
            #result += get_proximity_score_helper_1(scores[PROXIMITY_WATER_OVER], 60, 0x00AAAA);
            #result += get_proximity_score_helper_1(scores[PROXIMITY_WATER_TOUCH], 22, 0x0245D1);
            #result += get_proximity_score_helper_1(scores[PROXIMITY_WATER_LOW], 10, 0x020000);
            #result += get_proximity_score_helper_1(scores[PROXIMITY_WATER_HIGH], 40, 0x00A000);
            result += get_proximity_score_helper_1(scores[PROXIMITY_SURFACE_TOUCH], 70, 0x01B6DB);
            #result += get_proximity_score_helper_1(scores[PROXIMITY_QUEUE_PATH_OVER] + 8, 12, 0x064000);
            #result += get_proximity_score_helper_3(scores[PROXIMITY_QUEUE_PATH_TOUCH_ABOVE], 40);
            #result += get_proximity_score_helper_3(scores[PROXIMITY_QUEUE_PATH_TOUCH_UNDER], 45);
            #result += get_proximity_score_helper_2(scores[PROXIMITY_PATH_TOUCH_ABOVE], 10, 20, 0x03C000);
            #result += get_proximity_score_helper_2(scores[PROXIMITY_PATH_TOUCH_UNDER], 10, 20, 0x044000);
            result += get_proximity_score_helper_2(scores[PROXIMITY_OWN_TRACK_TOUCH_ABOVE], 10, 15, 0x035555);
            result += get_proximity_score_helper_1(scores[PROXIMITY_OWN_TRACK_CLOSE_ABOVE], 5, 0x060000);
            #result += get_proximity_score_helper_2(scores[PROXIMITY_FOREIGN_TRACK_ABOVE_OR_BELOW], 10, 15, 0x02AAAA);
            #result += get_proximity_score_helper_2(scores[PROXIMITY_FOREIGN_TRACK_TOUCH_ABOVE], 10, 15, 0x04AAAA);
            #result += get_proximity_score_helper_1(scores[PROXIMITY_FOREIGN_TRACK_CLOSE_ABOVE], 5, 0x090000);
            #result += get_proximity_score_helper_1(scores[PROXIMITY_SCENERY_SIDE_BELOW], 35, 0x016DB6);
            #result += get_proximity_score_helper_1(scores[PROXIMITY_SCENERY_SIDE_ABOVE], 35, 0x00DB6D);
            result += get_proximity_score_helper_3(scores[PROXIMITY_OWN_STATION_TOUCH_ABOVE], 55);
            result += get_proximity_score_helper_3(scores[PROXIMITY_OWN_STATION_CLOSE_ABOVE], 25);
            result += get_proximity_score_helper_2(scores[PROXIMITY_TRACK_THROUGH_VERTICAL_LOOP], 4, 6, 0x140000);
            #result += get_proximity_score_helper_2(scores[PROXIMITY_PATH_TROUGH_VERTICAL_LOOP], 4, 6, 0x0F0000);
            result += get_proximity_score_helper_3(scores[PROXIMITY_INTERSECTING_VERTICAL_LOOP], 100);
            result += get_proximity_score_helper_2(scores[PROXIMITY_THROUGH_VERTICAL_LOOP], 4, 6, 0x0A0000);
            #result += get_proximity_score_helper_2(scores[PROXIMITY_PATH_SIDE_CLOSE], 10, 20, 0x01C000);
            #result += get_proximity_score_helper_2(scores[PROXIMITY_FOREIGN_TRACK_SIDE_CLOSE], 10, 20, 0x024000);
            ###result += get_proximity_score_helper_2(scores[PROXIMITY_SURFACE_SIDE_CLOSE], 10, 20, 0x028000);
            return result;
        ride_ratings_add(ratings, (ride_ratings_get_proximity_score(vars) * excitementMultiplier) >> 16, 0, 0);

    x = 1
    
    ratings = Ratings(RIDE_RATING(3, 20), RIDE_RATING(2, 60), RIDE_RATING(2, 00))
    
    rating_funcs = {
        ride_ratings_apply_length: (6000, 873),
        #ride_ratings_apply_synchronisation: (RIDE_RATING(0, 40), RIDE_RATING(0, 05)),
        ride_ratings_apply_train_length: (187245, ),
        ride_ratings_apply_max_speed: (44281, 88562, 35424),
        ride_ratings_apply_average_speed: (364088, 655360),
        ride_ratings_apply_duration: (150, 26214),
        ride_ratings_apply_gforces: (40960, 34555, 49648),
        ride_ratings_apply_turns: (26749, 43458, 45749),
        ride_ratings_apply_drops: (40777, 46811, 49152),
        #ride_ratings_apply_sheltered_ratings: (16705, 30583, 35108),
        ride_ratings_apply_proximity: (vars, 22367), # TODO
        #ride_ratings_apply_scenery: (11155, ),
        ride_ratings_apply_highest_drop_height_penalty: (12, 2, 2, 2),
        ride_ratings_apply_max_speed_penalty: (0xA0000, 2, 2, 2),
        ride_ratings_apply_max_negative_g_penalty: (FIXED_2DP(0, 10), 2, 2, 2),
        ride_ratings_apply_first_length_penalty: (0x1720000, 2, 2, 2),
        ride_ratings_apply_num_drops_penalty: (2, 2, 2, 2),
        ride_ratings_apply_excessive_lateral_g_penalty: (40960, 34555, 49648),
        ride_ratings_apply_intensity_penalty: tuple(),
        ride_ratings_apply_adjustments: tuple(),
    }
    
    rating_contribution_per_func = {}
    for func, args in rating_funcs.items():
        #args = (ratings, ) + args
        
        cur_ratings = Ratings(ratings.excitement, ratings.intensity, ratings.nausea)
        func(ratings, *args)
        delta_ratings = Ratings(ratings.excitement - cur_ratings.excitement, ratings.intensity - cur_ratings.intensity, ratings.nausea - cur_ratings.nausea)
        
        rating_contribution_per_func[func] = delta_ratings
        
        if verbose:
            print(x, delta_ratings, str(func).replace("function ride_ratings_calculate_wooden_roller_coaster.<locals>.ride_ratings_apply_", ""))
            x += 1

    if verbose: print("avg:", sum(vars['speeds']) // vars['SegmentTime'] if vars['SegmentTime'] > 0 else 0)
    if verbose: print("max:", vars['max_speed'])
    if verbose: print("invs:", vars['inversions'])
    if verbose: print("seg length", vars['SegmentLength'])

    #ride->upkeep_cost = ride_compute_upkeep(state, ride);
    return ratings, rating_contribution_per_func

def ride_ratings_calculate_value(vars):
    value = (((vars['excitement'] * 52) * 32) >> 15) + (((vars['intensity'] * 33) * 32) >> 15) + (((vars['nausea'] * 8) * 32) >> 15);
    
    # age modifier - newly built
    value = (value * 3) / 2 + 0;
    
    vars['value'] = value

def ride_ratings_score_close_proximity_loops_helper(vars, col_d, inputTileElement, pt):
    s, segment, seg_name, seg_flags, v, base_z, clearance_z, quarters, block_index = inputTileElement
    if pt not in col_d:
        return
    for s_, segment_, seg_name_, seg_flags_, v_, base_z_, clearance_z_, quarters_, block_index_ in col_d[pt]:
        if s == s_:
            continue
        
        elementsAreAt90DegAngle = ((v.direction ^ v_.direction) & 1) != 0
        if (elementsAreAt90DegAngle):
            zDiff = base_z - base_z_ # todo: check?
            #zDiff = static_cast<int32_t>(tileElement->base_height) - static_cast<int32_t>(coordsElement.element->base_height);
            if (zDiff >= 0 and zDiff <= 16):
                proximity_score_increment(vars, PROXIMITY_TRACK_THROUGH_VERTICAL_LOOP);
                if seg_name in ["ELEM_LEFT_VERTICAL_LOOP", "ELEM_RIGHT_VERTICAL_LOOP"]:
                    proximity_score_increment(vars, PROXIMITY_INTERSECTING_VERTICAL_LOOP);

def calculate_proximity(vars, col_d):
    for pt_to_reserve, lst in col_d.items():
        for x in lst:
            s, segment, seg_name, seg_flags, v, base_z, clearance_z, quarters, block_index = x
            # ride_ratings_score_close_proximity
        
            # check if this piece is touching the bottom.
            if base_z == vars['min_z']:
                proximity_score_increment(vars, PROXIMITY_SURFACE_TOUCH);
        
            # check other pieces at same x,y coordinate (above/below)
            for s_, segment_, seg_name_, seg_flags_, v_, base_z_, clearance_z_, quarters_, block_index_ in lst:
                if s == s_:
                    continue
                if seg_name_ in ["ELEM_LEFT_VERTICAL_LOOP", "ELEM_RIGHT_VERTICAL_LOOP"]:
                    if block_index_ in [3, 6]:
                        if base_z_ - clearance_z <= 10:
                            proximity_score_increment(vars, PROXIMITY_THROUGH_VERTICAL_LOOP);

                if clearance_z_ == base_z:
                    proximity_score_increment(vars, PROXIMITY_OWN_TRACK_TOUCH_ABOVE);
                    if 'STATION' in seg_name_:
                        proximity_score_increment(vars, PROXIMITY_OWN_STATION_TOUCH_ABOVE);
                
                if clearance_z_ + 2 <= base_z:
                    if clearance_z_ + 10 >= base_z:
                        proximity_score_increment(vars, PROXIMITY_OWN_TRACK_CLOSE_ABOVE);
                        if 'STATION' in seg_name_:
                            proximity_score_increment(vars, PROXIMITY_OWN_STATION_CLOSE_ABOVE);
                
                if clearance_z == base_z_:
                    proximity_score_increment(vars, PROXIMITY_OWN_TRACK_TOUCH_ABOVE);
                    if 'STATION' in seg_name_:
                        proximity_score_increment(vars, PROXIMITY_OWN_STATION_TOUCH_ABOVE);
                
                if clearance_z + 2 <= base_z_:
                    if clearance_z + 10 >= base_z_:
                        proximity_score_increment(vars, PROXIMITY_OWN_TRACK_CLOSE_ABOVE);
                        if 'STATION' in seg_name_:
                            proximity_score_increment(vars, PROXIMITY_OWN_STATION_CLOSE_ABOVE);

            #direction = v.direction
            #ride_ratings_score_close_proximity_in_direction(vars, col_d, x, pt_to_reserve, (direction + 1) & 3);
            #ride_ratings_score_close_proximity_in_direction(vars, col_d, x, pt_to_reserve, (direction - 1) & 3);
            
            # ride_ratings_score_close_proximity_loops
            if seg_name in ["ELEM_LEFT_VERTICAL_LOOP", "ELEM_RIGHT_VERTICAL_LOOP"]:
                ride_ratings_score_close_proximity_loops_helper(vars, col_d, x, pt_to_reserve)
                ride_ratings_score_close_proximity_loops_helper(vars, col_d, x, Point(pt_to_reserve[0], pt_to_reserve[1]) + CoordsDirectionDelta[v.direction])

def ride_ratings_calc(vars, col_d, verbose=False):
    # proximity
    calculate_proximity(vars, col_d)
    
    ratings, rating_contribution_per_func = ride_ratings_calculate_wooden_roller_coaster(vars, verbose=verbose)
    vars['excitement'] = ratings.excitement
    vars['intensity'] = ratings.intensity
    vars['nausea'] = ratings.nausea
    vars['rating_contribution_per_func'] = rating_contribution_per_func
    
    ride_ratings_calculate_value(vars)

SPECIAL_FLAGS = {
    "ELEM_BEGIN_STATION": 1,
    "ELEM_MIDDLE_STATION": 1,
    "ELEM_END_STATION": 1,
    "ELEM_ON_RIDE_PHOTO": 2,
    "ELEM_BLOCK_BRAKES": 3,
    "ELEM_WATER_SPLASH": 4,
}

MAX_SZ = (300,)*3

def _track_grid_workspace(elements, start_v, grid_bound):
    """Allocate room for every track point and its endpoint-centered crop."""
    v = Vector(start_v)
    points = [v.pt.tuple()]
    for segment in elements:
        reserved, _ = get_pts_to_reserve(segment[0], v)
        points.extend((pt.x, pt.y, base_z) for pt, base_z, *_ in reserved)
        _advance_segment_vector(v, segment[0])

    shape, origin = [], []
    for coordinates, crop in zip(zip(*points), grid_bound):
        start = min(coordinates) - crop//2
        end = max(coordinates) + crop - crop//2
        shape.append(end - start)
        origin.append(-start)
    return tuple(shape), tuple(origin)

def _extract_centered_grid(arr, center_xyz, grid_bound):
    slices = []
    pad_width = []
    for axis, (center, size, limit) in enumerate(zip(center_xyz, grid_bound, arr.shape)):
        before = size // 2
        after = size - before
        start = center - before
        end = center + after

        clipped_start = max(0, start)
        clipped_end = min(limit, end)
        slices.append(slice(clipped_start, clipped_end))
        pad_width.append((clipped_start - start, end - clipped_end))

    square = arr[tuple(slices)]
    if any(before_pad or after_pad for before_pad, after_pad in pad_width):
        square = np.pad(square, pad_width, mode="constant", constant_values=0)
    assert square.shape == grid_bound, (square.shape, grid_bound, center_xyz)
    return square

def form_grids(
    col_data,
    grid_bound,
    existing=None,
    extra_grid_channel=None,
    grid_workspace=None,
):
    assert extra_grid_channel in {
        None,
        "piece_identity",
        "track_order",
        "piece_identity_track_order",
    }, (
        extra_grid_channel
    )
    if grid_workspace is None:
        shape, origin = MAX_SZ, tuple(size//2 for size in MAX_SZ)
    else:
        shape, origin = grid_workspace
    if existing is None:
        grid = np.zeros(shape, dtype=np.uint8)
        chain_lift = np.zeros(shape, dtype=np.uint8)
        vangle_start = np.zeros(shape, dtype=np.uint8)
        vangle_end = np.zeros(shape, dtype=np.uint8)
        bank_start = np.zeros(shape, dtype=np.uint8)
        bank_end = np.zeros(shape, dtype=np.uint8)
        special_flags = np.zeros(shape, dtype=np.uint8)
        brakes = np.zeros(shape, dtype=np.uint8)
        piece_identity = (
            np.zeros(shape, dtype=np.uint8)
            if extra_grid_channel is not None
            else None
        )
        track_order = (
            np.zeros(shape, dtype=np.uint8)
            if extra_grid_channel is not None
            else None
        )
        start_p = -1
    else:
        if extra_grid_channel is None:
            (
                grid,
                chain_lift,
                vangle_start,
                vangle_end,
                bank_start,
                bank_end,
                special_flags,
                brakes,
                start_p,
            ) = existing
            piece_identity = None
            track_order = None
        else:
            (
                grid,
                chain_lift,
                vangle_start,
                vangle_end,
                bank_start,
                bank_end,
                special_flags,
                brakes,
                piece_identity,
                track_order,
                start_p,
            ) = existing

    for p, pt_dict in col_data.points.items():
        if p < start_p:
            continue
        #pt_dict['speed'], pt_dict['gfL'], pt_dict['gfV'] = col_data.speed_mph, col_data.gfL, col_data.gfV
        #pt_dicts.append(pt_dict)
        
        ox, oy, oz = pt_dict['pt'].tuple()
        x, y, z = ox + origin[0], oy + origin[1], oz + origin[2]
        if min(x, y, z) < 0:
            raise IndexError(f"Track point {(ox, oy, oz)} outside grid workspace")
        
        defn = pt_dict['def']
        grid[x, y, z] = 1
        chain_lift[x, y, z] = 1 if pt_dict['seg_flags'] & CHAIN_LIFT_FLAGS else 0
        assert defn.vangle_start in VANGLE_MAPPING, str(pt_dict)
        vangle_start[x, y, z] = VANGLE_MAPPING[defn.vangle_start]
        assert defn.vangle_end in VANGLE_MAPPING, str(pt_dict)
        vangle_end[x, y, z] = VANGLE_MAPPING[defn.vangle_end]
        bank_start[x, y, z] = BANK_MAPPING[defn.bank_start]
        bank_end[x, y, z] = BANK_MAPPING[defn.bank_end]
        special_flags[x, y, z] = SPECIAL_FLAGS.get(pt_dict['seg_name'], 0)
        brakes[x, y, z] = pt_dict['seg_flags'] if pt_dict['seg_name'] == "ELEM_BRAKES" else 0
        if piece_identity is not None:
            piece_identity[x, y, z] = (
                int(pt_dict["block_piece_index"])
                if "block_piece_index" in pt_dict
                else 0
            )
        if track_order is not None:
            track_order[x, y, z] = 1 + int(
                round(254 * min(max(int(p), 0), 499) / 499)
            )

        pt_dict['speed'], pt_dict['gfL'], pt_dict['gfV'] = col_data.speed_mph, col_data.gfL, col_data.gfV

    num_coords = np.array([len(col_data.points)/500], dtype=np.float32)
    speed = np.array([max(-1, min(1, col_data.speed_mph/200))], dtype=np.float32)
    station_rel_height = np.array([max(-1, min(1, oz/140))], dtype=np.float32)

    assert 0 <= num_coords[0] <= 1
    assert -1 <= speed[0] <= 1, speed[0]*200
    
    # constrain to grid_bound, copy and add to grids list.
    
    squares = [] #***3D***
    for arr in (grid, chain_lift, vangle_start, vangle_end, bank_start, bank_end, special_flags, brakes):
        squares.append(_extract_centered_grid(arr, (x, y, z), grid_bound))
    if extra_grid_channel in {"piece_identity", "piece_identity_track_order"}:
        assert piece_identity is not None
        squares.append(
            _extract_centered_grid(piece_identity, (x, y, z), grid_bound)
        )
    if extra_grid_channel in {"track_order", "piece_identity_track_order"}:
        assert track_order is not None
        squares.append(
            _extract_centered_grid(track_order, (x, y, z), grid_bound)
        )
    
    arrs = {
        'grid_obs': np.stack(squares, axis=-1).astype(np.uint8, copy=False),
        'num_coords': num_coords,
        'speed': speed,
        'station_rel_height': station_rel_height,
    }

    if extra_grid_channel is None:
        existing = (
            grid,
            chain_lift,
            vangle_start,
            vangle_end,
            bank_start,
            bank_end,
            special_flags,
            brakes,
            p,
        )
    else:
        existing = (
            grid,
            chain_lift,
            vangle_start,
            vangle_end,
            bank_start,
            bank_end,
            special_flags,
            brakes,
            piece_identity,
            track_order,
            p,
        )
    return arrs, existing

def append_block_piece_spatial_point(col_data, new_point, expected_point_index=None):
    """Return a collision snapshot with one additional partial-segment point."""
    snapshot = col_data.copy()
    point_index = int(snapshot.cur_p)
    if expected_point_index is not None:
        assert point_index == int(expected_point_index), (
            point_index,
            expected_point_index,
        )
    point_copy = dict(new_point)
    snapshot.points[point_index] = point_copy
    snapshot.new_points = [(point_index, point_copy)]
    snapshot.cur_p = point_index + 1
    return snapshot

def get_collisions(elements, coords=[], speeds=[], gfv=[], gfl=[], grids=[], verbose=True, skip_flat=False, stop_early=False, make_grids=False, grid_bound=None, piece_based=False, target_values=None, target_size=None, target_max_track_coords=None, target_start_point=None, target_feature_ranges=None, last_piece_features=None, use_openrct_vehicle_physics=False, grid_transform=None, extra_grid_channel=None):
    from target_features import compute_normalized_target_feature_vector

    col_data = CollisionData.new(use_openrct_vehicle_physics=use_openrct_vehicle_physics)
    ct = 0
    cols = []
        
    pt_dicts = []
    work_mats = None
    grid_options = {}
    if extra_grid_channel is not None:
        grid_options["extra_grid_channel"] = extra_grid_channel
    if make_grids and not stop_early and isinstance(elements, (list, tuple)):
        grid_options["grid_workspace"] = _track_grid_workspace(elements, col_data.v, grid_bound)
    for s, segment in enumerate(elements):
        previous_col_data = col_data
        col_data = get_collision_for_segment(segment, col_data, verbose=verbose, skip_flat=skip_flat, stop_early=stop_early)

        num_blocks = len(TRACK_BLOCKS[segment[0]])
        if make_grids and piece_based:
            block_pieces = TRACK_BLOCK_TO_BLOCK_PIECES[segment[0]]
            assert len(block_pieces) == num_blocks, (
                SEGMENTS[segment[0]],
                len(block_pieces),
                num_blocks,
            )
            assert len(col_data.new_points) == num_blocks - 1, (
                SEGMENTS[segment[0]],
                len(col_data.new_points),
                num_blocks,
            )
            partial_col_data = previous_col_data
            new_point_offset = 0
            for block_piece in block_pieces:
                if block_piece.ending_piece:
                    spatial_col_data = col_data
                else:
                    point_index, new_point = col_data.new_points[new_point_offset]
                    partial_col_data = append_block_piece_spatial_point(
                        partial_col_data,
                        new_point,
                        expected_point_index=point_index,
                    )
                    spatial_col_data = partial_col_data
                    new_point_offset += 1

                arrs, work_mats = form_grids(spatial_col_data, grid_bound, work_mats, **grid_options)
                grids.append(grid_transform(arrs) if grid_transform is not None else arrs)
                if last_piece_features is not None:
                    last_piece_features.append(
                        featurize_last_track_piece(
                            block_piece,
                            spatial_col_data.v.direction,
                        )
                    )
                gfv.append(spatial_col_data.gfV)
                gfl.append(spatial_col_data.gfL)
                speeds.append(spatial_col_data.speed_mph)
                if target_values is not None:
                    target_values.append(
                        compute_normalized_target_feature_vector(
                            spatial_col_data,
                            size=target_size,
                            max_track_coords=target_max_track_coords,
                            start_point=target_start_point,
                            feature_ranges=target_feature_ranges,
                        )
                    )
            assert new_point_offset == len(col_data.new_points), (
                new_point_offset,
                len(col_data.new_points),
            )
        elif make_grids:
            arrs, work_mats = form_grids(col_data, grid_bound, work_mats, **grid_options)
            grids.append(grid_transform(arrs) if grid_transform is not None else arrs)
            if last_piece_features is not None:
                last_piece_features.append(
                    featurize_last_track_piece(segment, col_data.v.direction)
                )

        coords.append((col_data.v.pt.x, col_data.v.pt.y, col_data.v.pt.z))

        if not (make_grids and piece_based):
            if piece_based:
                # Generation advances physics only when the segment's ending
                # block is placed. Its prefixes still observe the prior state.
                gfv.extend([previous_col_data.gfV] * (num_blocks - 1))
                gfl.extend([previous_col_data.gfL] * (num_blocks - 1))
                speeds.extend([previous_col_data.speed_mph] * (num_blocks - 1))
                gfv.append(col_data.gfV)
                gfl.append(col_data.gfL)
                speeds.append(col_data.speed_mph)
            else:
                gfv.append(col_data.gfV)
                gfl.append(col_data.gfL)
                speeds.append(col_data.speed_mph)
        if target_values is not None and not (make_grids and piece_based):
            normalized_targets = compute_normalized_target_feature_vector(
                col_data,
                size=target_size,
                max_track_coords=target_max_track_coords,
                start_point=target_start_point,
                feature_ranges=target_feature_ranges,
            )
            if piece_based:
                previous_targets = compute_normalized_target_feature_vector(
                    previous_col_data,
                    size=target_size,
                    max_track_coords=target_max_track_coords,
                    start_point=target_start_point,
                    feature_ranges=target_feature_ranges,
                )
                target_values.extend([previous_targets.copy() for _ in range(num_blocks - 1)])
                target_values.append(normalized_targets.copy())
            else:
                target_values.append(normalized_targets.copy())
        if col_data.collided:
            ct += 1
            cols.append(s)
            if verbose: print("Collision:", col_data.err_msg)
            if stop_early:
                if verbose: print("Stopping early")
                break
            col_data.collided = False
        if s > 0:
            track_def1, track_def2 = TRACK_DEFINITIONS[elements[s-1][0]], TRACK_DEFINITIONS[segment[0]]
            assert (track_def1.vangle_end, track_def1.bank_end) == (track_def2.vangle_start, track_def2.bank_start)
        #input()
    
    if verbose and len(cols) > 0:
        print("cols:", cols)
    return ct, col_data, list(col_data.points.values())

def plot_arr(name, matrix):
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    
    matrix = matrix[45:75, 45:70, 49:75]

    uniques = list(np.unique(matrix))
    uniques.remove(0)
    colors = mpl.colormaps['brg'](np.linspace(0, 1, len(uniques)))
    markers = {BANK_MAPPING[TRACK_BANK_NONE]: 's', BANK_MAPPING[TRACK_BANK_LEFT]: '<', BANK_MAPPING[TRACK_BANK_RIGHT]: '>'}
    for i, val in enumerate(uniques):
        x, y, z = np.where(matrix == val)
        ax.scatter(x, y, z, color=colors[i], marker=markers[val] if 'bank' in name else 's', s=12, label=val)      
    
    ax.set_xlabel('X axis')
    ax.set_ylabel('Y axis')
    ax.set_zlabel('Z axis')
    ax.set_xlim([0, matrix.shape[0]])
    ax.set_ylim([0, matrix.shape[1]])
    ax.set_zlim([0, matrix.shape[2]])
    plt.title(name)
    #plt.legend()

    if not os.path.exists('plots'):
        os.makedirs('plots')
    plt.show()
    #plt.savefig(f'./plots/{name}.pdf')
    plt.close()

if __name__ == "__main__":
    from track.track_dataset import load_tracks
    from track.track_io import load_track
    #'''
    for track in glob("/Users/jcampbell/Projects/Research/tracknet/novelty_test_tracks/*.td9"):
        fname = track.split('/')[-1][:-4]
        track = load_track(track) 
        #if track.name != "Jak Rabbit":
        #    continue
        print("\n\n\n\n\n\n", track.name)
        print(track.lift_hill_speed)
        grids = []
        ct, _, pt_dicts = get_collisions(track.elements, verbose=False, skip_flat=True, make_grids=True, grid_bound=(100, 100, 100), grids=grids) #stop_early=True)
        
        with open(f'novelty_test_tracks/{fname}.txt', 'w') as f:
            for p in pt_dicts:
                print(p)
                name, pt, defn = p['seg_name'], p['pt'], p['def']
                speed, gfL, gfV = p['speed'], p['gfL'], p['gfV']
                f.write(f"{name} {pt} {defn} {round(speed, 2)} {round(gfL, 2)} {round(gfV, 2)}\n")
        #ct, _ = get_collisions(track.elements, verbose=False, skip_flat=True, grids=grids) #stop_early=True)
        
        #final_grid_obs = grids[-1]['grid_obs']
        #names = ['grid', 'chain_lift', 'vangle_start', 'vangle_end', 'bank_start', 'bank_end', 'special_flags', 'brakes']
        #for i in range(final_grid_obs.shape[-1]):
        #    arr = final_grid_obs[:, :, :, i]
        #    plot_arr(names[i], arr)

        if ct > 0:
            print(track.name, ct)
    #'''
    input('done')
    
    # update collision data for certain tracks and store data...
    for result_track_dir in glob("./shots/*/"):
        
        cols_fname = result_track_dir[:-1] + "_cols.dll"
        if os.path.exists(cols_fname):
            final_col_datas = dill.load(open(cols_fname, 'rb'))
            for data in final_col_datas:
                ride_ratings_calc(data._vars, data.col_d, verbose=False)
            dill.dump(final_col_datas, open(cols_fname, 'wb'))
            continue
        
        name_pattern = f'{result_track_dir}/*__*.td9'
        if "Dataset_n232avg_l(40,16)avg_h35avg" in result_track_dir:
            name_pattern = f'{result_track_dir}/*.td9'
        tracks = list(enumerate(list(glob(name_pattern))))
        print(result_track_dir)
        for t, track_file in tqdm(tracks):
            track = load_track(track_file)
            
            col_data_file = track_file.replace(".td9", "_coldatas.dl")
            assert os.path.exists(col_data_file)
            col_datas = dill.load(open(col_data_file, 'rb'))
            ride_ratings_calc(col_datas[-1]._vars, col_datas[-1].col_d, verbose=False)
            dill.dump(col_datas, open(col_data_file, 'wb'))
