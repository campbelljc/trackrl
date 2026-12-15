# trackrl

import os
import sys
import random
import traceback
from array import array
from collections import defaultdict, namedtuple, OrderedDict

import dill
import json
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
from gymnasium.spaces import Box, Dict, Discrete
np.set_printoptions(threshold=sys.maxsize)

from track.track_encoding import get_elmt_mapping
from track.track_dataset import load_generated_track_template
from track.track_io import save_track
from collisions import *
from map_support import *
from gen_envs.targets import *
from openrct2.segments import *
from paths import DEFAULT_LOG_DIR, RCT2_TRACKS_DIR, STARTING_SCENARIO_PATH
from gen_envs.utils import coords_to_centered_crop

MAX_SPEED = 100
MAX_VALUE = 5

NON_BANNABLE_PIECES = [
    "ELEM_FLAT", "ELEM_END_STATION", "ELEM_MIDDLE_STATION", "ELEM_BEGIN_STATION",
    "ELEM_FLAT_TO_25_DEG_UP", "ELEM_25_DEG_UP", "ELEM_25_DEG_UP_TO_FLAT",
    "ELEM_FLAT_TO_25_DEG_DOWN", "ELEM_25_DEG_DOWN", "ELEM_25_DEG_DOWN_TO_FLAT",
]
BANNABLE_PIECES = [(i, s) for i, s in enumerate(SEGMENTS) if s not in NON_BANNABLE_PIECES]

class BaseCoasterEnv(gym.Env):
    num_actions = len(BLOCK_PIECES)+1
    def __init__(self, config):
        if hasattr(config, 'worker_index'):
            self.worker_index = config.worker_index
            random.seed(config.worker_index)
            print("Setting seed for worker", self.worker_index)
        elif 'worker_index' in config:
            self.worker_index = config['worker_index']
            random.seed(config['worker_index'])
            print("Setting seed for worker", self.worker_index)
        else:
            self.worker_index = None
        if config.get('training_seed') is not None:
            vector_index = config.vector_index if hasattr(config, 'vector_index') else config.get('vector_index', 0)
            worker_seed = int(np.random.SeedSequence([
                config['training_seed'], self.worker_index or 0, vector_index,
            ]).generate_state(1)[0])
            random.seed(worker_seed)
            np.random.seed(worker_seed)
        self.log_dir = config.get("log_dir", DEFAULT_LOG_DIR)
        self.raw_norm_log_interval = int(config.get("raw_norm_log_interval", 0) or 0)
        
        self.cur_episode = 0
        self.size = config['size']
        if type(self.size) is int:
            self.size = (self.size,)*3
        else:
            assert self.size is None or len(self.size) == 3
        self.piece_based = config.get('piece_based', False)
        self.elmt_mapping = config.get('elmt_mapping', get_elmt_mapping())
        if self.piece_based:
            self.base_num_actions = len(BLOCK_PIECES) + 1
        else:
            self.base_num_actions = len(self.elmt_mapping) + 1
        self.explicit_backtrack_action = bool(config.get("explicit_backtrack_action", False))
        self.backtrack_action_index = self.base_num_actions if self.explicit_backtrack_action else None
        self.num_actions = self.base_num_actions + (1 if self.explicit_backtrack_action else 0)
        self.backtrack_action_penalty = float(config.get("backtrack_action_penalty", 0.05))
        self.limit_flats = config.get("limit_flats", False)
        self.limit_intensity = config.get("limit_intensity", False)
        self.bounded = config.get("bounded", True)
        self.max_track_coords = config.get('max_track_coords', 232)
        self.elmt_mapping_inv = {v: k for k, v in self.elmt_mapping.items()}
        self.dataset_test = config.get('dataset_test', False)
        self.prefer_no_chain_lift = config.get('prefer_no_chain_lift', True)
        self.chain_lift_flat_continuation = bool(config.get("chain_lift_flat_continuation", False))
        self.validate_speed_preview_transitions = bool(config.get("validate_speed_preview_transitions", False))
        self.use_openrct_vehicle_physics = bool(config.get("use_openrct_vehicle_physics", False))
        self.verbose = config.get("verbose", False)
        default_max_backtracks = 400 if self.piece_based else 1000
        self.max_backtracks = int(config.get("max_backtracks", default_max_backtracks))
        self.max_state_cache = config.get("max_state_cache", 20000)
        self.random_invalid_pieces = config.get("random_invalid_pieces", False)
        self.learned_end = bool(config.get("learned_end", False))
        self.strict_station_return = bool(config.get("strict_station_return", False))
        self.visualize = config.get("visualize", False)
        if self.visualize:
            self.track_template = load_generated_track_template()
            
            if hasattr(config, 'worker_index'):
                starting_port = str(5545 + config.worker_index*4 + config.vector_index*2)
            elif 'worker_index' in config:
                if 'vector_index' not in config:
                    config['vector_index'] = 0
                starting_port = str(5545 + config['worker_index']*4 + config['vector_index']*2)
            else:
                starting_port = '5545'
            self.starting_port = starting_port

            from bridge import Bridge
            self.bridge = Bridge(starting_port, headless=False)
            self.bridge.bind()
            self.bridge.start()
            self.starting_map = get_starting_map_from_park(self.bridge, STARTING_SCENARIO_PATH)

    def get_starting_map(self):
        self.map_size = (63, 63)
        starting_map = np.zeros(self.map_size)
        occupied_map = np.zeros(self.map_size)
        
        # get paths
        #self.bridge.send_action('unpause')
        message = self.bridge.send_action("get_starting_map_info")
        #self.bridge.send_action('pause')
        message = json.loads(message)
        #pprint(message)
        xs, ys = [], []
        #for coord in message['paths'] + message['ride_entrances'] + message['shops']:
        for coord in message['positions']:
            xs.append(int(coord['x']))
            ys.append(int(coord['y']))
        min_xs, min_ys, max_xs, max_ys = min(xs), min(ys), max(xs), max(ys)
        size_y, size_x = max_ys-min_ys+1, max_xs-min_xs+1
        dx, dy = min_xs, min_ys
        print("park size from owned positions:", size_y, size_x)

        xs, ys = [], []
        for coord in message['paths']:
            if not coord['surface_owned']:
                continue
            xs.append(int(coord['x']))
            ys.append(int(coord['y']))

        if size_y > self.map_size[0] or size_x > self.map_size[1]:
            min_xs, min_ys, max_xs, max_ys = min(xs), min(ys), max(xs), max(ys)
            min_xs, min_ys, max_xs, max_ys = min_xs-10, min_ys-10, max_xs+10, max_ys+10
            size_y_, size_x_ = max_ys-min_ys+1, max_xs-min_xs+1
            print("park size from paths with padding:", size_y_, size_x_)
            if size_y_*size_x_ < size_y*size_x or (size_y > self.map_size[0] and size_y_ <= self.map_size[0]) or (size_x > self.map_size[1] and size_x_ <= self.map_size[1]):
                size_y, size_x = size_y_, size_x_
                dx, dy = min_xs, min_ys
            
        assert size_y <= self.map_size[0] and size_x <= self.map_size[1], f"Map size for ({size_y}, {size_x}) is too large for the current model size ({self.map_size[0]}, {self.map_size[1]})"
        
        #paths = [(int(path['x'])-dx, int(path['y'])-dy) for path in message['paths']]
        #print(message['paths'])
        paths = []
        for path in message['paths']:
            if not coord['surface_owned']:
                continue
            x, y = int(path['x'])-dx, int(path['y'])-dy
            paths.append((y, x, int(path['queue']), int(path['z']), bool(path['is_sloped'])))
        #paths = [(int(path['y'])-dy, int(path['x'])-dx, int(path['queue']), int(path['z'], bool(path['is_sloped']))) for path in message['paths']]
        #print(paths)
        def normalize(value, min_old=1, max_old=200, min_new=0.10, max_new=1):
            normalized_value = ((value - min_old) / (max_old - min_old)) * (max_new - min_new) + min_new
            return normalized_value
        
        def get_elmt_num_for_ride_type(ride_type, ride_entry_name=''):
            #for elmt, ride_data in enumerate(self.ride_types):
            #    if ride_type == ride_data.ride_type and (ride_data.name not in ['RIDE_TYPE_FOOD_STALL', 'RIDE_TYPE_DRINK_STALL', 'RIDE_TYPE_SHOP'] or ride_entry_name == '' or ride_entry_name == ride_data.shop_name):
            #        return elmt
            return -1
        
        rides = defaultdict(list)
        total_num_rides = 0
        for entrance in message.get('ride_entrances', []):
            if entrance['entrance_type'] == 'entrance':
                total_num_rides += 1
            ride_type = get_elmt_num_for_ride_type(int(entrance['ride_type']))
            #print("finding for type", entrance['ride_type'], get_elmt_num_for_ride_type(int(entrance['ride_type'])))
            if ride_type == -1:
                continue
            
            x, y, z = int(entrance['x'])-dx, int(entrance['y'])-dy, int(entrance['z'])
            price = normalize(int(entrance['price']))
            #print('get_starting_map::entrance', entrance['price'], price)
            
            ride_index = int(entrance['ride_index'])
            entrance_type = entrance['entrance_type']
            direction = int(entrance['direction'])
            rides[ride_index].append((entrance_type, ride_type, price, direction, y, x, z))

        rides2 = {}
        for ride_index, (pos1, pos2) in rides.items():
            assert pos1[0] in ['entrance', 'exit']
            if pos1[0] == 'entrance':
                entrance_pos, exit_pos = pos1[-3:], pos2[-3:]
                entrance_dir, exit_dir = pos1[3], pos2[3]
            else:
                entrance_pos, exit_pos = pos2[-3:], pos1[-3:]
                entrance_dir, exit_dir = pos2[3], pos1[3]
            #print(f"Ride (index {ride_index}) with entrance {entrance_pos}, exit {exit_pos}, type {pos1[1]}")
            rides2[ride_index] = Ride(entrance_pos, exit_pos, pos1[1], pos1[2], entrance_dir=entrance_dir, exit_dir=exit_dir, track_dir=-1)
            #print("Ride found at", entrance_pos, entrance_pos[0]+dx, entrance_pos[1]+dy, "with type", self.ride_types[pos1[1]])
        
        shops = []
        for shop in message.get('shops', []):
            total_num_rides += 1

            ride_type = get_elmt_num_for_ride_type(int(shop['ride_type']), shop['entry_name'])
            if ride_type == -1:
                continue
            
            x, y, z = int(shop['x'])-dx, int(shop['y'])-dy, int(shop['z'])
            price = normalize(int(shop['price']))
            entry_name = shop['entry_name']
            #print('get_starting_map::shop', shop['price'], price)
            shops.append(Ride(entrance_pos=(y, x, z), exit_pos=None, ride_type=ride_type, price=price, entrance_dir=0, exit_dir=0, track_dir=-1, entry_name=entry_name))
            #print("Shop found at", (x, y), x+dx, y+dy, "with type", self.ride_types[ride_type])
        
        #all_ride_positions = set()
        for ride_pos in message.get('ride_positions', []):
            x, y, z = int(ride_pos['x'])-dx, int(ride_pos['y'])-dy, int(ride_pos['z'])
            ride_index = int(ride_pos['ride_index'])
            if y < 0 or x < 0:
                continue
            #all_ride_positions.add((y, x))
            if 'ride_type' not in ride_pos:
                print("no ride type in message?", ride_pos)
            ride_type = get_elmt_num_for_ride_type(int(ride_pos['ride_type']))
            if ride_type == -1:
                occupied_map[y, x] = 1

            if ride_index not in rides2:
                continue
            rides2[ride_index].positions.append((y, x))
            
            track_dir = int(ride_pos['track_dir'])
            rides2[ride_index].track_dir = track_dir
            #print("Setting track dir for ride", ride_index, "to", track_dir)
            #assert y > 0 and x > 0, (y, x)
        
        zs = np.zeros(self.map_size)
        all_owned_positions = set()
        owned_map = np.zeros(self.map_size)
        for pos in message['positions']:
            x, y = int(pos['x'])-dx, int(pos['y'])-dy
            #if y < 0 or x < 0:
            #    continue
            all_owned_positions.add((y, x))
            if 0 <= y < zs.shape[0] and 0 <= x < zs.shape[1]:
                owned_map[y, x] = 1
                zs[y, x] = int(pos['z'])

        for path in message['paths']:
            if not coord['surface_owned']:
                continue
            x, y, z = int(path['x'])-dx, int(path['y'])-dy, int(path['z'])
            zs[y, x] = z

        for ride_index, ride in rides2.items():
            assert len(ride.positions) > 0, f"No ride positions for ride index {ride_index} and type {ride.ride_type}"
        
        num_months = int(message['objective_num_months'])
        objective_num_guests = int(message['objective_num_guests'])
        free_park_entry = bool(message['free_entry'])
        
        return StartingMap(starting_map, dy, dx, paths, list(rides2.values()), shops, size_y, size_x, all_owned_positions, total_num_rides, occupied_map, num_months, objective_num_guests, free_park_entry, zs, owned_map)

    def _get_grid_bound(self):
        return self.size if self.bounded else None

    def _fix_action_mask(self):
        max_size = self._get_grid_bound()
        if self.piece_based:
            piece_tups = tuple(self.block_pieces[self.step_of_last_full_elements[-1]:]) # tuple of tuples
            self.valid_actions, self.chain_lifts = get_next_coordinate_validities(piece_tups, self.block_pieces[-1], self.track_elements_inv, self.col_data_of_last_full_piece, max_size=max_size, forbidden=self.failed_pieces.get(self._state_key(), set()), max_flats=10 if self.limit_flats else math.inf, start_v=self.col_datas[0].v, verbose=False, ignore_z=self.dataset_test, chain_lifts=self.chain_lifts.copy(), chain_lift_flat_continuation=self.chain_lift_flat_continuation, validate_speed_preview_transitions=self.validate_speed_preview_transitions)
        else:
            final_col_data = self.col_datas[-1]
            self.valid_actions = get_next_segment_validities(self.elmt_mapping, final_col_data, max_size=max_size, forbidden=self.failed_pieces.get(self._state_key(), set()), max_flats=10 if self.limit_flats else math.inf, start_v=self.col_datas[0].v, prefer_no_chain_lift=self.prefer_no_chain_lift, verbose=False, chain_lift_flat_continuation=self.chain_lift_flat_continuation)
        
        state = self._state_key() # tuple(self.track_elements) if not self.piece_based else tuple(self.block_pieces)
        #self.failed_pieces.setdefault(state, set())

        if state in self.prev_valid_actions:
            existing = self.prev_valid_actions[state]
            self.valid_actions = np.logical_and(existing, self.valid_actions)
        self.prev_valid_actions[state] = self.valid_actions.copy()
        if self.piece_based:
            self.prev_chain_lifts[state] = self.chain_lifts.copy()
        if self.explicit_backtrack_action:
            allow_backtrack = not self.valid_actions.any() and self._can_backtrack()
            self.valid_actions = np.append(self.valid_actions, allow_backtrack)
        
        if len(self.prev_valid_actions) > self.max_state_cache:
            k, _ = self.prev_valid_actions.popitem(last=False)
            self.failed_pieces.pop(k, None)
            if self.piece_based:
                self.prev_chain_lifts.pop(k, None)

    def _state_key(self):
        if self.piece_based:
            # block_pieces are tuples; map them to small integer ids
            idxs = [BLOCK_PIECE_TO_INDEX[p] for p in self.block_pieces]
            return array("H", idxs).tobytes()  # 2 bytes per step, instead of giant tuple-of-tuples
        else:
            return array("H", self.track_elements).tobytes()

    def update_physics(self, seg_num=None, seg_flags=None, block_piece=None, from_scratch=False):
        if not self.piece_based or (block_piece is not None and block_piece.ending_piece):
            if seg_num is not None:
                col_data = get_collision_for_segment((seg_num, seg_flags), self.col_datas[-1], stop_early=True, copy=True, verbose=False, skip_flat=True, limit_intensity=self.limit_intensity)
                self.col_datas.append(col_data)
                self.col_data_of_last_full_piece = col_data
                self.excitements.append(col_data._vars['excitement'])
        elif block_piece is not None:
            assert not block_piece.ending_piece
            # get possible pieces compatible with the past n blocks.
            piece_tups = tuple(self.block_pieces[self.step_of_last_full_elements[-1]:]) # tuple of tuples
            #print("Finding compatible segments for the following partial block piece sequence:")
            #for tup in self.block_pieces[self.step_of_last_full_elements[-1]:]:
            #    print(BLOCK_PIECES[tup])
            #print("End sequence")
            if seg_num is None:
                compatible_seg_nums = SEGMENTS_BY_STARTING_PIECES[piece_tups]
                #print("Given the starting piece tuples, compatible segments are:", compatible_seg_nums)
                assert len(compatible_seg_nums) > 0
                seg_num = compatible_seg_nums[0]
            
            new_point, collided, err_msg = get_collision_for_block_piece(block_piece, seg_num, seg_flags, self.col_datas[-1], verbose=False, skip_flat=True, limit_intensity=self.limit_intensity, ignore_z=self.dataset_test, start_v=self.start_point)
            self.excitements.append(self.excitements[-1])
            return [new_point], {}
            
        if self._has_reached_station():
            self.reached_station = True
        
        return [pt for _, pt in self.col_datas[-1].new_points], self.col_datas[-1].speeds_dict

    def _has_reached_station(self):
        if not self.col_datas or self.col_datas[-1].s <= 3:
            return False
        if self.col_datas[-1].v != self.col_datas[0].v:
            return False
        if not self.strict_station_return:
            return True
        if not self.track_elements_inv:
            return False

        first_seg_num = self.track_elements_inv[0][0]
        last_seg_num = self.track_elements_inv[-1][0]
        first_def = TRACK_DEFINITIONS[first_seg_num]
        last_def = TRACK_DEFINITIONS[last_seg_num]
        return (
            last_def.vangle_end == first_def.vangle_start
            and last_def.bank_end == first_def.bank_start
            and segment_ends_diagonal(last_seg_num) == segment_starts_diagonal(first_seg_num)
        )
    
    def make_starting_track(self):
        self.start_point = Point(self.size[0]//2, self.size[1]//2, 0) if self.size is not None else Point()
        self.col_datas = [CollisionData.new(self.start_point, use_openrct_vehicle_physics=self.use_openrct_vehicle_physics)]
        self.col_data_of_last_full_piece = self.col_datas[-1]
        
        if self.dataset_test:
            return
        
        # start track with station pieces.
        for i, (seg_name, seg_flags) in enumerate([("ELEM_BEGIN_STATION", 0), ("ELEM_MIDDLE_STATION", 0), ("ELEM_END_STATION", 1<<3)]):
            seg_num = SEGMENT_NUMS[seg_name]
            
            if self.piece_based:
                block_pieces = SEGMENT_TO_BLOCK_PIECE_SEQUENCE[seg_num] # tuple of tuples
            
                for p, piece in enumerate(block_pieces):
                    self.place_block_piece(piece, seg_num=seg_num, seg_name=seg_name, seg_flags=seg_flags)
            else:
                self.place_track_element(seg_num, seg_flags)
                self.update_physics(seg_num, seg_flags)
            assert not self.col_datas[-1].collided
    
    def place_track_element(self, seg_num, seg_flags):
        self.cur_track_element += 1
        self.track_elements.append(self.elmt_mapping[(seg_num, seg_flags)])
        self.track_elements_inv.append((seg_num, seg_flags))
    
    def remove_track_element(self):
        self.cur_track_element -= 1
        last_track_element = self.track_elements.pop()
        last_seg_num, _ = self.track_elements_inv.pop()
        assert "STATION" not in SEGMENTS[last_seg_num]
        if not self.piece_based:
            self.backtrack_units_removed += len(TRACK_BLOCKS[last_seg_num]) - 1
        last_col_data = self.col_datas.pop()
        self.col_data_of_last_full_piece = self.col_datas[-1]
        return last_track_element
    
    def place_block_piece(self, piece, seg_num=None, seg_name=None, seg_flags=0):
        self.block_pieces.append(piece)
        self.cur_block_piece += 1
        
        piece = BLOCK_PIECES[piece]
        if piece.ending_piece:
            #print("Collapsing the following sequence:")
            partial_sequence = self.get_current_partial_block_sequence()
            #for tup in partial_sequence:
            #    print(tup)
            #print("End sequence")
            
            piece_tups = tuple(partial_sequence) # tuple of tuples
            
            if seg_num is None:
                if piece_tups not in BLOCK_PIECE_SEQUENCE_TO_SEGMENT:
                    raise ValueError(f"Piece sequence {piece_tups} not found in BLOCK_PIECE_SEQUENCE_TO_SEGMENT")
                    return False
                seg_num, seg_name = BLOCK_PIECE_SEQUENCE_TO_SEGMENT[piece_tups]
                if seg_name == "ELEM_BRAKES" and seg_flags == 0:
                    seg_flags = 10
            else:
                seg_name = SEGMENTS[seg_num]
            
            #input(f"Placed {SEGMENTS[seg_num]}")

            self.place_track_element(seg_num, seg_flags)
            self.step_of_last_full_elements.append(self.cur_block_piece)
            
            state = self._state_key() #tuple(self.block_pieces)
            if state not in self.prev_chain_lifts:
                self.prev_chain_lifts[state] = np.zeros(len(BLOCK_PIECES)+1, dtype=bool)
            self.chain_lifts = self.prev_chain_lifts[state]
        
        self.update_physics(seg_num, seg_flags, block_piece=piece)
        return True
    
    def remove_block_piece(self):
        last_piece = self.block_pieces.pop()
        self.excitements.pop()
        
        self.cur_block_piece -= 1
        
        piece = BLOCK_PIECES[last_piece]

        self.backtrack_units_removed += int(not piece.ending_piece)
        if piece.ending_piece:
            self.remove_track_element()
            last_step_of_full_element = self.step_of_last_full_elements.pop()
            
            state = self._state_key() #tuple(self.block_pieces)
            if state not in self.prev_chain_lifts:
                self.prev_chain_lifts[state] = np.zeros(len(BLOCK_PIECES)+1, dtype=bool)
            self.chain_lifts = self.prev_chain_lifts[state]
        
        return piece
    
    def get_current_partial_block_sequence(self):
        return self.block_pieces[self.step_of_last_full_elements[-1]:]
    
    def reset(self, seed=None, options=None):
        self.cur_track_element = 0
        self.cur_block_piece = 0
        self.track_elements = [] # integer mapping
        self.track_elements_inv = [] # (seg_num, seg_flags)
        self.excitements = [0]
        self.total_dist = 0
        self.last_action = None
        self._last_terminal_reason = None

        self.num_backtracks = 0
        self.backtrack_units_removed = 0
        self.num_consecutive_backtracks = 0
        self.cur_episode += 1
        
        self.valid_actions = np.ones(self.num_actions, dtype=bool)
        self.prev_valid_actions = OrderedDict()
        self.failed_pieces = OrderedDict()
        
        if self.piece_based:
            self.step_of_last_full_elements = [0]
            self.chain_lifts = np.ones(self.base_num_actions, dtype=bool) # first piece should always have chain lift.
            self.prev_chain_lifts = OrderedDict()
            
            self.block_pieces = []
                
        super().reset(seed=seed)
        
        self.reached_station = False
        self.make_starting_track()
        self.initial_track_element_count = len(self.track_elements_inv)
        if self.piece_based:
            self.initial_block_piece_count = len(self.block_pieces)
        assert np.sum(self.valid_actions) > 0, "No valid actions at start of episode?"
        
        self._fix_action_mask()
        assert np.sum(self.valid_actions) > 0, "No valid actions at start of episode?"

        observation = self._get_obs()
        info = self._get_info()
        return observation, info
    
    def reset_obs(self):
        pass
    
    def get_current_length(self):
        if self.piece_based:
            return self.cur_block_piece - self.initial_block_piece_count
        return self.cur_track_element - self.initial_track_element_count

    def estimate_final_length(self):
        last_col_data = self.col_datas[-1]
        cur_num_pts = len(last_col_data.points)
        #if self.piece_based and cur_num_pts != len(self.block_pieces):
        #    print(f"length mismatch: {cur_num_pts}, {len(self.block_pieces)}")
        
        # manhattan distance from current endpoint to start.
        end_pt = last_col_data.v.pt
        start_pt = self.start_point
        remaining_dist = abs(end_pt.x-start_pt.x) + abs(end_pt.y-start_pt.y) + abs(end_pt.z-start_pt.z)
        #(self.col_datas[0], self.col_datas[-1])

        self.total_dist = cur_num_pts + remaining_dist
        
        return cur_num_pts, remaining_dist
    
    def is_done(self):
        cur_num_pts, remaining_dist = self.estimate_final_length()
        self._last_terminal_reason = None
        if np.sum(self.valid_actions) == 0:
            self._last_terminal_reason = "no_valid_actions"
            return True
        if self.num_consecutive_backtracks > 100:
            self._last_terminal_reason = "excessive_consecutive_backtracking"
            return True
        if self.num_backtracks > self.max_backtracks:
            self._last_terminal_reason = "excessive_backtracking"
            return True
        if cur_num_pts + remaining_dist >= self.max_track_coords:
            self._last_terminal_reason = "max_track_coords"
            return True
        return False

    def get_probs(self, state=None, speeds=None, col_data=None):
        return np.ones(self.num_actions)
    
    def get_window_state(self):
        if self.piece_based:
            pieces = [BLOCK_PIECE_TO_INDEX[piece] for piece in self.block_pieces]
        else:
            pieces = self.track_elements
        window_state = pieces[-self.window_size:]
        window_state_tuple = tuple(window_state)
        
        return window_state, window_state_tuple
    
    def _can_backtrack(self):
        return self.explicit_backtrack_action and self.get_current_length() > 0

    def _take_backtrack_action(self):
        assert self._can_backtrack(), "Backtrack action was valid but removed nothing"

        removed = 1
        if self.piece_based:
            # Undo the unfinished element, or the last completed one at a boundary.
            target = self.step_of_last_full_elements[-1]
            if self.cur_block_piece == target:
                target = (self.step_of_last_full_elements[-2]
                          if len(self.step_of_last_full_elements) >= 2
                          else self.initial_block_piece_count)
            removed = self.cur_block_piece - max(target, self.initial_block_piece_count)

        self._backtrack(removed)
        refunded_reward = 0.0
        if hasattr(self, "rewards"):
            for _ in range(min(removed, len(self.rewards))):
                refunded_reward += float(self.rewards.pop())
        self.reset_obs()
        self.update_physics(from_scratch=True)
        if not self.col_datas[-1].collided:
            self._fix_action_mask()
        self.last_step_was_backtrack = True
        self.last_backtrack_refund = refunded_reward
        self.last_backtrack_removed_count = removed
        self.last_backtrack_reward = -refunded_reward - self.backtrack_action_penalty

    def _backtrack(self, count):
        for _ in range(count):
            self._undo_last_placement()

        self.num_backtracks += 1
        self.num_consecutive_backtracks += 1

    def _undo_last_placement(self):
        """Undo one placement and mark it as failed in the restored state."""
        if self.piece_based:
            assert len(self.block_pieces) > 1
            removed_piece = self.remove_block_piece()
            removed_action = BLOCK_PIECE_TO_INDEX[removed_piece.to_tuple()]
            failed_piece = removed_piece
        else:
            assert len(self.track_elements_inv) > 1
            removed_piece = self.remove_track_element()
            removed_action = removed_piece
            failed_piece = self.elmt_mapping_inv[removed_action]
        if self.verbose: print("Removing", removed_piece)

        state = self._state_key()
        if self.explicit_backtrack_action:
            self.failed_pieces.setdefault(state, set()).add(failed_piece)
            if state in self.prev_valid_actions:
                self.valid_actions = self.prev_valid_actions[state].copy()
            else:
                self._fix_action_mask()
                self.valid_actions = self.valid_actions[:self.base_num_actions].copy()
        else:
            # Automatic backtracking updates the cached mask in place.
            self.valid_actions = self.prev_valid_actions[state]

        if hasattr(self, 'probs'):
            _, window_state_tuple = self.get_window_state()
            if not self.explicit_backtrack_action or window_state_tuple in self.prev_probs:
                self.probs = self.prev_probs[window_state_tuple]
            if hasattr(self, 'prev_end_probs'):
                self.end_prob = self.prev_end_probs.get(window_state_tuple, 0.0)

        if self.piece_based:
            if self.explicit_backtrack_action:
                if state in self.prev_chain_lifts:
                    self.chain_lifts = self.prev_chain_lifts[state].copy()
                self.prev_chain_lifts[state] = self.chain_lifts.copy()
            else:
                self.chain_lifts = self.prev_chain_lifts[state]

        self.valid_actions[removed_action] = 0
        if self.explicit_backtrack_action:
            self.prev_valid_actions[state] = self.valid_actions.copy()
        else:
            self.failed_pieces.setdefault(state, set()).add(failed_piece)

    def step(self, action, seg_num=None, seg_flags=0):
        self.last_action = action
        #action = action['track_type']

        if not self.piece_based:
            assert action != 0
        assert self.valid_actions[action], f"Invalid action sent to env: {action}"
        assert 0 <= action < self.num_actions, f"Action out of bounds: {action}"
        self.last_step_was_backtrack = False
        self.last_backtrack_reward = 0.0
        self.last_backtrack_refund = 0.0
        self.last_backtrack_removed_count = 0

        if self.explicit_backtrack_action and action == self.backtrack_action_index:
            self._take_backtrack_action()
            return True

        viz = False
        if self.piece_based:
            block_piece = INDEX_TO_BLOCK_PIECE[action] # tuple
            if seg_num is None and self.chain_lifts[action]:
                seg_flags = CHAIN_LIFT_FLAGS
            status = self.place_block_piece(block_piece, seg_num=seg_num, seg_flags=seg_flags)
            if not status:
                return False
            viz = BLOCK_PIECES[block_piece].ending_piece
        else:
            seg_num, seg_flags = self.elmt_mapping_inv[action]
            self.place_track_element(seg_num, seg_flags)
            self.update_physics(seg_num, seg_flags)
            viz = True

        if not self.col_datas[-1].collided:
            self._fix_action_mask()
        elif self.explicit_backtrack_action:
            self.valid_actions = np.zeros(self.num_actions, dtype=bool)
            self.valid_actions[self.backtrack_action_index] = self._can_backtrack()
            self.last_action = action
            return True
        
        if self.visualize and viz:
            track = self.get_track_object(self.track_template)
            self.bridge.build_td9_track(track, open=False)
            #input("Placed piece.")

        #if self.reached_station or self.dataset_test:
        #    self.last_action = action
        #    return
        
        if self.explicit_backtrack_action:
            self.num_consecutive_backtracks = 0
            self.last_action = action
            return True

        backtracked = False
        backtrack_exp = 0
        self.num_consecutive_backtracks = 0
        while np.sum(self.valid_actions) == 0 or self.col_datas[-1].collided: # backtrack
            assert not self.col_datas[-1].collided or (self.col_datas[-1].speed <= 0 or self.col_datas[-1]._vars['intensity'] > 1000), self.col_datas[-1].err_msg
            
            num_to_backtrack = min(9, round(3**backtrack_exp), self.get_current_length())
            
            if self.verbose: print("Backtracking:", num_to_backtrack, np.sum(self.valid_actions), self.col_datas[-1].collided)
            self._backtrack(num_to_backtrack)

            backtrack_exp += 0.1
            backtracked = True
            assert backtrack_exp < 1000
            
            if self.num_consecutive_backtracks > 100 or self.num_backtracks > self.max_backtracks or len(self.track_elements_inv) < 3:
                #print("consec bt or mid station, exp", backtrack_exp, num_to_backtrack)
                if self.num_consecutive_backtracks > 100:
                    self._last_terminal_reason = "excessive_consecutive_backtracking"
                else:
                    self._last_terminal_reason = "excessive_backtracking"
                self.num_backtracks = 9999
                return False
    
        if backtracked:
            self.reset_obs() # recalculate observations
            self.update_physics(from_scratch=True)
        assert not self.col_datas[-1].collided
        assert np.sum(self.valid_actions) > 0
        self.last_action = action

        return True

class GridCoasterEnv(BaseCoasterEnv):
    num_grid_channels = 1
    num_flat_channels = len(TARGET_RANGES) * 2 + 14 #+ len(BANK_MAPPING) + len(VANGLE_MAPPING)

    pieces = list(BLOCK_PIECES.values())
    f1 = featurize_block_piece(pieces[0])  # to get feature dim
    F = int(f1.shape[0])

    af = np.zeros((len(BLOCK_PIECES)+1, F), dtype=np.float32)
    for i in range(1, len(BLOCK_PIECES)+1):
        af[i] = featurize_block_piece(pieces[i-1])

    action_feat_matrix = af
    action_feat_dim = F

    def __init__(self, config):
        super().__init__(config)
        self._skip_env_checking = True

        self.sparse_observation_only = bool(config.get("sparse_observation_only", False))
        self.starting_target_ranges = list(TARGET_RANGES)
        self.target_ranges = list(TARGET_RANGES)
        self.cur_values = { target.name: 0 for target in self.target_ranges }

        assert 'size' in config, "Grid size must be bounded."
        self.window_size = config.get('window_size', 50)
        self.crop_size = tuple(config.get("crop_size", (11, 11, 11)))
        assert len(self.crop_size) == 3 and all(int(s) > 0 and int(s) % 2 == 1 for s in self.crop_size), f"crop_size must be 3 odd ints, got {self.crop_size}"

        size = self.size
        if size is None:
            return
        self.action_space = self.get_action_space()
        self.observation_space = self.get_observation_space()

        #X, Y, Z = self.size
        #self.xv, self.yv, self.zv = np.meshgrid(
        #    np.arange(X, dtype=np.float32),
        #    np.arange(Y, dtype=np.float32),
        #    np.arange(Z, dtype=np.float32),
        #    indexing="ij",
        #)

        self.iter = 0
        self.render = config.get("render", False)
        if self.render:
            plt.ion() # enable interactive mode (continue graphing without having to close the window)
            plt.show() # show the plot
            
            self.axes = plt.axes(projection='3d')
    
    def get_action_space(self):
        spaces = {
            #'mode': Discrete(len(MODES)),
            'track_type': Discrete(self.num_actions)
        }
        if self.learned_end:
            spaces["stop"] = Discrete(2)
        return Dict(spaces)

    def get_observation_space(self):
        obs_space = Dict({
            "action_mask": Dict({
                #"mode": Box(low=0, high=1, shape=(len(MODES),), dtype=bool),
                "track_type": Box(low=0, high=1, shape=(self.num_actions,), dtype=bool),
                **(
                    {"stop": Box(low=0, high=1, shape=(2,), dtype=bool)}
                    if self.learned_end else {}
                ),
            }),
            "observations": Dict({
                "crop": Box(low=0, high=5, shape=(*self.crop_size, 1), dtype=np.uint8),
                "endpoint_yxz": Box(low=0, high=100000, shape=(3,), dtype=np.int32),
                "flat": Box(low=-MAX_VALUE, high=MAX_VALUE, shape=(self.num_flat_channels,), dtype=np.float32),
                "goal_idx": Box(0, 3, shape=(1,), dtype=np.int32),
                "grid": Box(low=0, high=5, shape=(*self.size, self.num_grid_channels), dtype=np.uint8),
                "sequence": Box(0, self.num_actions, shape=(self.window_size,), dtype=np.int32),
                "banned_pieces": Box(low=0, high=1, shape=(self.num_actions,), dtype=bool),
            }),
            "flags": Dict({
                "random_invalid_pieces": Box(low=0, high=1, shape=(1,), dtype=bool),
            })
            #"type_param": Box(low=-5, high=5, shape=(len(self.ride_types)+1, 13), dtype=np.float32),
        })

        # print shape of each component
        #for k, v in obs_space.items():
        #    if type(v) == Dict:
        #        for k2, v2 in v.items():
        #            print(f"{k}.{k2}: {v2.shape}")
        #    else:
        #        print(f"{k}: {v.shape}")
        #input("Press enter to continue...")
        return obs_space

    def _get_obs(self):
        if self.size is None: return {}
        final_col_data = self.col_datas[-1]
        
        if len(self.col_datas[-1]._vars['speeds_mph']) == 0:
            for key in ['speeds_mph']:
                self.col_datas[-1]._vars[key].append(0)
            for key in ['excitement', 'intensity', 'value', 'nausea']:
                self.col_datas[-1]._vars[key] = 0
        
        final_speed_array = np.array([final_col_data._vars['speeds_mph'][-1] / MAX_SPEED], dtype=np.float32)
        cur_num_pts, remaining_dist = self.estimate_final_length()
        dist_ratio = remaining_dist / (self.size[0] + self.size[1] + self.size[2])
        num_starting_pts = 20
        pts_ratio = (cur_num_pts - num_starting_pts) / (self.max_track_coords - num_starting_pts)
        assert 0 <= dist_ratio <= 1, f"dist_ratio {dist_ratio}"
        #assert 0 <= pts_ratio <= 1, f"pts_ratio {pts_ratio}"
        dist_ratio_array = np.array([dist_ratio], dtype=np.float32)
        pts_ratio_array = np.array([pts_ratio], dtype=np.float32)

        cur_pt = final_col_data.v.pt
        cur_pt_array = np.array([cur_pt.x / self.size[0], cur_pt.y / self.size[1], cur_pt.z / self.size[2]], dtype=np.float32)

        direction_array = np.zeros((8, ), dtype=np.float32)
        direction_array[final_col_data.v.direction] = 1.0

        pt_dicts = list(self.col_datas[-1].points.values())
        last_pt_dict = pt_dicts[-1]
        last_pt_defn = last_pt_dict['def']

        banking_array = np.zeros(len(BANK_MAPPING), dtype=np.float32)
        banking_array[BANK_MAPPING[last_pt_defn.bank_end]-1] = 1.0

        vangle_array = np.zeros(len(VANGLE_MAPPING), dtype=np.float32)
        vangle_array[VANGLE_MAPPING[last_pt_defn.vangle_end]-1] = 1.0

        #X, Y, Z = self.grid.shape
        #xv, yv, zv = self.xv, self.yv, self.zv
        #manh = (np.abs(xv - cur_pt.x)
        #    + np.abs(yv - cur_pt.y)
        #    + np.abs(zv - cur_pt.z))
        #D_max = float(X + Y + Z)
        #dist_map = (manh / D_max).astype(np.float32)
        #assert dist_map.shape == self.grid.shape, f"dist_map shape {dist_map.shape} != grid shape {self.grid.shape}"

        #grid = np.stack([self.grid, dist_map], axis=-1)
        #grid = np.stack([self.grid, self.vangle_start, self.vangle_end, self.bank_start, self.bank_end, dist_map], axis=-1)
        grid = self.grid.reshape(*self.grid.shape, 1)

        #endpoint_yxz = (cur_pt.x, cur_pt.y, cur_pt.z)  # your vars

        coords = []
        for pt_dict in pt_dicts:
            coords.append((pt_dict['pt'].y, pt_dict['pt'].x, pt_dict['pt'].z))

        grid_crop = coords_to_centered_crop(coords, self.crop_size)
        grid_crop = grid_crop.reshape(*self.crop_size, 1)

        flat = np.concatenate([self.targets_array, self.values_array, final_speed_array, dist_ratio_array, pts_ratio_array, cur_pt_array, direction_array]) #, banking_array, vangle_array])
        flat = flat.astype(np.float32)
        #print("Flat shape:", flat.shape, "Grid shape:", grid.shape)
        #input()
        
        assert grid.shape == (*self.size, self.num_grid_channels), f"grid shape {grid.shape} != (*self.size, self.num_grid_channels)"
        assert grid_crop.shape == (*self.crop_size, 1), f"grid_crop shape {grid_crop.shape} != ({self.crop_size}, 1)"
        assert flat.shape == (self.num_flat_channels,), f"flat shape {flat.shape} != (self.num_flat_channels,)"

        assert self.piece_based
        pieces = [BLOCK_PIECE_TO_INDEX[piece] for piece in self.block_pieces]
        sequence = pieces[-self.window_size:]
        assert 0 not in sequence, "Found 0 in unpadded sequence."
        if len(sequence) < self.window_size:
            sequence = [0] * (self.window_size - len(sequence)) + sequence
        
        #can_place = (not self.col_datas[-1].collided) and (np.sum(self.valid_actions) > 0)
        #can_backtrack = not can_place and ((len(self.block_pieces) > 0) if self.piece_based else (len(self.track_elements_inv) > 0))
        #valid_modes = [can_place, can_backtrack]
        #assert np.any(valid_modes), "No valid modes"
        #if self.verbose: print("Valid modes:", valid_modes)

        kvs = [
            ("action_mask", {
                #"mode": np.array(valid_modes, dtype=bool),
                "track_type": np.array(self.valid_actions, dtype=bool),
                **(
                    {"stop": np.array([True, True], dtype=bool)}
                    if self.learned_end else {}
                ),
            }),
            ("observations", {
                "crop": grid_crop,
                "endpoint_yxz": np.asarray([cur_pt.x, cur_pt.y, cur_pt.z], dtype=np.int32),
                "flat": flat,
                "goal_idx": np.array([self.current_goal], dtype=np.int32),
                "grid": grid,
                "sequence": np.array(sequence, dtype=np.int32),
                "banned_pieces": self.banned_pieces,
            }),
            ("flags", {
                "random_invalid_pieces": np.array([self.random_invalid_pieces], dtype=bool),
            })
        ]

        kvs.sort()
        obs = OrderedDict()
        for k, v in kvs:
            obs[k] = v
        #self.validate_observation(obs)
        return obs
    
    def validate_observation(self, obs, *, strict_bounds: bool = True) -> None:
        """Debug helper for "observation outside given space".

        This validates against *self.observation_space* (not custom assumptions), and on
        failure raises AssertionError with a detailed, per-field breakdown of:
        - missing/unexpected keys
        - dtype/shape mismatches
        - NaN/Inf
        - out-of-bounds values (optional via strict_bounds)
        """

        import numpy as np
        import gymnasium as gym

        space = getattr(self, "observation_space", None)
        if space is None:
            return

        # Fast path
        if space.contains(obs):
            return

        errors: list[str] = []

        def _np(x):
            return x if isinstance(x, np.ndarray) else np.asarray(x)

        def _summ(x, name):
            try:
                a = _np(x)
                if a.size == 0:
                    return f"{name}: shape={a.shape} dtype={a.dtype} (empty)"
                if np.issubdtype(a.dtype, np.number):
                    return (
                        f"{name}: shape={a.shape} dtype={a.dtype} "
                        f"min={np.nanmin(a)} max={np.nanmax(a)} "
                        f"nan={bool(np.isnan(a).any())} inf={bool(np.isinf(a).any())}"
                    )
                return f"{name}: shape={a.shape} dtype={a.dtype}"
            except Exception as e:
                return f"{name}: <could not summarize> ({e})"

        def _check(sp: gym.Space, x, path: str):
            # Dict space
            if isinstance(sp, gym.spaces.Dict):
                if not isinstance(x, dict):
                    errors.append(f"{path}: expected dict, got {type(x)}")
                    return
                # missing / unexpected keys
                for k in sp.spaces.keys():
                    if k not in x:
                        errors.append(f"{path}: missing key '{k}'")
                for k in x.keys():
                    if k not in sp.spaces:
                        errors.append(f"{path}: unexpected key '{k}'")
                for k, subsp in sp.spaces.items():
                    if k in x:
                        _check(subsp, x[k], f"{path}.{k}")
                return

            # Box space
            if isinstance(sp, gym.spaces.Box):
                a = _np(x)
                if a.shape != sp.shape:
                    errors.append(f"{path}: shape {a.shape} != space {sp.shape}")
                    errors.append(_summ(a, path))
                    return
                if a.dtype != sp.dtype:
                    # Common: bool action masks emitted as 0/1 int
                    if sp.dtype == np.bool_:
                        uniq = None
                        try:
                            uniq = np.unique(a)
                        except Exception:
                            pass
                        errors.append(
                            f"{path}: dtype {a.dtype} != space {sp.dtype}"
                            + (f" (unique={uniq[:10]})" if uniq is not None else "")
                        )
                        errors.append(f"{path}: fix -> cast with `arr = arr.astype(np.bool_, copy=False)`")
                    else:
                        errors.append(f"{path}: dtype {a.dtype} != space {sp.dtype}")
                        errors.append(f"{path}: fix -> cast with `arr = arr.astype({sp.dtype}, copy=False)`")
                    errors.append(_summ(a, path))

                # NaN/Inf
                if np.issubdtype(a.dtype, np.floating):
                    if not np.isfinite(a).all():
                        errors.append(f"{path}: contains NaN/Inf")
                        errors.append(_summ(a, path))

                # Bounds
                if strict_bounds:
                    try:
                        low = sp.low
                        high = sp.high
                        if sp.dtype == np.bool_:
                            # Treat bool as {0,1} for bounds checking
                            if not np.all((a == 0) | (a == 1) | (a == False) | (a == True)):
                                errors.append(f"{path}: bool Box has values outside {{0,1}}")
                                errors.append(_summ(a, path))
                        else:
                            if np.any(a < low) or np.any(a > high):
                                # Provide a small sample of offending indices
                                bad_lo = np.argwhere(a < low)
                                bad_hi = np.argwhere(a > high)
                                if bad_lo.size:
                                    errors.append(f"{path}: value(s) below low at {bad_lo[:5].tolist()}")
                                if bad_hi.size:
                                    errors.append(f"{path}: value(s) above high at {bad_hi[:5].tolist()}")
                                errors.append(_summ(a, path))
                    except Exception as e:
                        errors.append(f"{path}: could not bounds-check ({e})")
                return

            # Discrete / Multi* spaces (not used in your obs currently, but kept for completeness)
            if isinstance(sp, gym.spaces.Discrete):
                try:
                    v = int(x)
                except Exception:
                    errors.append(f"{path}: expected int for Discrete, got {type(x)}")
                    return
                if not (0 <= v < sp.n):
                    errors.append(f"{path}: {v} outside [0, {sp.n - 1}]")
                return

            # Fallback to gym's contains
            if not sp.contains(x):
                errors.append(f"{path}: fails space.contains for space={sp}")
                errors.append(_summ(x, path))

        _check(space, obs, "obs")
        msg = "\n".join(["Observation is outside observation_space."] + errors)
        raise AssertionError(msg)
    
    def _get_info(self):
        final_col_data = self.col_datas[-1]
        cur_num_pts, remaining_dist = self.estimate_final_length()
        return {
            "value": final_col_data._vars['value'],
            "excitement": final_col_data._vars['excitement'],
            "intensity": final_col_data._vars['intensity'],
            "nausea": final_col_data._vars['nausea'],
            'max_speed': final_col_data._vars['max_speed_mph'],
            'avg_speed': sum(final_col_data._vars['speeds_mph']) / len(final_col_data._vars['speeds_mph']),
            'drops': final_col_data._vars['drops'] & 0x3F,
            'airtime': final_col_data._vars['total_air_time'],
            "reached_station": self.reached_station,
            "backtracks": self.num_backtracks,
            "backtrack_units_removed": self.backtrack_units_removed,
            "backtrack_refund_reward": getattr(self, "last_backtrack_refund", 0.0),
            "backtrack_removed_count": getattr(self, "last_backtrack_removed_count", 0),
            "track_coords": len(final_col_data.points),
            "track_elements": final_col_data.s,
            "remaining_dist": remaining_dist,
            **{ target.name: self.cur_values[target.name] for target in self.target_ranges }
        }
    
    def _get_banned_pieces(self):
        banned_pieces = np.zeros(self.num_actions, dtype=bool)

        num_to_ban = random.randint(0, int(len(SEGMENTS)*0.5))
        banned = random.sample(BANNABLE_PIECES, k=num_to_ban)
        for i, s in banned:
            banned_pieces[i] = True

        return banned_pieces

    def reset(self, seed=None, options=None):
        if self.iter > 0 and self.render:
            self._render_frame()
        self.iter += 1
                
        self.reset_obs()
        self.rewards = []
        self.errors = {}
        self.banned_pieces = self._get_banned_pieces()

        super().reset(seed=seed)
                
        observation = self._get_obs()
        info = self._get_info()
        return observation, info
    
    def get_reward(self):
        raise NotImplementedError

    def step(self, action, seg_num=None, seg_flags=0):
        bt = self.num_backtracks
        cur_num = self.cur_block_piece if self.piece_based else self.cur_track_element
        
        track_type = int(np.asarray(action['track_type']).item())
        stop_requested = (
            bool(int(np.asarray(action.get("stop", 0)).item()))
            if self.learned_end and isinstance(action, dict)
            else False
        )
        super().step(track_type)

        if self.last_step_was_backtrack:
            reward = float(self.last_backtrack_reward)
            # The refund stack contains only rewards for surviving placements.
            terminated = self.is_done()
            return self._get_obs(), reward, terminated, False, self._get_info()

        reward = self.get_reward()
        terminated = self.is_done()
        if self.num_backtracks > bt:
            reward = 0 # discard prior reward because it is not tied to action we took (we did not take the action)
            if self.piece_based:
                num_lost_rewards = cur_num - self.cur_block_piece
            else:
                num_lost_rewards = cur_num - self.cur_track_element
            for i in range(num_lost_rewards):
                reward -= self.rewards.pop()
            reward -= 0.01 * num_lost_rewards
        else:
            self.rewards.append(reward)
            # Stop is a separate learned decision for the successfully placed piece.
            terminated = terminated or stop_requested

        return self._get_obs(), reward, terminated, False, self._get_info()
    
    def update_physics(self, seg_num=None, seg_flags=None, block_piece=None, from_scratch=False):
        if from_scratch:
            self._reset_sparse_occupancy()
            pts, speeds_dict = self.col_datas[-1].points.values(), self.col_datas[-1].speeds_dict # all points
        else:
            pts, speeds_dict = super().update_physics(seg_num, seg_flags, block_piece)
        
        if self.size is None: return
        for pt_dict in pts:
            x, y, z = pt_dict['pt'].tuple()
            defn = pt_dict['def']
            self._record_grid_point(pt_dict)
            if self.sparse_observation_only:
                continue
            self.grid[x, y, z] = 1
            #self.chain_lift[x, y, z] = 1 if pt_dict['seg_flags'] & CHAIN_LIFT_FLAGS else 0
            
            #self.grid_speeds[x, y, z] = rct2speed_to_mph(True, speeds_dict[pt_dict['pt']])
            self.vangle_start[x, y, z] = VANGLE_MAPPING[defn.vangle_start]
            self.vangle_end[x, y, z] = VANGLE_MAPPING[defn.vangle_end]
            self.bank_start[x, y, z] = BANK_MAPPING[defn.bank_start]
            self.bank_end[x, y, z] = BANK_MAPPING[defn.bank_end]
            
            #self.vangle_start_up25[x, y, z] = defn.vangle_start == TRACK_SLOPE_UP_25
            #self.vangle_start_down25[x, y, z] = defn.vangle_start == TRACK_SLOPE_DOWN_25
            #self.vangle_start_up60[x, y, z] = defn.vangle_start == TRACK_SLOPE_UP_60
            #self.vangle_start_down60[x, y, z] = defn.vangle_start == TRACK_SLOPE_DOWN_60
            #self.vangle_end_up25[x, y, z] = defn.vangle_end == TRACK_SLOPE_UP_25
            #self.vangle_end_down25[x, y, z] = defn.vangle_end == TRACK_SLOPE_DOWN_25
            #self.vangle_end_up60[x, y, z] = defn.vangle_end == TRACK_SLOPE_UP_60
            #self.vangle_end_down60[x, y, z] = defn.vangle_end == TRACK_SLOPE_DOWN_60
            assert defn.bank_start != TRACK_BANK_UPSIDE_DOWN
            assert defn.bank_end != TRACK_BANK_UPSIDE_DOWN
            #self.bank_start_left[x, y, z] = defn.bank_start == TRACK_BANK_LEFT
            #self.bank_start_right[x, y, z] = defn.bank_start == TRACK_BANK_RIGHT
            #self.bank_end_left[x, y, z] = defn.bank_end == TRACK_BANK_LEFT
            #self.bank_end_right[x, y, z] = defn.bank_end == TRACK_BANK_RIGHT
            
            #self.special_flags[x, y, z] = SPECIAL_FLAGS.get(pt_dict['seg_name'], 0)
            #self.brakes[x, y, z] = pt_dict['seg_flags'] if pt_dict['seg_name'] == "ELEM_BRAKES" else 0
            
            '''
            TRACK_SLOPE_UP_25: 2,
            TRACK_SLOPE_DOWN_25: 3,
            TRACK_SLOPE_UP_60: 4,
            TRACK_SLOPE_DOWN_60: 5,
            '''

    def reset_obs(self):
        self._reset_sparse_occupancy()
        sz = self.size #,)*3
        if sz is None: return
        if not self.sparse_observation_only:
            self.grid = np.zeros(sz, dtype=np.uint8)
            #self.chain_lift = np.zeros(sz, dtype=bool)
            self.grid_speeds = np.zeros(sz, dtype=float)

            self.vangle_start = np.zeros(sz, dtype=np.byte)
            self.vangle_end = np.zeros(sz, dtype=np.byte)

            self.bank_start = np.zeros(sz, dtype=np.byte)
            self.bank_end = np.zeros(sz, dtype=np.byte)

        #self.vangle_start_up25 = np.zeros(sz, dtype=bool)
        #self.vangle_start_down25 = np.zeros(sz, dtype=bool)
        #self.vangle_start_up60 = np.zeros(sz, dtype=bool)
        #self.vangle_start_down60 = np.zeros(sz, dtype=bool)
        #self.vangle_end_up25 = np.zeros(sz, dtype=bool)
        #self.vangle_end_down25 = np.zeros(sz, dtype=bool)
        #self.vangle_end_up60 = np.zeros(sz, dtype=bool)
        #self.vangle_end_down60 = np.zeros(sz, dtype=bool)
        #self.bank_start_left = np.zeros(sz, dtype=bool)
        #self.bank_start_right = np.zeros(sz, dtype=bool)
        #self.bank_end_left = np.zeros(sz, dtype=bool)
        #self.bank_end_right = np.zeros(sz, dtype=bool)
        #self.special_flags = np.zeros(sz, dtype=np.byte)
        #self.brakes = np.zeros(sz, dtype=np.byte)
        
        self.targets_array = np.zeros(len(self.target_ranges), dtype=np.float32)
        self.values_array = np.zeros(len(self.target_ranges), dtype=np.float32)

    def _reset_sparse_occupancy(self):
        self.sparse_occupied_coords = []
        self.sparse_occupied_coord_set = set()

    def _record_grid_point(self, point):
        self._record_sparse_occupancy(point['pt'].tuple())

    def _record_sparse_occupancy(self, coord):
        if coord in self.sparse_occupied_coord_set:
            return
        self.sparse_occupied_coord_set.add(coord)
        self.sparse_occupied_coords.append(coord)

    def sparse_occupied_coords_array(self):
        if not self.sparse_occupied_coords:
            return np.zeros((0, 3), dtype=np.int32)
        return np.asarray(self.sparse_occupied_coords, dtype=np.int32).reshape((-1, 3))
        
    def _render_frame(self):
        if not self.render:
            return
        self.axes.clear() # clear the previous window contents
        
        # set the axis bounds
        self.axes.set_xlim(0, self.size[0])
        self.axes.set_ylim(0, self.size[1])
        self.axes.set_zlim(0, self.size[2])
        self.axes.set_xticks(list(range(self.size[0]+1)))
        self.axes.set_yticks(list(range(self.size[1]+1)))
        self.axes.set_zticks(list(range(self.size[2]+1)))
        self.axes.tick_params(axis='both', which='minor', labelsize=8)
        

        xs, ys, zs = [], [], []
        for p, pt in self.col_datas[-1].points.items():
            if pt['preview']:
                continue
            pt = pt['pt']
            xs.append(pt.x)
            ys.append(pt.y)
            zs.append(pt.z)
        
        # ref: https://jakevdp.github.io/PythonDataScienceHandbook/04.12-three-dimensional-plotting.html
        self.axes.plot3D(xs, ys, zs)
        plt.draw()
        plt.pause(0.5)
    
    def get_track_object(self, track_template, name="Test"):
        track = copy.copy(track_template)
        #print(self.track_elements)
        track.elements = []
        elements = self.track_elements #[:-1]
        if self.col_datas[-1].collided:
            elements = elements[:-1]
        for piece in elements:
            if piece == 0:
                break
            track.elements.append(self.elmt_mapping_inv[piece])
        track.name = f'{type(self).__name__}_{name}'
        track.num_backtracks = self.num_backtracks
        track.backtrack_units_removed = self.backtrack_units_removed
        track.add_entrance_exit(list(self.col_datas[-1].points.values()))
        save_track(track, track_dir=RCT2_TRACKS_DIR)
        return track

    def save_track(self, name, track_template, track_dir=RCT2_TRACKS_DIR):
        track = self.get_track_object(track_template, name=name)
        path = save_track(track, track_dir=track_dir)
        return path
