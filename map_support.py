# trackrl

from collections import namedtuple, defaultdict

import json
import networkx
import numpy as np

XY_DELTAS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
XYZ_DELTAS = [(y, x, z_delta) for y, x in XY_DELTAS for z_delta in [1, 0, -1]]

StartingMap = namedtuple('StartingMap', 'starting_map map_dy map_dx paths rides shops size_y size_x all_owned_positions total_num_rides occupied_map objective_num_months objective_num_guests free_park_entry zs owned_map no_money water_heights surface_owned objective_type objective_currency bad_paths ride_prices')

def get_starting_map_from_park(bridge, park_filename, minimal_map_size=(51, 51)):
    assert bridge.bound
    
    print("Loading starting map for", park_filename)
    bridge.send_park(park_filename)
    bridge.send_action("load_objects")
    message = bridge.send_action("get_starting_map_info")
    message = json.loads(message)

    xs, ys = [], []
    for coord in message['positions']:
        xs.append(int(coord['x']))
        ys.append(int(coord['y']))
    min_xs, min_ys, max_xs, max_ys = min(xs), min(ys), max(xs), max(ys)
    size_y, size_x = max_ys-min_ys+1, max_xs-min_xs+1

    size_y = max(size_y, minimal_map_size[0])
    size_x = max(size_x, minimal_map_size[1])

    dx, dy = min_xs, min_ys
    #print("park size from owned positions:", size_y, size_x, "delta", dy, dx)

    occupied_map = np.zeros((size_y, size_x), dtype=bool)
    
    rides = defaultdict(list)
    total_num_rides = 0
    rides2 = {}

    shops = {}
    #all_ride_positions = set()
    for ride_pos in message.get('ride_positions', []):
        x, y, z = int(ride_pos['x'])-dx, int(ride_pos['y'])-dy, int(ride_pos['z'])
        ride_index = int(ride_pos['ride_index'])
        if y < 0 or x < 0:
            continue
        #all_ride_positions.add((y, x))
        if 'ride_type' not in ride_pos:
            print("no ride type in message?", ride_pos)
        occupied_map[y, x] = 1

        if ride_index not in rides2:
            continue
        rides2[ride_index].positions.append((y, x))
        
        track_dir = int(ride_pos['track_dir'])
        rides2[ride_index].track_dir = track_dir
        #print("Setting track dir for ride", ride_index, "to", track_dir)
        #assert y > 0 and x > 0, (y, x)
    
    zs = np.zeros((size_y, size_x))
    water_heights = np.zeros((size_y, size_x))
    all_owned_positions = set()
    owned_map = np.zeros((size_y, size_x), dtype=bool)
    surface_owned = np.full((size_y, size_x), True)
    for pos in message['positions']:
        x, y = int(pos['x'])-dx, int(pos['y'])-dy
        #if y < 0 or x < 0:
        #    continue
        if "water_height" in pos:
            water_height = int(pos['water_height'])
            water_heights[y, x] = water_height
        all_owned_positions.add((y, x))
        if 0 <= y < zs.shape[0] and 0 <= x < zs.shape[1]:
            owned_map[y, x] = 1
            zs[y, x] = int(pos['z'])
        if not pos['surface_owned']:
            surface_owned[y, x] = False

    for ride_index, ride in rides2.items():
        assert len(ride.positions) > 0, f"No ride positions for ride index {ride_index} and type {ride.ride_types_index}"
    
    paths = []
    assert 'paths' in message, f"Message does not contain 'paths'. Contains: {message.keys()}"
    for path in message['paths']:
        x, y = int(path['x'])-dx, int(path['y'])-dy
        paths.append((y, x, int(path['queue']), round(path['z'] / 1000, 3), bool(path['is_sloped'])))
        occupied_map[y, x] = 1
        #print("path", path, "->", (y, x, zs[y, x], path['z'], int(path['queue']), bool(path['is_sloped'])))
    assert len(paths) > 0, f"No paths found in {park_filename}."

    # remove paths not reachable from the park entrance
    path_graph = networkx.Graph()
    park_entrances = []
    offset_y, offset_x = dy, dx
    for entrance in message['park_entrances']:
        entrance_y, entrance_x, entrance_z = int(entrance['y']), int(entrance['x']), entrance['z']
        entrance = (entrance_y // 32 - dy, entrance_x // 32 - dx, round(entrance_z / 1000, 3))
        #print("entrance", entrance)
        path_graph.add_node(entrance)
        park_entrances.append(entrance)
        occupied_map[entrance[0], entrance[1]] = 1
    for py, px, queue, pz, is_sloped in paths:
        #print("path", py, px)
        path_graph.add_node((py, px, pz))
        for dy, dx, dz in XYZ_DELTAS:
            dz *= (8/1000)*2
            ny, nx, nz = py+dy, px+dx, round(pz+dz, 3)
            if (ny, nx, nz) in path_graph:
                path_graph.add_edge((py, px, pz), (ny, nx, nz))
                #print(" adding edge", (py, px, pz), "<->", (ny, nx, nz))
    
    # check if each path is connected to entrance
    bad_paths = []
    path_zs = []
    for py, px, queue, pz, is_sloped in list(paths):
        path_zs.append(pz)
        for entrance in park_entrances:
            if networkx.has_path(path_graph, entrance, (py, px, pz)):
                #print(f"path x {px+offset_x}, y {py+offset_y}, z {pz}", f"({py, px, pz}) is connected to entrance", entrance, "through:")
                route = networkx.shortest_path(path_graph, entrance, (py, px, pz))
                #for y, x, z in route:
                #    print(f"   x {x+offset_x}, y {y+offset_y}, z {z}")
                break
        else:
            #print(f"*** NOT CONNECTED: path x {px+offset_x}, y {py+offset_y}, z {pz} ({py, px, pz}) is not connected to ANY entrance ***")
            occupied_map[py, px] = 1
            paths.remove((py, px, queue, pz, is_sloped))
            bad_paths.append((py, px, pz))

    dy, dx = offset_y, offset_x

    objective_num_months = int(message['objective_num_months'])
    objective_num_guests = int(message['objective_num_guests'])
    objective_type = int(message['objective_type'])
    objective_currency = int(message['objective_currency'])
    free_park_entry = bool(message['free_entry'])
    no_money = bool(message['no_money'])

    ride_prices = {}
    # get all y,x positions that are not occupied.
    all_owned_positions = [(y, x) for y in range(size_y) for x in range(size_x) if not occupied_map[y, x]]

    return StartingMap(None, dy, dx, paths, rides2, shops, size_y, size_x, all_owned_positions, total_num_rides, occupied_map, objective_num_months, objective_num_guests, free_park_entry, zs, owned_map, no_money=no_money, water_heights=water_heights, surface_owned=surface_owned, objective_type=objective_type, objective_currency=objective_currency, bad_paths=bad_paths, ride_prices=ride_prices)
