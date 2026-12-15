# trackrl

# Author: Christian Careaga (christian.careaga7@gmail.com)
# A* Pathfinding in Python (2.7)
# Please give credit if used

from heapq import *
from itertools import count

def get_grid_dx(current):
    deltas = [(0,1),(0,-1),(1,0),(-1,0)]
    return [(current[0] + i, current[1] + j) for i, j in deltas]

'''
class Node:
    def __init__(self, position, score):
        self.pos = position
        self.score = score
    def __eq__(self, other):
        return self.pos == other.pos
    def __lt__(self, other):
        return self.score < other.score
'''

def astar(
    start,
    goal,
    out_of_bounds_func=None,
    neighbor_func=None,
    heuristic=None,
    eq_func=None,
    cost_func=None,
    max_iterations=4000,
    heuristic_weight=1.0,
    return_stats=False,
):
    closed_set = set() # set of nodes already evaluated
    came_from = {} # set of discovered nodes to be evaluated
    gscore = {start:0} # cost of going from start to start is 0
    start_hscore = heuristic(start, goal)
    fscore = {start:heuristic_weight * start_hscore} # cost from start to goal starts at heuristic estimate
    open_heap = []
    heap_counter = count()

    heappush(open_heap, (fscore[start], start_hscore, next(heap_counter), start)) # add start node to open set along with best guess
    stats = {
        "success": 0,
        "stop_reason": "",
        "iterations": 0,
        "popped_nodes": 0,
        "expanded_nodes": 0,
        "generated_neighbors": 0,
        "rejected_out_of_bounds": 0,
        "skipped_closed": 0,
        "skipped_not_better": 0,
        "discovered_nodes": 1,
        "improved_nodes": 0,
        "pushed_open": 1,
        "max_open_heap_size": 1,
        "path_length": 0,
        "best_heuristic": start_hscore,
        "nodes_without_neighbors": 0,
    }

    def finish(success, output, stop_reason):
        stats["success"] = int(bool(success))
        stats["stop_reason"] = stop_reason
        if success:
            stats["path_length"] = len(output)
        if return_stats:
            return success, output, dict(stats)
        return success, output
    
    ct=0
    while open_heap: # while there are still nodes on the open heap
        ct+=1
        stats["iterations"] = ct
        if max_iterations is not None and ct > max_iterations:
            return finish(False, f"Exceeded max iterations ({max_iterations})", "max_iterations")

        _current_fscore, current_hscore, _current_counter, current = heappop(open_heap) # get the smallest node in the heap
        stats["popped_nodes"] += 1
        if current_hscore < stats["best_heuristic"]:
            stats["best_heuristic"] = current_hscore
                
        if eq_func(current, goal): # if reached goal 
            #print("Reached goal:", current.v, goal.v)
            data = []
            while current in came_from: # reconstruct path
                data.append(current)
                current = came_from[current]
            return finish(True, data, "success") # finished

        closed_set.add(current) # add current node to explored set
        stats["expanded_nodes"] += 1
        neighbors = neighbor_func(current)
        stats["generated_neighbors"] += len(neighbors)
        if not neighbors:
            stats["nodes_without_neighbors"] += 1
        #print("Current:", current.v.pt, current.pieces[-1], len(neighbors))
        for neighbor in neighbors: # for each neighbor of the current node
            if out_of_bounds_func and out_of_bounds_func(neighbor):
                stats["rejected_out_of_bounds"] += 1
                continue

            step_cost = cost_func(current, neighbor) if cost_func is not None else 1
            tentative_g_score = gscore[current] + step_cost # cost from start node to neighbor
                        
            if neighbor in closed_set: # and tentative_g_score >= gscore.get(neighbor, 0):
                stats["skipped_closed"] += 1
                continue # explored already and we reached it cheaper than current gscore
                
            # https://stackoverflow.com/questions/62531674/speed-up-a-implementation-in-python
            if tentative_g_score < gscore.get(neighbor, 0) or neighbor not in fscore: # not in [i[1] for i in open_heap]:
                if neighbor in fscore:
                    stats["improved_nodes"] += 1
                else:
                    stats["discovered_nodes"] += 1
                # we didn't discover this neighbor before or we can get to it cheaper than before
                came_from[neighbor] = current # update the parent list
                gscore[neighbor] = tentative_g_score
                hscore = heuristic(neighbor, goal)
                fscore[neighbor] = tentative_g_score + heuristic_weight * hscore
                #print(ct, "Neighbor:", neighbor.s, fscore[neighbor], neighbor.v.pt, neighbor.pieces[-1], SEGMENTS[neighbor.pieces[-1][0]])
                heappush(open_heap, (fscore[neighbor], hscore, next(heap_counter), neighbor)) # add neighbor to the open set
                stats["pushed_open"] += 1
                if len(open_heap) > stats["max_open_heap_size"]:
                    stats["max_open_heap_size"] = len(open_heap)
            else:
                stats["skipped_not_better"] += 1
        #input("done neighbors")
                
    return finish(False, "no path after checking all nodes", "frontier_exhausted") # couldn't find a path

'''Here is an example of using my algo with a numpy array,
   astar(array, start, destination)
   astar function returns a list of points (shortest path)

nmap = numpy.array([
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [1,1,1,1,1,1,1,1,1,1,1,1,0,1],
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [1,0,1,1,1,1,1,1,1,1,1,1,1,1],
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [1,1,1,1,1,1,1,1,1,1,1,1,0,1],
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [1,0,1,1,1,1,1,1,1,1,1,1,1,1],
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [1,1,1,1,1,1,1,1,1,1,1,1,0,1],
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0]])
    
print(astar(nmap, (0,0), (10,13)))
'''
