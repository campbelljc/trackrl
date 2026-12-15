# trackrl

import math

class Point:
    def __init__(self, x=0, y=0, z=0):
        #assert type(x) in [int, float], type(x)
        self.x = x
        self.y = y
        self.z = z
    
    @classmethod
    def from_Point(cls, pt):
        return cls(pt.x, pt.y, pt.z)
    
    @classmethod
    def from_tuple(cls, tup):
        return cls(tup[0], tup[1], tup[2])
    
    def __add__(self, other):
        #print(type(self), type(other))
        return Point(self.x+other.x, self.y+other.y, self.z+other.z) #, self.d+other.d)
    
    def __str__(self):
        return f"<{self.x}, {self.y}, {self.z}>" #", {self.d}"
    
    def __repr__(self):
        return str(self)
    
    def __eq__(self, other):
        if type(other) is tuple:
            return self.x == other[0] and self.y == other[1] and self.z == other[2]
        elif other is None:
            return False
        return self.x == other.x and self.y == other.y and self.z == other.z #and self.d == other.d
        
    def __hash__(self):
        return hash((self.x, self.y, self.z)) #, self.d)))
    
    @classmethod
    def new(cls, pt):
        return cls(pt.x, pt.y, pt.z) #, pt.d)
    
    def tuple(self):
        return (self.x, self.y, self.z)
    
    def Rotate(self, direction):
        rotatedCoords = Point(0, 0)
        
        direction = direction & 3
        #print(direction)
        if direction == 3:
            rotatedCoords.x = -self.y;
            rotatedCoords.y = self.x;
            
        elif direction == 0:
            rotatedCoords.x = self.x;
            rotatedCoords.y = self.y;
            
        elif direction == 1:
            rotatedCoords.x = self.y;
            rotatedCoords.y = -self.x;
            
        elif direction == 2:
            rotatedCoords.x = -self.x;
            rotatedCoords.y = -self.y;

        else:
            raise Exception(direction)

        return rotatedCoords

class Vector:
    def __init__(self, pt, dir_=None): #, diag_=None):
        if type(pt) is Vector:
            self.pt = Point.new(pt.pt)
            self.direction = pt.direction
            #self.diag = pt.diag
        else:
            self.pt = pt
            self.direction = dir_
            #self.diag = diag_
    
    @classmethod
    def new(cls, v):
        return cls(Point.new(v.pt), v.direction) #, v.diag)
    
    def __eq__(self, other):
        return self.direction == other.direction and self.pt == other.pt #and self.diag == other.diag
    
    def __hash__(self):
        return hash(tuple((self.pt, self.direction))) #, self.diag)))
    
    def __str__(self):
        return f"{self.pt}, {self.direction}" #", {self.diag}"
    
    def __repr__(self):
        return f"{self.pt}, {self.direction}" #", {self.diag}"

COORDS_XY_STEP = 32
CoordsDirectionDelta = [
    Point( -COORDS_XY_STEP, 0 ),
    Point(               0, +COORDS_XY_STEP ),
    Point( +COORDS_XY_STEP, 0 ),
    Point(               0, -COORDS_XY_STEP ),
    Point( -COORDS_XY_STEP, +COORDS_XY_STEP ),
    Point( +COORDS_XY_STEP, +COORDS_XY_STEP ),
    Point( +COORDS_XY_STEP, -COORDS_XY_STEP ),
    Point( -COORDS_XY_STEP, -COORDS_XY_STEP )
]

def direction_is_opposite(direction, target_direction):
    return ((int(direction) & 3) - (int(target_direction) & 3)) % 4 == 2

def bounds_around_points(start_pt, goal_pt, margin):
    margin = int(max(0.0, margin))
    return (
        min(start_pt.x, goal_pt.x) - margin, max(start_pt.x, goal_pt.x) + margin,
        min(start_pt.y, goal_pt.y) - margin, max(start_pt.y, goal_pt.y) + margin,
        max(0, min(start_pt.z, goal_pt.z) - margin), min(250, max(start_pt.z, goal_pt.z) + margin),
    )

def out_of_bounds(col_data, bounds=None):
    if bounds is None:
        bounds = (-500, 500, -500, 500, 0, 250)
    min_x, max_x, min_y, max_y, min_z, max_z = bounds
    pt = col_data.v.pt
    return pt.x < min_x or pt.x > max_x or pt.y < min_y or pt.y > max_y or pt.z < min_z or pt.z > max_z

def point_manhattan_dist(p1, p2):
    return abs(p1.x - p2.x) + abs(p1.y - p2.y) + abs(p1.z - p2.z)

def project_piece_endpoint(vector, coords):
    pt = vector.pt + Point(coords.x // 32, coords.y // 32).Rotate(vector.direction ^ 2)
    pt.z = pt.z - coords.z_begin // 8 + coords.z_end // 8

    direction = ((int(vector.direction) & 3) + coords.rotation_end - coords.rotation_begin) & 3
    if coords.rotation_end & 4:
        direction |= 4
    else:
        pt = pt + Point(-CoordsDirectionDelta[direction].x // 32, -CoordsDirectionDelta[direction].y // 32)
    return pt, direction

TRACK_DIST_CACHE = {}
def manhattan_track_dist(c1, c2): # col datas as inputs
    data = (c1.v, c2.v)
    if data in TRACK_DIST_CACHE:
        return TRACK_DIST_CACHE[data]
    
    a, b = c1.v.pt, c2.v.pt
                
    manhattan_dist = point_manhattan_dist(b, a)
    
    ##track_def1, track_def2 = TRACK_DEFINITIONS[c1.pieces[-1][0]], TRACK_DEFINITIONS[c2.pieces[-1][0]]
    ##if vert_down and abs(b.z - a.z) == 0 and track_def1.vangle_end != track_def2.vangle_start: # TS_MAP[SEGMENTS[c1.pieces[-1][0]]]['OutputDegree'] != TS_MAP[SEGMENTS[c2.pieces[-1][0]]]['InputDegree']:
    ##    manhattan_dist += 10
    
    s_ab_x, s_ab_y = math.copysign(1, b.x-a.x), math.copysign(1, b.y-a.y)
    
    c = c1.v.pt + Point(-CoordsDirectionDelta[c1.v.direction].x//32, -CoordsDirectionDelta[c1.v.direction].y//32)
    
    s_ac_x, s_ac_y = math.copysign(1, c.x-a.x), math.copysign(1, c.y-a.y)
    
    # if 3 turn needed -> 9      ....3 turn needed if: 1) moving away, and 2) 90*
    # elif 2 turn needed -> 6    ....2 turn needed if:                     1) 180*
    # elif 1 turn needed -> 3    ....1 turn needed if: 1) moving closer,   2) 90*
    
    if b.x-a.x != 0 and c.x-a.x != 0 and s_ab_x != s_ac_x:
        #print("Three turns x")
        manhattan_dist += 9 # three turns
    elif b.y-a.y != 0 and c.y-a.y != 0 and s_ab_y != s_ac_y:
        #print("Three turns y")
        manhattan_dist += 9 # three turns
    elif c2.v.direction-c1.v.direction == 180 or c1.v.direction-c2.v.direction == 180:
        #print("Two turns - opposite direction")
        manhattan_dist += 6 # two turns
    elif abs(c2.v.direction-c1.v.direction) == 90:
        manhattan_dist += 3 # one turn
    
    TRACK_DIST_CACHE[data] = manhattan_dist
    return manhattan_dist

# adapted from https://www.geeksforgeeks.org/bresenhams-algorithm-for-3-d-line-drawing/
def Bresenham3D(x1, y1, z1, x2, y2, z2):
    ListOfPoints = []
    ListOfPoints.append((x1, y1, z1))
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    dz = abs(z2 - z1)
    if (x2 > x1):
        xs = 1
    else:
        xs = -1
    if (y2 > y1):
        ys = 1
    else:
        ys = -1
    if (z2 > z1):
        zs = 1
    else:
        zs = -1
  
    # Driving axis is X-axis"
    if (dx >= dy and dx >= dz):        
        p1 = 2 * dy - dx
        p2 = 2 * dz - dx
        while (x1 != x2):
            x1 += xs
            if (p1 >= 0):
                y1 += ys
                p1 -= 2 * dx
            if (p2 >= 0):
                z1 += zs
                p2 -= 2 * dx
            p1 += 2 * dy
            p2 += 2 * dz
            ListOfPoints.append((x1, y1, z1))
  
    # Driving axis is Y-axis"
    elif (dy >= dx and dy >= dz):       
        p1 = 2 * dx - dy
        p2 = 2 * dz - dy
        while (y1 != y2):
            y1 += ys
            if (p1 >= 0):
                x1 += xs
                p1 -= 2 * dy
            if (p2 >= 0):
                z1 += zs
                p2 -= 2 * dy
            p1 += 2 * dx
            p2 += 2 * dz
            ListOfPoints.append((x1, y1, z1))
  
    # Driving axis is Z-axis"
    else:        
        p1 = 2 * dy - dz
        p2 = 2 * dx - dz
        while (z1 != z2):
            z1 += zs
            if (p1 >= 0):
                y1 += ys
                p1 -= 2 * dz
            if (p2 >= 0):
                x1 += xs
                p2 -= 2 * dz
            p1 += 2 * dy
            p2 += 2 * dx
            ListOfPoints.append((x1, y1, z1))
    return [Point(x, y, z) for x, y, z in ListOfPoints]
