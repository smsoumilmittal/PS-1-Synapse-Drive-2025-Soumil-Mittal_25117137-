import json
import heapq
import numpy as np
from pathlib import Path

GRID_SIZE = 20

# =============================
# BASE COSTS (official)
# =============================
BASE_COST = {
    "desert": {
        "sand": 1.2,
        "hazard": 3.7,
        "start": 1.2,
        "goal": 2.2,
    },
    "forest": {
        "ground": 1.5,
        "hazard": 2.8,
        "start": 1.5,
        "goal": 2.2,
    },
    "lab": {
        "floor": 1.0,
        "hazard": 3.0,
        "start": 1.0,
        "goal": 2.2,
    }
}

WALLS = {"wall_1", "wall_2"}

# =============================
# LOAD BOOST FIELD (FIXED)
# =============================
def load_boost(json_path):
    """
    Returns boost[i][j] as float grid
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    boost_raw = data["boost"]   # ✅ THIS IS THE KEY FIX

    boost = np.zeros((GRID_SIZE, GRID_SIZE), dtype=float)
    for i in range(GRID_SIZE):
        for j in range(GRID_SIZE):
            boost[i][j] = float(boost_raw[i][j])

    return boost


# =============================
# FIND START & GOAL
# =============================
def find_start_goal(class_grid):
    start = goal = None
    for i in range(GRID_SIZE):
        for j in range(GRID_SIZE):
            if class_grid[i][j] == "start":
                start = (i, j)
            elif class_grid[i][j] == "goal":
                goal = (i, j)

    if start is None or goal is None:
        return None, None

    return start, goal


# =============================
# DIJKSTRA WITH BOOST
# =============================
def dijkstra(class_grid, terrain, boost):
    start, goal = find_start_goal(class_grid)
    if start is None or goal is None:
        return [], float("inf")

    INF = 1e9
    dist = np.full((GRID_SIZE, GRID_SIZE), INF)
    parent = {}

    pq = []
    dist[start] = 0.0
    heapq.heappush(pq, (0.0, start))

    moves = [(-1,0),(1,0),(0,-1),(0,1)]

    while pq:
        d, (x, y) = heapq.heappop(pq)

        if (x, y) == goal:
            break

        if d > dist[x][y]:
            continue

        for dx, dy in moves:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE):
                continue

            tile = class_grid[nx][ny]
            if tile in WALLS:
                continue

            base = BASE_COST[terrain].get(tile, 5.0)
            step_cost = base - boost[nx][ny]

            nd = d + step_cost
            if nd < dist[nx][ny]:
                dist[nx][ny] = nd
                parent[(nx, ny)] = (x, y)
                heapq.heappush(pq, (nd, (nx, ny)))

    # reconstruct path
    path = []
    cur = goal
    while cur != start:
        path.append(cur)
        cur = parent.get(cur)
        if cur is None:
            return [], float("inf")

    path.append(start)
    path.reverse()

    return path, dist[goal]


# =============================
# PATH TO MOVES
# =============================
def path_to_moves(path):
    res = []
    for (x1,y1),(x2,y2) in zip(path,path[1:]):
        if x2 == x1+1: res.append("d")
        elif x2 == x1-1: res.append("u")
        elif y2 == y1+1: res.append("r")
        elif y2 == y1-1: res.append("l")
    return "".join(res)
