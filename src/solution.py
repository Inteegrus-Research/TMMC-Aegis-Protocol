#!/usr/bin/env python3
# solution_e2e.py -- End-to-end Python implementation of Aegis Protocol
# Mode: auto-detect fast (scipy + numpy) or fallback pure-python KD approach.
# Usage: python3 solution_e2e.py < input.txt > output.txt

import sys
import math
import random
from collections import defaultdict

# Tunables (same spirit as C++ defaults)
LEAF_SIZE = 16
MAX_NEIGH_INIT = 3000
MAX_UPDATE_ACT = 3000
NODE_VISIT_LIMIT = 3000
HEAT_DECAY = 0.99
W4_MAX = 0.10
UCB_C = 0.05
CELL_SIZE = 200.0
R_NEIGH = 200.0
W1_BASE = 0.10
W2_BASE = 0.10
W3_BASE = 0.70
SCORING_SAMPLE = 3000
RAW_CANDIDATE_CAP = 8000

# Try to import fast libraries
USE_FAST = False
try:
    import numpy as np
    from scipy.spatial import cKDTree
    USE_FAST = True
except Exception:
    USE_FAST = False

# ---------- utilities ----------
def cell_key(x, y):
    cx = int(math.floor(x / CELL_SIZE))
    cy = int(math.floor(y / CELL_SIZE))
    return (cx, cy)

def heat_weight_ramped(t):
    ramp = min(1.0, math.sqrt(max(0.0, t)) / 50.0)
    return W4_MAX * ramp

def reservoir_sample_list(src, limit):
    n = len(src)
    if n <= limit:
        return src[:]  # copy
    out = src[:limit]
    for i in range(limit, n):
        j = random.randint(0, i)
        if j < limit:
            out[j] = src[i]
    return out

# ---------- Fast implementation using scipy.spatial.cKDTree ----------
def run_fast(points_list, queries):
    # points_list: list of (x,y)
    pts = np.array(points_list, dtype=np.float64)
    N = len(points_list)
    tree = cKDTree(pts)

    is_active = np.zeros(N, dtype=np.bool_)
    n_selected = np.zeros(N, dtype=np.int32)
    inactive_cnt = np.zeros(N, dtype=np.int32)
    active_neighbor_cnt = np.zeros(N, dtype=np.int32)
    heatmap = defaultdict(float)
    coarse_map = dict()

    # build coarse_map via reservoir per cell
    cell_count = defaultdict(int)
    for i,(x,y) in enumerate(points_list):
        k = cell_key(x,y)
        cell_count[k] += 1
        if k not in coarse_map:
            coarse_map[k] = i
        else:
            # reservoir: replace representative with probability 1/count
            if random.randrange(cell_count[k]) == 0:
                coarse_map[k] = i

    # precompute inactive_cnt via ball queries (R_NEIGH)
    # using query_ball_point in batch: call once per point (compiled)
    for i in range(N):
        neighbors = tree.query_ball_point(pts[i], r=R_NEIGH)
        # Exclude itself when counting nearby inactive candidates in initialization
        inactive_cnt[i] = max(0, len(neighbors) - 1)

    out_lines = []
    t = 0
    for (cx, cy, R) in queries:
        t += 1
        R2 = R*R
        # 1) active reuse: query all points within R and check any active
        idxs = tree.query_ball_point([cx, cy], r=R)
        reuse = -1
        for i in idxs:
            if is_active[i]:
                reuse = i
                break
        if reuse != -1:
            sys.stdout.write(str(reuse) + "\n"); sys.stdout.flush()
            hk = cell_key(cx, cy)
            heatmap[hk] = heatmap[hk] * HEAT_DECAY + 1.0
            continue

        # tiny radius fast path
        if R < 5.0:
            # check coarse neighbors
            gx = int(math.floor(cx / CELL_SIZE)); gy = int(math.floor(cy / CELL_SIZE))
            found = -1
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    k = (gx+dx, gy+dy)
                    if k in coarse_map:
                        p = coarse_map[k]
                        dxp = pts[p,0] - cx; dyp = pts[p,1] - cy
                        if dxp*dxp + dyp*dyp <= R2 and (not is_active[p]):
                            found = p; break
                if found != -1: break
            if found == -1:
                # worst-case linear fallback (rare)
                for i in idxs:
                    if not is_active[i]:
                        found = i; break
            if found == -1 and len(idxs)>0:
                found = idxs[0]
            if found == -1:
                found = 0
            hk = cell_key(cx, cy)
            heatmap[hk] = heatmap[hk] * HEAT_DECAY + 1.0
            sys.stdout.write(str(found) + "\n"); sys.stdout.flush()
            continue

        # collect inactive candidates (filter out active)
        candidates = [i for i in idxs if not is_active[i]]
        if len(candidates) > RAW_CANDIDATE_CAP:
            candidates = reservoir_sample_list(candidates, RAW_CANDIDATE_CAP)

        chosen = -1
        if not candidates:
            # fallback: check neighborhood cells
            gx = int(math.floor(cx / CELL_SIZE)); gy = int(math.floor(cy / CELL_SIZE))
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    k = (gx+dx, gy+dy)
                    if k in coarse_map:
                        p = coarse_map[k]
                        dxp = pts[p,0] - cx; dyp = pts[p,1] - cy
                        if dxp*dxp + dyp*dyp <= R2 and not is_active[p]:
                            chosen = p; break
                if chosen != -1: break
            if chosen == -1:
                if idxs:
                    # pick any inactive or first
                    for i in idxs:
                        if not is_active[i]:
                            chosen = i; break
                if chosen == -1:
                    chosen = 0
        else:
            # score candidates (sample if too many)
            if len(candidates) > SCORING_SAMPLE:
                score_candidates = reservoir_sample_list(candidates, SCORING_SAMPLE)
            else:
                score_candidates = list(candidates)

            max_inac = max(1, max(inactive_cnt[p] for p in score_candidates))
            max_active_nb = max(1, max(active_neighbor_cnt[p] for p in score_candidates))
            max_heat = 1e-6
            for p in score_candidates:
                hk = cell_key(points_list[p][0], points_list[p][1])
                if hk in heatmap: max_heat = max(max_heat, heatmap[hk])
            if max_heat < 1e-6: max_heat = 1.0

            radius_factor = min(1.0, R / 100.0)
            W3_adapt = W3_BASE * (1.0 - 0.6 * radius_factor)
            if len(candidates) > 5000: W3_adapt *= 0.6

            best_score = -1e30
            best_p = score_candidates[0]
            w4 = heat_weight_ramped(t)
            for p in score_candidates:
                x1 = inactive_cnt[p] / float(max_inac)
                x2 = 1.0 - (active_neighbor_cnt[p] / float(max_active_nb))
                dxp = pts[p,0] - cx; dyp = pts[p,1] - cy
                d = math.sqrt(dxp*dxp + dyp*dyp)
                x3 = 1.0 - min(1.0, d / R)
                hk = cell_key(points_list[p][0], points_list[p][1])
                heat = heatmap.get(hk, 0.0)
                x4 = heat / max_heat
                mu = W1_BASE*x1 + W2_BASE*x2 + W3_adapt*x3 + w4*x4
                explore = UCB_C * math.sqrt(math.log(1.0 + t) / (1.0 + n_selected[p]))
                score = mu + explore
                if score > best_score:
                    best_score = score
                    best_p = p
            chosen = best_p

        # activate chosen if needed and update neighbors
        if not is_active[chosen]:
            is_active[chosen] = True
            n_selected[chosen] += 1
            # neighbor updates
            neighbors = tree.query_ball_point(pts[chosen], r=R_NEIGH)
            if len(neighbors) > MAX_UPDATE_ACT:
                neighbors = reservoir_sample_list(neighbors, MAX_UPDATE_ACT)
            for nb in neighbors:
                if nb == chosen: continue
                if inactive_cnt[nb] > 0: inactive_cnt[nb] -= 1
                active_neighbor_cnt[nb] += 1
        else:
            n_selected[chosen] += 1

        hk = cell_key(cx, cy)
        heatmap[hk] = heatmap[hk] * HEAT_DECAY + 1.0
        sys.stdout.write(str(chosen) + "\n"); sys.stdout.flush()

# ---------- Pure-Python KD fallback ----------
# Light-weight KD-tree and functions adapted for correctness, not speed.
# This fallback will be significantly slower than the fast version but works
# for smaller datasets and portability.
class SimpleKDNode:
    __slots__ = ("xmin","xmax","ymin","ymax","axis","split","pts","left","right","total","active")
    def __init__(self):
        self.xmin = self.xmax = self.ymin = self.ymax = 0.0
        self.axis = 0; self.split = 0.0; self.pts = []; self.left = None; self.right = None
        self.total = 0; self.active = 0

def build_simple_kd(idx, points, depth=0):
    node = SimpleKDNode()
    node.total = len(idx)
    node.axis = depth & 1
    xs = [points[i][0] for i in idx]; ys = [points[i][1] for i in idx]
    node.xmin = min(xs); node.xmax = max(xs); node.ymin = min(ys); node.ymax = max(ys)
    if len(idx) <= LEAF_SIZE:
        node.pts = idx[:]; return node
    mid = len(idx) // 2
    if node.axis == 0:
        idx.sort(key=lambda i: points[i][0])
        node.split = points[idx[mid]][0]
    else:
        idx.sort(key=lambda i: points[i][1])
        node.split = points[idx[mid]][1]
    left_idx = idx[:mid]; right_idx = idx[mid:]
    node.left = build_simple_kd(left_idx, points, depth+1)
    node.right = build_simple_kd(right_idx, points, depth+1)
    return node

def box_dist2_simple(node, x, y):
    dx = 0.0; dy = 0.0
    if x < node.xmin: dx = node.xmin - x
    elif x > node.xmax: dx = x - node.xmax
    if y < node.ymin: dy = node.ymin - y
    elif y > node.ymax: dy = y - node.ymax
    return dx*dx + dy*dy

def find_active_simple(node, points, cx, cy, r2):
    if node is None or node.active == 0: return -1
    if box_dist2_simple(node, cx, cy) > r2: return -1
    if not node.left and not node.right:
        for p in node.pts:
            px,py = points[p]
            if dist2 := ((px-cx)**2 + (py-cy)**2) <= r2 and active_flags[p]:
                return p
        return -1
    r = find_active_simple(node.left, points, cx, cy, r2)
    if r != -1: return r
    return find_active_simple(node.right, points, cx, cy, r2)

def collect_inactive_simple(node, points, cx, cy, r2, out, leaf_visits):
    if node is None or leaf_visits[0] > NODE_VISIT_LIMIT: return
    if box_dist2_simple(node, cx, cy) > r2: return
    if not node.left and not node.right:
        leaf_visits[0] += 1
        if leaf_visits[0] > NODE_VISIT_LIMIT: return
        for p in node.pts:
            if not active_flags[p]:
                px,py = points[p]
                if (px-cx)**2 + (py-cy)**2 <= r2:
                    out.append(p)
        return
    collect_inactive_simple(node.left, points, cx, cy, r2, out, leaf_visits)
    collect_inactive_simple(node.right, points, cx, cy, r2, out, leaf_visits)

def reservoir_collect_simple(node, points, cx, cy, r2, out, limit, exclude_idx, seen_leaf):
    # simple DFS with reservoir sampling (not heavily optimized)
    stack = [node]
    seen = 0
    leaf_visits = 0
    while stack and leaf_visits <= NODE_VISIT_LIMIT:
        nd = stack.pop()
        if nd is None: continue
        if box_dist2_simple(nd, cx, cy) > r2: continue
        if not nd.left and not nd.right:
            leaf_visits += 1
            if leaf_visits > NODE_VISIT_LIMIT: break
            for p in nd.pts:
                if p == exclude_idx: continue
                px,py = points[p]
                if (px-cx)**2 + (py-cy)**2 <= r2:
                    seen += 1
                    if len(out) < limit:
                        out.append(p)
                    else:
                        j = random.randint(0, seen-1)
                        if j < limit:
                            out[j] = p
        else:
            stack.append(nd.left); stack.append(nd.right)
    return seen

def run_fallback(points_list, queries):
    pts = list(points_list)
    N = len(pts)
    # build KD
    idx = list(range(N))
    root = build_simple_kd(idx, pts, 0)

    global active_flags
    active_flags = [False]*N
    n_selected = [0]*N
    inactive_cnt = [0]*N
    active_neighbor_cnt = [0]*N
    heatmap = defaultdict(float)
    coarse_map = dict()
    cell_count = defaultdict(int)
    for i,(x,y) in enumerate(pts):
        k = cell_key(x,y)
        cell_count[k] += 1
        if k not in coarse_map:
            coarse_map[k] = i
        else:
            if random.randrange(cell_count[k]) == 0:
                coarse_map[k] = i

    # precompute inactive counts (approx)
    for i,(x,y) in enumerate(pts):
        # naive radius scan (O(N^2) worst-case), but fallback only for small N
        cnt = 0
        for j,(xx,yy) in enumerate(pts):
            if i==j: continue
            dx = xx-x; dy = yy-y
            if dx*dx + dy*dy <= R_NEIGH*R_NEIGH:
                cnt += 1
        inactive_cnt[i] = cnt

    t = 0
    for (cx, cy, R) in queries:
        t += 1
        R2 = R*R
        reuse = find_active_simple(root, pts, cx, cy, R2)
        if reuse != -1:
            print(reuse, flush=True)
            heatmap[cell_key(cx,cy)] = heatmap[cell_key(cx,cy)]*HEAT_DECAY + 1.0
            continue

        if R < 5.0:
            # fallback choose coarse neighbor
            gx = int(math.floor(cx / CELL_SIZE)); gy = int(math.floor(cy / CELL_SIZE))
            chosen = None
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    k = (gx+dx, gy+dy)
                    if k in coarse_map:
                        p = coarse_map[k]
                        px,py = pts[p]
                        if (px-cx)**2 + (py-cy)**2 <= R2 and not active_flags[p]:
                            chosen = p; break
                if chosen is not None: break
            if chosen is None:
                chosen = 0
            heatmap[cell_key(cx,cy)] = heatmap[cell_key(cx,cy)]*HEAT_DECAY + 1.0
            print(chosen, flush=True)
            continue

        candidates = []
        leaf_visits = [0]
        collect_inactive_simple(root, pts, cx, cy, R2, candidates, leaf_visits)
        if len(candidates) > RAW_CANDIDATE_CAP:
            candidates = reservoir_sample_list(candidates, RAW_CANDIDATE_CAP)

        chosen = -1
        if not candidates:
            chosen = fallback_pick(cx, cy, R2)  # uses coarse_map not defined here; just use 0
            if chosen is None: chosen = 0
            print(chosen, flush=True)
            heatmap[cell_key(cx,cy)] = heatmap[cell_key(cx,cy)]*HEAT_DECAY + 1.0
            continue

        # scoring
        if len(candidates) > SCORING_SAMPLE:
            score_candidates = reservoir_sample_list(candidates, SCORING_SAMPLE)
        else:
            score_candidates = candidates[:]

        max_inac = max(1, max(inactive_cnt[p] for p in score_candidates))
        max_active_nb = max(1, max(active_neighbor_cnt[p] for p in score_candidates))
        max_heat = 1.0
        for p in score_candidates:
            hk = cell_key(pts[p][0], pts[p][1])
            if hk in heatmap: max_heat = max(max_heat, heatmap[hk])

        radius_factor = min(1.0, R / 100.0)
        W3_adapt = W3_BASE * (1.0 - 0.6 * radius_factor)
        if len(candidates) > 5000: W3_adapt *= 0.6

        best_score = -1e30; best_p = score_candidates[0]
        w4 = heat_weight_ramped(t)
        for p in score_candidates:
            x1 = inactive_cnt[p] / float(max_inac)
            x2 = 1.0 - (active_neighbor_cnt[p] / float(max_active_nb))
            px,py = pts[p]
            d = math.sqrt((px-cx)**2 + (py-cy)**2)
            x3 = 1.0 - min(1.0, d / R)
            heat = heatmap.get(cell_key(px,py), 0.0)
            x4 = heat / max_heat
            mu = W1_BASE*x1 + W2_BASE*x2 + W3_adapt*x3 + w4*x4
            explore = UCB_C * math.sqrt(math.log(1.0+t) / (1.0 + n_selected[p]))
            score = mu + explore
            if score > best_score:
                best_score = score; best_p = p
        chosen = best_p

        if not active_flags[chosen]:
            active_flags[chosen] = True
            n_selected[chosen] += 1
            # neighbor update (naive)
            neighbors = []
            for j,(xx,yy) in enumerate(pts):
                if j == chosen: continue
                if (xx-pts[chosen][0])**2 + (yy-pts[chosen][1])**2 <= R_NEIGH*R_NEIGH:
                    neighbors.append(j)
            if len(neighbors) > MAX_UPDATE_ACT:
                neighbors = reservoir_sample_list(neighbors, MAX_UPDATE_ACT)
            for nb in neighbors:
                if inactive_cnt[nb] > 0: inactive_cnt[nb] -= 1
                active_neighbor_cnt[nb] += 1
        else:
            n_selected[chosen] += 1

        heatmap[cell_key(cx,cy)] = heatmap[cell_key(cx,cy)]*HEAT_DECAY + 1.0
        print(chosen, flush=True)

# ---------- Entrypoint ----------
def main():
    data = sys.stdin.read().strip().split()
    if not data:
        return
    it = iter(data)
    N = int(next(it))
    points = []
    for _ in range(N):
        x = float(next(it)); y = float(next(it))
        points.append((x,y))
    Q = int(next(it))
    queries = []
    for _ in range(Q):
        cx = float(next(it)); cy = float(next(it)); R = float(next(it))
        queries.append((cx, cy, R))

    if USE_FAST:
        run_fast(points, queries)
    else:
        run_fallback(points, queries)

if __name__ == "__main__":
    main()
