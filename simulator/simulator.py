#!/usr/bin/env python3
# simulator.py
# Local harness to validate solution binary ./solution
# Produces logs and summary CSV for inclusion in presentation.

import subprocess, random, math, sys, time, csv, os

def gen_uniform(N=100000, Q=10000):
    pts = [(random.uniform(-1e6,1e6), random.uniform(-1e6,1e6)) for _ in range(N)]
    qs = [(random.uniform(-1e6,1e6), random.uniform(-1e6,1e6), random.uniform(1.0,100.0)) for _ in range(Q)]
    return pts, qs

def gen_clusters(N=100000, Q=10000, clusters=5):
    centers = [(random.uniform(-9e5,9e5), random.uniform(-9e5,9e5)) for _ in range(clusters)]
    pts=[]
    for i in range(N):
        cx,cy = random.choice(centers)
        pts.append((random.gauss(cx,5000), random.gauss(cy,5000)))
    qs=[]
    for i in range(Q):
        cx,cy = random.choice(centers)
        qs.append((random.gauss(cx,3000), random.gauss(cy,3000), random.uniform(10,80)))
    return pts, qs

def gen_moving_front(N=100000, Q=10000):
    pts = [(random.uniform(0,1e6), random.uniform(0,1e6)) for _ in range(N)]
    qs=[]
    for i in range(Q):
        frac = i / Q
        target_x = 100000 + 800000*frac
        target_y = 100000 + 800000*frac
        # pick a satellite near that front if any
        candidates = [p for p in pts if abs(p[0]-target_x)<8000 and abs(p[1]-target_y)<8000]
        if candidates:
            px,py = random.choice(candidates)
        else:
            px,py = random.choice(pts)
        r = random.uniform(10,100)
        qs.append((px+random.uniform(-r/2,r/2), py+random.uniform(-r/2,r/2), r))
    return pts, qs

def gen_spiral_adversary(N=100000, Q=10000):
    pts = [(random.uniform(0,1e6), random.uniform(0,1e6)) for _ in range(N)]
    qs=[]
    for i in range(Q):
        ang = 0.001 * i
        radius = 0.5 * i
        cx = 500000 + radius * math.cos(ang)
        cy = 500000 + radius * math.sin(ang)
        r = random.uniform(5,80)
        qs.append((cx+random.uniform(-r/2,r/2), cy+random.uniform(-r/2,r/2), r))
    return pts, qs

def gen_singularity(N=100000, Q=10000):
    pts = [(random.uniform(500000,500100), random.uniform(500000,500100)) for _ in range(N)]
    qs = [(500050.0, 500050.0, 100.0) for _ in range(Q)]
    return pts, qs

def run_solution(pts, qs, timeout=30.0):
    # Build input string
    inp = []
    inp.append(str(len(pts)))
    for x,y in pts:
        inp.append(f"{x:.6f} {y:.6f}")
    inp.append(str(len(qs)))
    for cx,cy,R in qs:
        inp.append(f"{cx:.6f} {cy:.6f} {R:.6f}")
    program_input = "\n".join(inp) + "\n"

    proc = subprocess.Popen(["./solution"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    try:
        start = time.time()
        out, err = proc.communicate(program_input, timeout=timeout)
        elapsed = time.time() - start
    except subprocess.TimeoutExpired:
        proc.kill()
        return {"status":"TIMEOUT", "elapsed": None, "out":None, "err":None}

    if out is None:
        return {"status":"NOOUTPUT", "elapsed": elapsed, "out":out, "err":err}

    lines = [l.strip() for l in out.strip().splitlines() if l.strip()!='']

    if len(lines) != len(qs):
        return {"status":"MISMATCH", "elapsed": elapsed, "out":lines, "err":err}

    # Compute Steam and reuse
    unique = set(lines)
    steam = len(unique)
    reuse_rate = 1.0 - (steam / len(qs))
    return {"status":"OK", "elapsed": elapsed, "steam": steam, "reuse": reuse_rate, "out":lines, "err":err}

def log_result(fname, testname, info, pts, qs):
    with open(fname, "a") as f:
        f.write(f"=== {testname} ===\n")
        f.write(f"Status: {info.get('status')}\n")
        if info.get('elapsed') is not None:
            f.write(f"Time (s): {info.get('elapsed'):.6f}\n")
        if info.get('steam') is not None:
            f.write(f"Steam (unique activated): {info.get('steam')}\n")
            f.write(f"Reuse rate: {info.get('reuse')*100:.2f}%\n")
        if info.get('status') != 'OK':
            f.write("Output snippet / error:\n")
            f.write(str(info.get('out') or info.get('err')) + "\n")
        # write a small sample of queries + answers for the slide
        f.write("Sample first 10 queries and chosen indices:\n")
        if info.get('out'):
            for i in range(min(10, len(qs))):
                cx,cy,R = qs[i]
                chosen = info['out'][i]
                f.write(f"Q{i+1}: center=({cx:.2f},{cy:.2f}), R={R:.2f} -> chosen={chosen}\n")
        f.write("\n")

if __name__ == "__main__":
    random.seed(42)
    tests = [
        ("Uniform", gen_uniform),
        ("Clusters", gen_clusters),
        ("Moving Front", gen_moving_front),
        ("Spiral Adversary", gen_spiral_adversary),
        ("Singularity", gen_singularity)
    ]
    logfile = "simulator_log.txt"
    if os.path.exists(logfile): os.remove(logfile)
    csvfile = "simulator_summary.csv"
    if os.path.exists(csvfile): os.remove(csvfile)
    with open(csvfile, "w", newline='') as csvf:
        writer = csv.writer(csvf)
        writer.writerow(["Test", "Status", "Time(s)", "Steam", "ReuseRate"])
        for name, gen in tests:
            print(f"Running test: {name} ...", flush=True)
            pts, qs = gen()
            start = time.time()
            info = run_solution(pts, qs, timeout=30.0)
            # log
            log_result(logfile, name, info, pts, qs)
            if info.get("status") == "OK":
                writer.writerow([name, info["status"], f"{info['elapsed']:.6f}", info['steam'], f"{info['reuse']*100:.2f}%"])
                print(f"{name}: OK, time {info['elapsed']:.4f}s, Steam={info['steam']}, Reuse={info['reuse']*100:.2f}%")
            else:
                writer.writerow([name, info["status"], "", "", ""])
                print(f"{name}: {info['status']}")
    print("Logs written to", logfile, "and", csvfile)
