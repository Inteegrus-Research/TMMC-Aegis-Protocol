
---

# TMMC Aegis Protocol

**High-Performance Online Hitting Set Solver**

A spatial algorithm designed to solve a **large-scale online geometric hitting set problem** under strict performance constraints.
Developed for the **TMMC Algorithmic Challenge**.

The solver processes a sequence of disk queries and selects points to **minimize unique activations while maximizing reuse**, using spatial indexing and heuristic scoring.

---

# Problem Overview

Given:

• **N points** in 2D space
• **Q disk queries** arriving online

Each query provides:

```
(cx, cy, R)
```

representing a disk centered at `(cx, cy)` with radius `R`.

Goal:

For every query, return the **index of a point inside the disk**.

Constraint:

* Once a point is selected it becomes **active**
* Future queries can **reuse active points**
* Objective is to **minimize the number of unique activated points**

This corresponds to an **Online Geometric Hitting Set Problem**, which is **NP-Hard** offline.

Therefore the solution focuses on **high-quality heuristics with strong runtime guarantees**.

---

# Core Architecture

The solver combines several advanced techniques to achieve near real-time performance.

### 1. KD-Tree Spatial Index

A balanced KD-tree enables efficient range queries.

Used for:

* Disk intersection tests
* Candidate point retrieval
* Active point reuse

Expected query complexity:

```
O(log N)
```

---

### 2. Morton Ordering (Z-Curve)

Before building the KD-tree, points are reordered using **Morton encoding**.

Benefits:

• Improves cache locality
• Reduces memory traversal cost
• Improves branch prediction

---

### 3. Reservoir Sampling

When a disk contains thousands of points, scoring every candidate is expensive.

Reservoir sampling is used to create a **bounded candidate set**.

```
O(K) scoring instead of O(N)
```

Where:

```
K = 3000 (tunable)
```

---

### 4. Multi-Factor Heuristic Scoring

Each candidate point is scored using four features:

| Feature | Description               |
| ------- | ------------------------- |
| **x₁**  | Nearby inactive density   |
| **x₂**  | Active neighbor penalty   |
| **x₃**  | Distance from disk center |
| **x₄**  | Query heatmap frequency   |

Score formula:

```
score = w1*x1 + w2*x2 + w3*x3 + w4*x4 + exploration
```

Where exploration uses **Upper Confidence Bound (UCB)**:

```
exploration = C * sqrt(log(t) / (1 + selections))
```

This balances:

* **exploitation** (good known points)
* **exploration** (new promising regions)

---

### 5. Heatmap-Based Query Learning

A spatial heatmap tracks frequently queried regions.

Frequent areas receive higher priority, increasing reuse probability.

Heatmap value decays over time:

```
heat = heat * decay + 1
```

---

### 6. Coarse Spatial Fallback

A coarse spatial hash grid provides **constant-time fallback** when KD-tree traversal is expensive or fails.

This guarantees:

```
No worst-case timeouts
```

---

# Algorithm Workflow

For each query:

```
1. Try to reuse an active point (fast KD-tree lookup)

2. If none found:
   Collect inactive candidates within disk

3. Downsample candidate set using reservoir sampling

4. Score candidates using heuristic model

5. Select highest score

6. Activate the point and update statistics
```

---

# Performance Characteristics

| Metric            | Value              |
| ----------------- | ------------------ |
| Query Complexity  | ~O(log N)          |
| Memory            | O(N)               |
| Worst-case guard  | KD traversal limit |
| Candidate scoring | bounded            |

Test simulator results:

| Scenario     | Unique Activations | Reuse  |
| ------------ | ------------------ | ------ |
| Uniform      | ~2                 | 99.98% |
| Clusters     | ~4000              | ~60%   |
| Moving Front | ~2200              | ~77%   |
| Spiral       | ~2                 | 99.98% |

---

# Repository Structure

```
TMMC-Aegis-Protocol/
│
├── src/
│   ├── solution.cpp
│   └── solution_python.py
│
├── simulator/
│   ├── simulator.py
│   ├── sample_input.txt
│   └── sample_output.txt
│
├── docs/
│   ├── presentation.pdf
│   └── TMMC_PS-1.pdf
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

# Build Instructions

### Compile C++ Solver

```
g++ -O3 -march=native -std=c++17 src/solution.cpp -o solution
```

Run:

```
./solution < sample_input.txt
```

---

# Python Version

A research-oriented Python implementation is provided.

Install dependencies:

```
pip install -r requirements.txt
```

Run:

```
python src/solution_python.py < simulator/sample_input.txt
```

Note:

Python version is significantly slower and intended for experimentation.

---

# Example Input

```
5
0 0
10 0
0 10
10 10
5 5
3
5 5 6
0 0 2
9 9 3
```

Example Output

```
4
0
3
```

Each line corresponds to the index of the selected point.

---

# Key Takeaways

This project demonstrates:

* Spatial data structures
* Online optimization heuristics
* Large-scale geometric query processing
* Performance-oriented C++ engineering

Although the problem is theoretically NP-Hard, carefully designed heuristics can produce **near-optimal behavior in practice**.

---

# Author

**Inteegrus**

Electronics & Communication Engineering
Focus: **AI • Computational Neuroscience • Systems Engineering**

---

