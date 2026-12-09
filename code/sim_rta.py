"""Runtime assurance: companion freeze while flying a committed trajectory.

1D longitudinal model. The companion freezes when the edge of known free
space is 22 m ahead (25 m obstacle, 3 m margin). The FCU holds the last
velocity setpoint until its staleness timeout, then brakes at 6 m/s^2 through
a 50 ms first-order actuator lag. For each timeout we report the stopping
distance from 15 m/s and the highest speed that still stops inside known
free space (found by bisection).
"""
import numpy as np
from common import dump
FREE, A_BRAKE, TAU, DT = 22.0, 6.0, 0.05, 1e-4

def stop_dist(v0, to):
    x, v, a, t = 0.0, v0, 0.0, 0.0
    while v > 0:
        a_cmd = 0.0 if t < to else -A_BRAKE
        a += (a_cmd - a) * DT / TAU; v += a * DT; x += v * DT; t += DT
    return x

rows = []
for to in [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]:
    lo, hi = 1.0, 30.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if stop_dist(mid, to) <= FREE else (lo, mid)
    rows.append(dict(timeout_s=to, stop_dist_from_15mps_m=round(stop_dist(15.0, to), 2), max_safe_speed_mps=round(lo, 2)))
    print(rows[-1])
dump("rta", dict(rows=rows, known_free_m=FREE, decel=A_BRAKE, tau=TAU))
