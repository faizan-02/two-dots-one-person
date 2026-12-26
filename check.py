"""Mark an answer against the published camera positions. The only file that reads them.

python check.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import two_dots
from geometry import Camera, lens
from people import find

HERE, SIZE = Path(__file__).resolve().parent, (1920, 1080)
LENS = {"a": next((HERE / "cameras").glob("*G299.krtd")), "b": next((HERE / "cameras").glob("*G330.krtd"))}


COURT = 3.66 / 4.01


def truth(side, scale=COURT):
    v = [float(x) for x in LENS[side].read_text().split()]
    # The court markings show that the published positions are too large: the lane and the centre circle, 12 feet (3.66 m)
    # on a US court, come out at 3.97 to 4.04 m in both cameras. So the published distances are scaled down
    return Camera.known(np.array(v[9:18]).reshape(3, 3), np.array(v[18:21]) * scale)


def people(day, side, per_second=1.0, **part):
    name = {"a": "G299", "b": "G330"}[side]
    return two_dots.standing(find(HERE / f"footage/hall-{day}-{name}.avi", per_second, **part), lens(LENS[side]), SIZE)


def same_people(people_a, people_b, near=0.8):
    """Who is who, decided with the TRUE positions: rows of feet in A, feet in B."""
    a, b, rows = truth("a"), truth("b"), []
    people_a, people_b = two_dots.lean(people_a, a, lens(LENS["a"])), two_dots.lean(people_b, b, lens(LENS["b"]))
    for t in sorted(set(people_a) & set(people_b)):
        fa, fb = people_a[t][0], people_b[t][0]
        pa, pb = a.floor(fa), b.floor(fb)
        inside = lambda p: np.isfinite(p).all(1) & (np.abs(p) < 14).all(1)
        fa, fb, pa, pb = fa[inside(pa)], fb[inside(pb)], pa[inside(pa)], pb[inside(pb)]
        gap = np.linalg.norm(pa[:, None] - pb[None], axis=2)
        for i, j in zip(*linear_sum_assignment(np.minimum(gap, 2 * near))):
            others = np.r_[np.delete(gap[i], j), np.delete(gap[:, j], i), 99]
            if gap[i, j] < near and others.min() > 1.5:  # nobody else close enough to mix up
                rows.append([*fa[i], *fb[j]])
    return np.array(rows).reshape(-1, 4)


def gaps(camera_a, camera_b, same):
    """Metres between the two dots of one person."""
    return np.linalg.norm(camera_a.floor(same[:, :2]) - camera_b.floor(same[:, 2:]), axis=1)


def mark(numbers, same):
    (a, b), ta, tb = two_dots.cameras(numbers), truth("a"), truth("b")
    here, there = a.R @ (b.centre - a.centre), ta.R @ (tb.centre - ta.centre)
    turn, true_turn = b.R @ a.R.T, tb.R @ ta.R.T
    gap = gaps(a, b, same)
    return {"position_error_m": float(np.linalg.norm(here - there)),
            "angle_error_deg": float(np.degrees(np.arccos(np.clip((np.trace(turn @ true_turn.T) - 1) / 2, -1, 1)))),
            "distance_between_cameras_m": float(np.linalg.norm(here)), "true_distance_m": float(np.linalg.norm(there)),
            "dots_apart_median_m": float(np.median(gap)), "dots_apart_90_percent_m": float(np.percentile(gap, 90)), "people_checked": len(gap)}


if __name__ == "__main__":
    a, b = people("03-12", "a"), people("03-12", "b")
    result = two_dots.answer(a, b, lens(LENS["a"]), lens(LENS["b"]))
    print({k: v for k, v in result.items() if k not in ("numbers", "pairs")})
    same = same_people(a, b)
    best = gaps(truth("a"), truth("b"), same)
    print("With the true positions the dots are", round(float(np.median(best)), 2), "m apart (90%:", round(float(np.percentile(best, 90)), 2), "m)")
    if "numbers" in result:
        marks = mark(result["numbers"], same)
        print(json.dumps(marks, indent=1))
        (HERE / "output" / "check.json").write_text(json.dumps({"tool": marks, "true_positions_median_m": float(np.median(best)),
                                                              "numbers": list(result["numbers"]), "sure": result["sure"], "why": result["why"]}, indent=1))
