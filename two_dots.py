"""Work out where camera B is, compared with camera A, from people walking on a floor both can see.

python two_dots.py --a a.avi --b b.avi --lens-a a.krtd --lens-b b.krtd --output answer.json
Uses the videos and the lens details only. Says "I can't tell" when the video is not good enough.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.sparse import lil_matrix

from geometry import Camera, bend, lens, straighten
from people import find, overlap

PERSON = 1.72  # metres, average height of a standing adult with shoes. The only thing that sets the scale
REACH = 0.1  # metres, first guess of how far the toes are in front of the middle of a person


def cameras(numbers):
    """tilt, roll, height of A; tilt, roll, height, turn, x, y of B; reach."""
    reach = numbers[9] if len(numbers) > 9 else 0.0
    return Camera(*numbers[:3], reach=reach), Camera(*numbers[3:9], reach=reach)


def standing(found, lens_, size):
    """People who look upright and whole: {time: (feet, head, colour, box)} as straight-line directions."""
    width, height = size
    result = {}
    for time, boxes, confidence, colours in found:
        w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
        good = (confidence > 0.5) & (h / w > 1.9) & (h > 45)
        good &= (boxes[:, 0] > 4) & (boxes[:, 2] < width - 4) & (boxes[:, 1] > 4) & (boxes[:, 3] < height - 6)
        for i in np.flatnonzero(good):  # feet hidden behind someone nearer
            feet = [[boxes[i, 0], boxes[i, 3] - 0.15 * h[i], boxes[i, 2], boxes[i, 3]]]
            nearer = (boxes[:, 3] > boxes[i, 3] + 3) & (confidence > 0.3)
            if nearer.any() and overlap(feet, np.c_[boxes[:, :3], np.minimum(boxes[:, 3], boxes[i, 3])][nearer]).max() > 0.08:
                good[i] = False
        middle = (boxes[good, 0] + boxes[good, 2]) / 2
        result[round(time, 2)] = (straighten(np.c_[middle, boxes[good, 3]], lens_), straighten(np.c_[middle, boxes[good, 1]], lens_), colours[good],
                                  np.c_[middle, boxes[good, 1], boxes[good, 3]])
    return result


def lean(people, camera, lens_):
    """Boxes are upright but people lean in the picture, because of the lens and a camera that is not level.
    The middle of a box is the middle of the body, so move the feet and the head sideways, opposite ways."""
    if lens_ is None:
        return people
    result = {}
    for time, (feet, head, colour, box) in people.items():
        spot = np.nan_to_num(camera.floor(feet), nan=1e3)
        low, high = (bend(camera.see(np.c_[spot, np.full(len(spot), z)]), lens_) if len(spot) else np.zeros((0, 2)) for z in (0, PERSON))
        side = np.clip((high - low)[:, 0] * (box[:, 2] - box[:, 1]) / np.maximum((low - high)[:, 1], 1), -80, 80) / 2
        result[time] = (straighten(np.c_[box[:, 0] - side, box[:, 2]], lens_), straighten(np.c_[box[:, 0] + side, box[:, 1]], lens_), colour, box)
    return result


def heights(camera, feet, head):
    """How tall each person would be if this camera guess were right."""
    floor = camera.floor(feet)
    rays = np.c_[head, np.ones(len(head))] @ camera.R
    away = floor - camera.centre[:2]
    along = (rays[:, :2] * away).sum(1)
    return camera.centre[2] + rays[:, 2] * (away ** 2).sum(1) / np.where(np.abs(along) > 1e-9, along, 1e-9)


def level(people):
    """Tilt, roll and height above the floor of one camera, from people being about equally tall everywhere."""
    feet, head = (np.concatenate([p[i] for p in people.values()]) for i in (0, 1))
    if len(feet) < 30:
        return None, 0.0

    def misfit(numbers):
        tall = heights(Camera(*numbers), feet, head)
        return np.where(np.isfinite(tall) & (tall > 0.2), np.log(np.maximum(tall, 0.2) / PERSON), 2.0)

    best = min(((np.minimum(np.abs(misfit((t, r, h))), 0.15).mean(), t, r, h)
                for t in np.radians(np.arange(4, 60, 4)) for r in np.radians((-6, 0, 6)) for h in np.arange(2, 13, 0.5)))
    fit = least_squares(misfit, best[1:], loss="cauchy", f_scale=0.04, x_scale=(0.05, 0.05, 0.5))
    return fit.x, float((np.abs(misfit(fit.x)) < 0.12).mean())


def on_floor(people, camera, furthest=45):
    result = {}
    for time, (feet, head, colour, *_) in people.items():
        spot, tall = camera.floor(feet), heights(camera, feet, head)
        keep = np.isfinite(spot).all(1) & (np.abs(np.log(np.maximum(tall, 0.1) / PERSON)) < 0.2)
        keep &= np.linalg.norm(np.nan_to_num(spot, nan=1e9) - camera.centre[:2], axis=1) < furthest
        result[time] = (spot[keep], feet[keep], head[keep], colour[keep])
    return result


def turned(points, move):
    c, s = np.cos(move[..., 0]), np.sin(move[..., 0])
    x, y = points[..., 0], points[..., 1]
    return np.stack([c * x - s * y + move[..., 1], s * x + c * y + move[..., 2]], -1)


def packed(maps, times, most=30):
    most = max(1, min(most, max(len(maps[t][0]) for t in times)))
    spots, colours, real = np.full((len(times), most, 2), 1e6, np.float32), np.zeros((len(times), most, 3), np.float32), np.zeros((len(times), most), bool)
    for i, t in enumerate(times):
        n = min(most, len(maps[t][0]))
        spots[i, :n], colours[i, :n], real[i, :n] = maps[t][0][:n], maps[t][3][:n], True
    return spots, colours, real


def agreement(a, b, moves, near=1.0):
    """For each way of laying map B over map A: how many people land on each other, counting close ones more."""
    unlike = np.linalg.norm((a[1][:, :, None] - b[1][:, None])[..., 1:], axis=-1) > 45  # clearly other colours (light ignored)
    scores = []
    moves = np.asarray(moves, np.float32)
    for part in np.array_split(moves, max(1, len(moves) // 60)):
        moved = turned(b[0][None], part[:, None, None])
        gap = ((a[0][None, :, :, None] - moved[:, :, None]) ** 2).sum(-1)
        close = np.clip(1 - gap / near ** 2, 0, None) * ~unlike
        scores.append(np.minimum(close.max(3).sum((1, 2)), close.max(2).sum((1, 2))))
    return np.concatenate(scores)


def apart(moves, best, b):
    """Which guesses put camera B somewhere clearly different."""
    turn = np.abs((moves[:, 0] - best[0] + np.pi) % (2 * np.pi) - np.pi)
    middle = b[0][b[2]].mean(0)
    return (turn > np.radians(12)) | (np.linalg.norm(turned(middle, moves) - turned(middle, best), axis=1) > 2.5)


def lay_over(a, b, guesses=4000, seed=0):
    """Try many ways of laying map B over map A. Each guess: two people in A are the same two people in B."""
    random, moves = np.random.default_rng(seed), []
    enough = np.flatnonzero((a[2].sum(1) >= 2) & (b[2].sum(1) >= 2))
    if not len(enough):
        return np.zeros((0, 3)), np.zeros(0)
    for _ in range(guesses * 40):
        i = random.choice(enough)
        p, q = random.choice(np.flatnonzero(a[2][i]), 2, False), random.choice(np.flatnonzero(b[2][i]), 2, False)
        va, vb = a[0][i, p[1]] - a[0][i, p[0]], b[0][i, q[1]] - b[0][i, q[0]]
        la, lb = np.linalg.norm(va), np.linalg.norm(vb)
        if min(la, lb) < 3 or abs(np.log(la / lb)) > 0.12:
            continue
        turn = np.arctan2(va[1], va[0]) - np.arctan2(vb[1], vb[0])
        middle = turned(b[0][i, q].mean(0), np.array([turn, 0, 0]))
        moves.append([turn, *(a[0][i, p].mean(0) - middle)])
        if len(moves) == guesses:
            break
    if not moves:
        return np.zeros((0, 3)), np.zeros(0)
    moves = np.array(moves)
    some = np.linspace(0, len(a[0]) - 1, min(40, len(a[0]))).astype(int)
    first = agreement(tuple(v[some] for v in a), tuple(v[some] for v in b), moves)
    order = np.argsort(-first)
    other = order[apart(moves[order], moves[order[0]], b)]
    moves = moves[np.r_[order[:80], other[:80]]]  # the best guess, and the best guesses that say something else
    score = agreement(a, b, moves)
    order = np.argsort(-score)
    return moves[order], score[order]


def pairs(maps_a, maps_b, camera_a, camera_b, times, near):
    """The same person seen by both cameras at the same moment: feet and head in each."""
    rows = []
    for t in times:
        (_, fa, ha, ca), (_, fb, hb, cb) = maps_a[t], maps_b[t]
        if not len(fa) or not len(fb):
            continue
        a, b = camera_a.floor(fa), camera_b.floor(fb)
        gap = np.linalg.norm(a[:, None] - b[None], axis=2)
        gap[np.linalg.norm((ca[:, None] - cb[None])[..., 1:], axis=2) > 45] = 1e3
        for i, j in zip(*linear_sum_assignment(np.minimum(np.nan_to_num(gap, nan=1e3), near * 2))):
            if gap[i, j] < near:
                rows.append([t, *fa[i], *ha[i], *fb[j], *hb[j]])
    return np.array(rows).reshape(-1, 9)


def adjust(rows, start, focal, pixel=5.0):
    """Move both cameras and everyone's spot on the floor until all feet and heads line up as well as possible."""
    n = len(rows)
    a0, b0 = cameras(start)
    spots = (a0.floor(rows[:, 1:3]) + b0.floor(rows[:, 5:7])) / 2

    def misfit(v):
        (a, b), where, tall = cameras(v), v[10:10 + 2 * n].reshape(-1, 2), v[10 + 2 * n:]
        flat, high = np.zeros(n), np.c_[where, tall]
        parts = [(c.see(p) - seen) * focal / pixel for c, p, seen in
                 ((a, np.c_[a.toes(where), flat], rows[:, 1:3]), (a, high, rows[:, 3:5]),
                  (b, np.c_[b.toes(where), flat], rows[:, 5:7]), (b, high, rows[:, 7:9]))]
        return np.r_[np.stack(parts, 1).ravel(), (tall - PERSON) / 0.09, (v[9] - REACH) / 0.1]

    shape = lil_matrix((9 * n + 1, 10 + 3 * n), dtype=int)
    shape[9 * n, 9] = 1
    for i in range(n):
        shape[8 * i:8 * i + 8, :10] = 1
        shape[8 * i:8 * i + 8, 10 + 2 * i:12 + 2 * i] = 1
        shape[8 * i:8 * i + 8, 10 + 2 * n + i] = 1
        shape[8 * n + i, 10 + 2 * n + i] = 1
    fit = least_squares(misfit, np.r_[start, spots.ravel(), np.full(n, PERSON)], jac_sparsity=shape, loss="soft_l1",
                        x_scale=np.r_[[.02, .02, .3] * 2, .02, .3, .3, .1, np.full(2 * n, .3), np.full(n, .1)], max_nfev=40)
    return fit.x[:10]


def solve(people_a, people_b, lens_a, lens_b, most=500, seed=0):
    """Both cameras, or the reason why not. Camera A stands at (0, 0) and points along the map."""
    times = sorted(set(people_a) & set(people_b))
    people_a, people_b = {t: people_a[t] for t in times}, {t: people_b[t] for t in times}
    focal = (lens_a[0][0, 0] + lens_b[0][0, 0]) / 2
    for _ in range(2):
        (flat_a, share_a), (flat_b, share_b) = level(people_a), level(people_b)
        if flat_a is None or flat_b is None:
            return None, "Too few people standing or walking in view."
        people_a, people_b = lean(people_a, Camera(*flat_a), lens_a), lean(people_b, Camera(*flat_b), lens_b)
    camera_a, camera_b = Camera(*flat_a), Camera(*flat_b)
    maps_a, maps_b = on_floor(people_a, camera_a), on_floor(people_b, camera_b)
    a, b = packed(maps_a, times), packed(maps_b, times)
    moves, score = lay_over(a, b, seed=seed)
    if not len(moves):
        return None, "There are never two people in both views at the same time."
    best = moves[0]
    other = apart(moves, best, b)
    second = float(score[other].max()) if other.any() else 0.0
    numbers = np.r_[flat_a, flat_b, best, REACH]
    for near in (1.5, 1.0, 0.8):
        rows = pairs(maps_a, maps_b, *cameras(numbers), times, near)
        if len(rows) < 25:
            return None, "Too few moments where both cameras clearly see the same person."
        if len(rows) > most:
            rows = rows[np.random.default_rng(seed).choice(len(rows), most, False)]
        numbers = adjust(rows, numbers, focal)
        camera_a, camera_b = cameras(numbers)
        people_a, people_b = lean(people_a, camera_a, lens_a), lean(people_b, camera_b, lens_b)
        maps_a, maps_b = on_floor(people_a, camera_a), on_floor(people_b, camera_b)
    rows = pairs(maps_a, maps_b, camera_a, camera_b, times, 1.0)
    return {"numbers": numbers, "pairs": rows, "score": float(score[0]), "second": second, "level": (share_a, share_b)}, ""


def difference(one, two):
    """How far apart two answers put camera B, in metres and degrees."""
    (a1, b1), (a2, b2) = cameras(one), cameras(two)
    r1, r2 = b1.R @ a1.R.T, b2.R @ a2.R.T
    p1, p2 = a1.R @ (b1.centre - a1.centre), a2.R @ (b2.centre - a2.centre)
    return float(np.linalg.norm(p1 - p2)), float(np.degrees(np.arccos(np.clip((np.trace(r1 @ r2.T) - 1) / 2, -1, 1))))


# When to say "I can't tell"
MOMENTS, CLEARLY_BETTER, METRES, DEGREES, SPREAD = 60, 1.5, 0.75, 1.5, 1.5


def answer(people_a, people_b, lens_a, lens_b, times=None):
    """The answer, or why there is none. Solves again on two separate halves of the video: they must agree."""
    everything = sorted(set(people_a) & set(people_b)) if times is None else sorted(times)
    pick = lambda chosen: ({t: people_a[t] for t in chosen}, {t: people_b[t] for t in chosen})
    result, why = solve(*pick(everything), lens_a, lens_b)
    if result is None:
        return {"sure": False, "why": why}
    a = cameras(result["numbers"])[0]
    spots = a.floor(result["pairs"][:, 1:3]) if len(result["pairs"]) else np.zeros((0, 2))
    spread = float(np.sqrt(np.linalg.eigvalsh(np.cov(spots.T))[0])) if len(spots) > 2 else 0.0
    result.update(moments=len(spots), spread=spread, better=result["score"] / max(result["second"], 1e-6))
    if len(spots) < MOMENTS:
        why = f"Both cameras clearly saw the same person only {len(spots)} times. It needs {MOMENTS}."
    elif result["better"] < CLEARLY_BETTER:
        why = "Two different camera positions explain the video almost equally well."
    elif spread < SPREAD:
        why = "People only walked along one line or stayed in one spot."
    else:
        block = max(1.0, (everything[-1] - everything[0]) / 10)
        halves = [solve(*pick([t for t in everything if int((t - everything[0]) / block) % 2 == k]), lens_a, lens_b)[0] for k in (0, 1)]
        if None in halves:
            why = "Half of the video alone gives no answer, so the full answer cannot be checked."
        else:
            result["halves"] = difference(halves[0]["numbers"], halves[1]["numbers"])
            if result["halves"][0] > METRES or result["halves"][1] > DEGREES:
                why = f"Two halves of the video disagree by {result['halves'][0]:.1f} m and {result['halves'][1]:.1f} degrees."
    return {**result, "sure": not why, "why": why}


def video_size(path):
    video = cv2.VideoCapture(str(path))
    return int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for side in "ab":
        parser.add_argument(f"--{side}", type=Path, required=True, help=f"video of camera {side.upper()}")
        parser.add_argument(f"--lens-{side}", type=Path, required=True, help="its lens details (.krtd); any position in the file is not read")
    parser.add_argument("--per-second", type=float, default=1.0, help="pictures looked at per second of video (default 1)")
    parser.add_argument("--output", type=Path, required=True, help="a .json file")
    args = parser.parse_args()
    for path in (args.a, args.b, args.lens_a, args.lens_b):
        if not path.is_file():
            parser.error(f"cannot find {path}")
    lens_a, lens_b = lens(args.lens_a), lens(args.lens_b)
    people = [standing(find(path, args.per_second), l, video_size(path)) for path, l in ((args.a, lens_a), (args.b, lens_b))]
    result = answer(*people, lens_a, lens_b)
    if result["sure"]:
        a, b = cameras(result["numbers"])
        place, turn = a.R @ (b.centre - a.centre), b.R @ a.R.T
        ahead = b.R[2, :2]  # where camera B looks, on the floor map
        away = np.degrees(np.arctan2(*(a.R[2, :2] @ np.array([[0, 1], [-1, 0]]) @ ahead, a.R[2, :2] @ ahead)))
        report = {"sure": True, "camera_b_seen_from_camera_a_m": dict(zip(("right", "down", "ahead"), place.round(3).tolist())),
                  "rotation_a_to_b": turn.round(5).tolist(), "height_a_m": round(float(a.centre[2]), 2), "height_b_m": round(float(b.centre[2]), 2),
                  "floor_map_numbers": np.asarray(result["numbers"]).tolist(), "times_both_saw_one_person": result["moments"],
                  "halves_of_video_disagree_by": {"metres": round(result["halves"][0], 2), "degrees": round(result["halves"][1], 2)}}
        print(f"Camera B is {np.linalg.norm(place):.1f} m from camera A, and points {abs(away):.0f} degrees to the {'left' if away > 0 else 'right'} of it.")
    else:
        report = {"sure": False, "why": result["why"]}
        print(f"I can't tell. {result['why']}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
