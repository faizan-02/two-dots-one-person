"""One number per person in both cameras, by following them on the shared floor map."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import two_dots
from geometry import straighten

HERE = Path(__file__).resolve().parent
# The playing floor in each picture, drawn once by hand, to leave out the people in the stands
FLOOR = {"a": [(392, 445), (700, 392), (1050, 345), (1420, 303), (1600, 306), (1919, 345), (1919, 660), (1850, 905), (1620, 1010), (1390, 1079), (965, 1079),
               (880, 1050), (560, 820), (440, 730), (392, 590)],
         "b": [(352, 500), (560, 445), (900, 392), (1040, 392), (1400, 432), (1919, 512), (1919, 960), (1740, 1079), (950, 1079), (650, 897), (352, 605)]}
SHORTEST = 1.3  # metres; anyone at the edge of the floor who is shorter than this is sitting in the front row
SEEN_AGAIN, KEEP = 13.0, 1.6  # how far off (in standard errors, squared) still counts as the same person; seconds to wait for them


def inside(boxes, side):
    line = np.array(FLOOR[side], np.float32)
    return np.array([cv2.pointPolygonTest(line, (float((b[0] + b[2]) / 2), float(min(b[3], 1078))), True) for b in boxes])


def on_court(boxes, side, camera, lens_):
    if not len(boxes):
        return np.zeros(0, bool)
    deep, middle = inside(boxes, side), (boxes[:, 0] + boxes[:, 2]) / 2
    tall = two_dots.heights(camera, straighten(np.c_[middle, boxes[:, 3]], lens_), straighten(np.c_[middle, boxes[:, 1]], lens_))
    return (deep > 25) | ((deep > -6) & (np.nan_to_num(tall) > SHORTEST))


def spots(found, side, camera, lens_, prints, surest=0.35):
    """[(seconds, boxes, floor points, how unsure each point is, colours, confidence)] for people on the floor."""
    result = []
    focal = lens_[0][0, 0]
    for (time, boxes, confidence, colours), looks in zip(found, prints):
        keep = (confidence >= surest) & on_court(boxes, side, camera, lens_)
        colours = np.c_[colours, looks]  # 3 numbers for the colour of the clothes, then the fingerprint
        b, c = boxes[keep], confidence[keep]
        raw = np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 1], b[:, 3]]
        people = {0: (straighten(np.c_[raw[:, 0], raw[:, 2]], lens_), None, colours[keep], raw)}
        feet = two_dots.lean(people, camera, lens_)[0][0] if len(b) else np.zeros((0, 2))
        floor = camera.floor(feet)
        away = floor - camera.centre[:2]
        far = np.linalg.norm(away, axis=1)
        unsure = np.zeros((len(b), 2, 2))
        for i in range(len(b)):
            u = away[i] / far[i]
            hidden = 1.0  # feet covered by someone nearer make the distance unsure
            for j in range(len(b)):
                if j != i and b[j, 3] > b[i, 3] and min(b[i, 2], b[j, 2]) - max(b[i, 0], b[j, 0]) > 0.25 * (b[i, 2] - b[i, 0]) and b[j, 1] < b[i, 3]:
                    hidden = 3.0
            along, across = hidden * (0.12 + far[i] ** 2 * 4 / (focal * camera.centre[2])), 0.12 + far[i] * 5 / focal
            side_way = np.array([-u[1], u[0]])
            unsure[i] = along ** 2 * np.outer(u, u) + across ** 2 * np.outer(side_way, side_way)
        good = np.isfinite(floor).all(1) & (far < 40)
        result.append((time, b[good], floor[good], unsure[good], colours[keep][good], c[good]))
    return result


class Person:
    def __init__(self, spot, unsure, colour):
        self.state = np.r_[spot, 0, 0]
        self.P = np.diag([0, 0, 2.0, 2.0])
        self.P[:2, :2] = unsure
        self.colour, self.last, self.first = colour, None, None
        self.path, self.boxes, self.colours = [], {"a": [], "b": []}, {"a": None, "b": None}

    def move(self, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = 3.0  # people start, stop and turn quickly
        Q = q * np.array([[dt ** 3 / 3, 0, dt ** 2 / 2, 0], [0, dt ** 3 / 3, 0, dt ** 2 / 2], [dt ** 2 / 2, 0, dt, 0], [0, dt ** 2 / 2, 0, dt]])
        self.state, self.P = F @ self.state, F @ self.P @ F.T + Q

    def off(self, spot, unsure):
        d = spot - self.state[:2]
        return float(d @ np.linalg.solve(self.P[:2, :2] + unsure, d))

    def see(self, time, side, box, spot, unsure, colour):
        K = self.P[:, :2] @ np.linalg.inv(self.P[:2, :2] + unsure)
        self.state = self.state + K @ (spot - self.state[:2])
        self.P = self.P - K @ self.P[:2]
        old = self.colours[side]
        self.colours[side] = colour if old is None else 0.93 * old + 0.07 * colour
        self.boxes[side].append((time, box, spot, colour, unsure))
        self.first, self.last = time if self.first is None else self.first, time


def unlike(one, two):
    """0 for the same look, 1 for nothing in common."""
    one, two = one[3:], two[3:]
    long = np.linalg.norm(one) * np.linalg.norm(two)
    return 1 - float(one @ two) / long if long > 0 else 0.5


def colour_cost(person, side, colour):
    mine = person.colours[side]
    if mine is not None:
        return min(9.0, (np.linalg.norm((mine - colour)[:3] * [0.4, 1, 1]) / 14) ** 2) + 14 * unlike(mine, colour)
    other = person.colours["b" if side == "a" else "a"]
    return min(9.0, (np.linalg.norm((other - colour)[1:3]) / 22) ** 2) if other is not None else 0.0


def same_place(box, person, side, time):
    seen = person.boxes[side]
    if not seen or time - seen[-1][0] > 0.45:
        return 0.0
    return float(two_dots.overlap([box], [seen[-1][1]])[0, 0])


def follow(seen_a, seen_b):
    people, before = [], None
    for (time, *a), (_, *b) in zip(seen_a, seen_b):
        alive = [p for p in people if time - p.last <= KEEP]
        for p in alive:
            p.move(time - before)
        free = {}
        for side, (boxes, floor, unsure, colours, _) in (("a", a), ("b", b)):
            cost = np.full((len(boxes), len(alive)), 1e3)
            for i in range(len(boxes)):
                for j, p in enumerate(alive):
                    off = p.off(floor[i], unsure[i])
                    stay = same_place(boxes[i], p, side, time)
                    if off < SEEN_AGAIN or (stay > 0.5 and off < 3 * SEEN_AGAIN):
                        cost[i, j] = off + colour_cost(p, side, colours[i]) - 8 * stay
            left = set(range(len(boxes)))
            found = []
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < SEEN_AGAIN + 4:
                    found.append((i, j))
                    left.discard(i)
            free[side] = (left, found)
        for side, (boxes, floor, unsure, colours, _) in (("a", a), ("b", b)):
            for i, j in free[side][1]:
                alive[j].see(time, side, boxes[i], floor[i], unsure[i], colours[i])
        # someone new: seen by both cameras at one spot, or by one of them
        la, lb = sorted(free["a"][0]), sorted(free["b"][0])
        cost = np.full((len(la), len(lb)), 1e3)
        for x, i in enumerate(la):
            for y, j in enumerate(lb):
                d = a[1][i] - b[1][j]
                off = float(d @ np.linalg.solve(a[2][i] + b[2][j], d))
                differ = (np.linalg.norm((a[3][i] - b[3][j])[1:3]) / 22) ** 2
                if off < SEEN_AGAIN and differ < 6:
                    cost[x, y] = off + differ + 6 * unlike(a[3][i], b[3][j])
        taken_b = set()
        for x, y in zip(*linear_sum_assignment(cost)):
            if cost[x, y] < 1e3:
                i, j = la[x], lb[y]
                p = Person(a[1][i], a[2][i], a[3][i])
                p.see(time, "a", a[0][i], a[1][i], a[2][i], a[3][i])
                p.see(time, "b", b[0][j], b[1][j], b[2][j], b[3][j])
                people.append(p)
                taken_b.add(j)
                la[x] = None
        for side, (boxes, floor, unsure, colours, confidence), left in (("a", a, [i for i in la if i is not None]), ("b", b, [j for j in lb if j not in taken_b])):
            for i in left:
                if confidence[i] > 0.5:
                    p = Person(floor[i], unsure[i], colours[i])
                    p.see(time, side, boxes[i], floor[i], unsure[i], colours[i])
                    people.append(p)
        for p in people:
            if p.last == time or time - p.last <= KEEP:
                p.path.append((time, *p.state[:2], p.last == time))
        people = join(people, time)
        before = time
    return people


def times_of(p, side):
    return {s[0] for s in p.boxes[side]}


def join(people, now, near=0.9):
    """Two numbers at one spot, never both in the same picture: one person whom each camera started separately."""
    current = [p for p in people if p.last is not None and now - p.last < 0.5 and now - p.first > 0.7]
    for x, p in enumerate(current):
        for q in current[x + 1:]:
            if times_of(p, "a") & times_of(q, "a") or times_of(p, "b") & times_of(q, "b"):
                continue
            pp, qq = ({t: np.array(s) for t, *s, _ in r.path[-6:]} for r in (p, q))
            both = [np.linalg.norm(pp[t] - qq[t]) for t in pp if t in qq]
            if len(both) < 4 or np.mean(both) > near:
                continue
            ca, cb = (p.colours["a"], q.colours["b"]) if p.colours["a"] is not None and q.colours["b"] is not None else (q.colours["a"], p.colours["b"])
            if ca is None or cb is None or np.linalg.norm((ca - cb)[1:3]) > 40:
                continue
            first, second = (p, q) if p.first <= q.first else (q, p)
            for side in "ab":
                first.boxes[side] = sorted(first.boxes[side] + second.boxes[side], key=lambda s: s[0])
                first.colours[side] = first.colours[side] if first.colours[side] is not None else second.colours[side]
            first.last = max(first.last, second.last)
            return join([r for r in people if r is not second], now, near)
    return people


def link(people, longest=4.0):
    """Someone lost and found again shortly after, about where they could have walked to, in the same clothes."""
    people = sorted((p for p in people if p.last - p.first >= 0.8), key=lambda p: p.first)
    while True:
        best = None
        for p in people:
            for q in people:
                gap = q.first - p.last
                if p is q or not 0 < gap <= longest:
                    continue
                far = np.linalg.norm(np.array(q.path[0][1:3]) - np.array([s for s in p.path if s[0] <= p.last + 1e-6][-1][1:3]))
                likes = [np.linalg.norm((p.colours[s] - q.colours[s])[:3] * [0.4, 1, 1]) + 40 * max(0, unlike(p.colours[s], q.colours[s]) - 0.15) for s in "ab" if p.colours[s] is not None and q.colours[s] is not None]
                if far > 1.0 + 1.5 * gap or not likes or min(likes) > 16:
                    continue
                cost = far / (1 + gap) + min(likes) / 16
                if best is None or cost < best[0]:
                    best = (cost, p, q)
        if best is None:
            return people
        _, p, q = best
        p.path = [s for s in p.path if s[0] <= p.last + 1e-6] + q.path
        for side in "ab":
            p.boxes[side] += q.boxes[side]
            p.colours[side] = q.colours[side] if q.colours[side] is not None else p.colours[side]
        p.last = q.last
        people = [r for r in people if r is not q]


class Piece:
    """An unbroken run of boxes of one person in one camera."""

    def __init__(self, side, rows):
        self.side, self.rows = side, rows
        self.times = np.array([r[0] for r in rows])
        self.spots = np.array([r[2] for r in rows])
        self.look = np.mean([r[3] for r in rows], 0)
        self.n = len(rows)


def cut(side, rows, longest=1.0, window=10, change=0.22):
    """Cut where someone is lost, and where the look changes for good (the number jumped to somebody else)."""
    runs, run = [], [rows[0]]
    for before, row in zip(rows, rows[1:]):
        if row[0] - before[0] > longest or np.linalg.norm(row[2] - before[2]) > 1.5 + 5 * (row[0] - before[0]):
            runs.append(run)
            run = []
        run.append(row)
    runs.append(run)
    for run in runs:
        while True:
            jumps = [unlike(np.mean([r[3] for r in run[max(0, i - window):i]], 0), np.mean([r[3] for r in run[i:i + window]], 0))
                     for i in range(6, len(run) - 5)]
            if not jumps or max(jumps) < change:
                break
            i = 6 + int(np.argmax(jumps))
            yield Piece(side, run[:i])
            run = run[i:]
        yield Piece(side, run)


class Group:
    """Pieces that are one person."""

    def __init__(self, pieces):
        self.pieces = pieces
        self.rows = {s: {} for s in "ab"}
        for p in sorted(pieces, key=lambda p: p.n):  # where two boxes claim one moment, keep that of the longer piece
            self.rows[p.side].update({round(r[0], 2): r for r in p.rows})
        self.where = {}
        for side in "ab":
            for t, r in self.rows[side].items():
                self.where.setdefault(t, []).append(r[2])
        self.times = np.array(sorted(self.where))
        self.spots = np.array([np.mean(self.where[t], 0) for t in self.times])


def between(one, two, same_side=0.17, other_side=0.21):
    """How unlikely it is that two groups are one person, by look and by place. None if they cannot be."""
    for s in "ab":
        if len(one.rows[s].keys() & two.rows[s].keys()) > max(2, 0.05 * min(len(one.rows[s]), len(two.rows[s]))):
            return None  # both in one picture
    support, shared = 0.0, []
    for s, other in ("ab", "ba"):
        shared += [np.linalg.norm(one.rows[s][t][2] - two.rows[other][t][2]) for t in one.rows[s].keys() & two.rows[other].keys()]
    if len(shared) >= 3:
        far = np.median(shared)
        if far > 1.2:
            return None
        support = 0.7 * min(1, len(shared) / 15) * (1 - far / 1.2)
    else:
        # step from one to the other in time: could they have walked it?
        times = np.r_[one.times, two.times]
        order = np.argsort(times, kind="stable")
        who, spots, times = (order >= len(one.times)), np.r_[one.spots, two.spots][order], times[order]
        for k in np.flatnonzero(who[1:] != who[:-1]):
            gap, far = times[k + 1] - times[k], np.linalg.norm(spots[k + 1] - spots[k])
            if far > 1.8 + 3.5 * gap:
                return None
            if gap < 2 and far < 1.5:
                support = max(support, 0.4 * (1 - gap / 2))
    looks, weights = [], []
    for p in one.pieces:
        for q in two.pieces:
            looks.append(unlike(p.look, q.look) / (same_side if p.side == q.side else other_side))
            weights.append(min(p.n, 40) * min(q.n, 40) * (1 if p.side == q.side else 0.6))
    return float(np.average(looks, weights=weights)) - support


def whole_minute(people, tall_enough, limit=1.0):
    """Look at the whole recording: undo numbers that jumped to someone else, and join up people who were lost."""
    groups = [[piece] for p in people for side in "ab" if p.boxes[side] for piece in cut(side, sorted(p.boxes[side], key=lambda r: r[0])) if piece.n >= 3]
    groups = [Group(g) for g in groups]
    costs = {(i, j): c for i in range(len(groups)) for j in range(i + 1, len(groups)) if (c := between(groups[i], groups[j])) is not None}
    alive = dict(enumerate(groups))
    while costs:
        (i, j), best = min(costs.items(), key=lambda item: item[1])
        if best > limit:
            break
        alive[i] = Group(alive[i].pieces + alive.pop(j).pieces)
        costs = {k: c for k, c in costs.items() if j not in k and i not in k}
        for k in alive:
            if k != i and (c := between(alive[i], alive[k])) is not None:
                costs[min(i, k), max(i, k)] = c
    result = []
    for group in alive.values():
        pieces, rows = group.pieces, {s: [group.rows[s][t] for t in sorted(group.rows[s])] for s in "ab"}
        spots = np.concatenate([p.spots for p in pieces])
        still = np.percentile(np.linalg.norm(spots - np.median(spots, 0), axis=1), 90) < 1.0
        if len(rows["a"]) + len(rows["b"]) < 8 or still and not tall_enough(rows):
            continue  # a glimpse, or someone sitting at the edge
        person = Person(spots[0], np.eye(2), None)
        person.boxes = rows
        person.first, person.last = min(p.times[0] for p in pieces), max(p.times[-1] for p in pieces)
        person.path = fused(rows)
        result.append(person)
    return result


def fused(rows):
    """One place per moment from both cameras. The distance from a camera is the unsure part, so weigh each by it."""
    by_time = {}
    for side in "ab":
        for time, _, spot, _, unsure in rows[side]:
            by_time.setdefault(round(time, 3), []).append((spot, np.linalg.inv(unsure)))
    path = []
    for time in sorted(by_time):
        weight = sum(w for _, w in by_time[time])
        path.append((time, *np.linalg.solve(weight, sum(w @ s for s, w in by_time[time])), True))
    return path
