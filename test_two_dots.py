"""python -m pytest -q"""
import numpy as np

import two_dots
from geometry import Camera, bend, straighten

LENS = np.array([[1450.0, 0, 960], [0, 1450, 540], [0, 0, 1]]), np.array([-0.37, 0.16, 0, 0])
A, B = Camera(0.28, 0.01, 4.0), Camera(0.22, -0.05, 4.1, 1.45, 23.0, 6.0)


def walkers(people=8, seconds=60, seed=0, noise=2.5):
    """Made-up people walking about, seen by two cameras whose places we know."""
    random = np.random.default_rng(seed)
    middle, tall = np.array([9.0, 12.0]), random.normal(1.72, 0.07, people)
    spot, speed = middle + random.uniform(-6, 6, (people, 2)), random.normal(0, 1, (people, 2))
    colour = random.uniform(60, 200, (people, 3))
    seen = ({}, {})
    for t in range(seconds):
        speed = 0.8 * speed + random.normal(0, 0.6, (people, 2)) - 0.05 * (spot - middle)
        spot = spot + speed
        for camera, result in zip((A, B), seen):
            keep = random.random(people) > 0.2
            feet, head = camera.see(np.c_[spot, np.zeros(people)]), camera.see(np.c_[spot, tall])
            low, high = (bend(p[keep], LENS) + random.normal(0, noise, (keep.sum(), 2)) for p in (feet, head))
            centre = (low[:, 0] + high[:, 0]) / 2  # an upright box, as the detector gives
            result[float(t)] = (straighten(np.c_[centre, low[:, 1]], LENS), straighten(np.c_[centre, high[:, 1]], LENS),
                                colour[keep], np.c_[centre, high[:, 1], low[:, 1]])
    return seen


def test_a_floor_point_seen_by_the_camera_comes_back():
    points = np.array([[5.0, 9.0], [8.0, 14.0]])
    assert np.allclose(B.floor(B.see(np.c_[points, [0, 0]])), points)


def test_finds_the_second_camera():
    answer, why = two_dots.solve(*walkers(), LENS, LENS)
    assert answer, why
    metres, degrees = two_dots.difference(answer["numbers"], np.r_[A.numbers[:3], B.numbers])
    assert metres < 1.0 and degrees < 1.5


def test_nobody_there():
    empty = {float(t): (np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 3)), np.zeros((0, 3))) for t in range(30)}
    answer, why = two_dots.solve(empty, empty, LENS, LENS)
    assert answer is None and why
    assert not two_dots.answer(empty, empty, LENS, LENS)["sure"]


def test_other_people_in_the_second_video():
    """Camera B filmed at another time: there is no right answer, so it must not give one."""
    assert not two_dots.answer(walkers(seed=1)[0], walkers(seed=2)[1], LENS, LENS)["sure"]
