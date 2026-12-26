"""Cameras above a flat floor. Metres; the floor is z = 0 and z points up."""
import cv2
import numpy as np


def lens(path):
    """Only the lens part of a .krtd file: the 3x3 matrix and the distortion. Position and angle are not returned."""
    values = [float(v) for v in open(path).read().split()]
    return np.array(values[:9]).reshape(3, 3), np.array((values[21:] + [0, 0, 0, 0])[:4])


def straighten(points, lens_):
    """Pixels to straight-line directions (x, y, 1) in front of the camera."""
    points = np.asarray(points, float).reshape(-1, 1, 2)
    if not len(points):
        return np.zeros((0, 2))
    return cv2.undistortPoints(points, *lens_).reshape(-1, 2)


def bend(straight, lens_):
    """The opposite of straighten: directions to pixels."""
    return cv2.projectPoints(np.c_[straight, np.ones(len(straight))], np.zeros(3), np.zeros(3), *lens_)[0].reshape(-1, 2)


def rotation(tilt, roll, turn):
    """From the hall to the camera. tilt: how far it looks down. turn: which way it points on the map."""
    c, s = np.cos(tilt), np.sin(tilt)
    down = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    c, s = np.cos(roll), np.sin(roll)
    lean = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    c, s = np.cos(turn), np.sin(turn)
    around = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    return lean @ down @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]) @ around


class Camera:
    reach = 0.0  # a box ends at the toes nearest the camera; the middle of the person is this much further away

    def __init__(self, tilt, roll, height, turn=0.0, x=0.0, y=0.0, reach=0.0):
        self.reach = reach
        self.R, self.centre = rotation(tilt, roll, turn), np.array([x, y, height], float)
        self.numbers = np.array([tilt, roll, height, turn, x, y], float)

    @classmethod
    def known(cls, R, t):
        camera = cls.__new__(cls)
        camera.R, camera.centre = R, -R.T @ t
        return camera

    def floor(self, straight):
        """Where on the floor each direction lands. Directions above the horizon give nan."""
        rays = np.c_[straight, np.ones(len(straight))] @ self.R
        with np.errstate(all="ignore"):
            far = np.where(rays[:, 2] < -1e-3, -self.centre[2] / rays[:, 2], np.nan)
        away = rays[:, :2] * far[:, None]
        return self.centre[:2] + away * (1 + self.reach / np.linalg.norm(away, axis=1))[:, None]

    def toes(self, spots):
        """The point on the floor where the box of someone standing at each spot ends."""
        towards = self.centre[:2] - spots
        return spots + towards * (self.reach / np.maximum(np.linalg.norm(towards, axis=1), 1e-6))[:, None]

    def see(self, points):
        """Directions in which 3-D points are seen."""
        p = (np.asarray(points) - self.centre) @ self.R.T
        return p[:, :2] / np.maximum(p[:, 2:], 1e-3)
