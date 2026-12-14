"""Camera model shared by alignment and rendering.

Conventions
-----------
Camera frame: x right, y down, z forward (image pixel axes).
World frame : x = right of north (east), y = down, z = north (forward at yaw 0).
R (camera->world) = Ry(yaw) @ Rx(pitch) @ Rz(roll); yaw positive = clockwise from above,
pitch positive = camera tilted up.

Lens: radial polynomial mapping *distorted* normalized radius r_d to undistorted:
    r_u = r_d * (1 + k1 r_d^2 + k2 r_d^4)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def gimbal_rotation(yaw_deg, pitch_deg, roll_deg=0.0):
    y, p, r = np.radians([yaw_deg, pitch_deg, roll_deg])
    return rot_y(y) @ rot_x(p) @ rot_z(r)


def rotation_to_ypr(R):
    """Inverse of gimbal_rotation (degrees)."""
    fwd = R[:, 2]
    pitch = np.degrees(np.arcsin(np.clip(-fwd[1], -1, 1)))
    yaw = np.degrees(np.arctan2(fwd[0], fwd[2]))
    R0 = rot_x(np.radians(pitch)).T @ rot_y(np.radians(yaw)).T @ R
    roll = np.degrees(np.arctan2(R0[1, 0], R0[0, 0]))
    return yaw, pitch, roll


@dataclass
class Lens:
    f: float          # focal length in pixels (full-res)
    k1: float = 0.0
    k2: float = 0.0
    cx: float = 2016.0
    cy: float = 1512.0
    width: int = 4032
    height: int = 3024

    def to_dict(self):
        return dict(f=self.f, k1=self.k1, k2=self.k2, cx=self.cx, cy=self.cy, width=self.width, height=self.height)

    # pixel -> unit ray (camera frame)
    def pixel_to_ray(self, x, y):
        xn = (np.asarray(x, np.float64) - self.cx) / self.f
        yn = (np.asarray(y, np.float64) - self.cy) / self.f
        r2 = xn * xn + yn * yn
        fac = 1 + self.k1 * r2 + self.k2 * r2 * r2
        v = np.stack([xn * fac, yn * fac, np.ones_like(xn)], -1)
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    def _rd_lut(self):
        rmax = 1.6 * np.hypot(self.width, self.height) / 2 / self.f
        rd = np.linspace(0, rmax, 4096)
        ru = rd * (1 + self.k1 * rd ** 2 + self.k2 * rd ** 4)
        # keep the monotonic part only
        ok = np.concatenate([[True], np.diff(ru) > 0])
        stop = np.argmin(ok) if not ok.all() else len(ok)
        return ru[:stop], rd[:stop]

    def undistorted_to_pixel_factor(self, ru):
        """For undistorted normalized radius ru, return rd/ru (scale to apply to xu,yu)."""
        lut_ru, lut_rd = self._rd_lut()
        rd = np.interp(ru, lut_ru, lut_rd, right=np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            fac = np.where(ru > 1e-9, rd / ru, 1.0)
        return fac.astype(np.float32)
