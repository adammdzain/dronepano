"""Metadata readers for DJI DNG files: gimbal angles (XMP) and DNG opcodes (GainMap)."""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field

import numpy as np

_TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4}


@dataclass
class FrameMeta:
    path: str
    name: str
    yaw: float
    pitch: float
    roll: float
    focal_35mm: float | None = None
    focal_mm: float | None = None
    exposure_time: float | None = None
    iso: float | None = None
    fnumber: float | None = None
    model: str = ""
    capture_time: float | None = None  # seconds (EXIF DateTimeOriginal + SubSecTimeOriginal); only differences matter
    gain_map: dict | None = field(default=None, repr=False)
    vignette_radial: dict | None = field(default=None, repr=False)  # DNG FixVignetteRadial opcode


def _xmp_float(xmp: str, key: str) -> float | None:
    m = re.search(key + r'="([^"]+)"', xmp)
    return float(m.group(1)) if m else None


class _Tiff:
    def __init__(self, data: bytes):
        self.d = data
        self.bo = "<" if data[:2] == b"II" else ">"

    def u16(self, o):
        return struct.unpack(self.bo + "H", self.d[o:o + 2])[0]

    def u32(self, o):
        return struct.unpack(self.bo + "I", self.d[o:o + 4])[0]

    def walk(self):
        """Yield (tag, type, count, value_offset) for IFD0, its chain, SubIFDs and EXIF IFD."""
        seen = set()
        stack = [self.u32(4)]
        while stack:
            off = stack.pop()
            if off == 0 or off in seen or off + 2 > len(self.d):
                continue
            seen.add(off)
            n = self.u16(off)
            for i in range(n):
                e = off + 2 + 12 * i
                tag, typ, cnt = struct.unpack(self.bo + "HHI", self.d[e:e + 8])
                size = _TYPE_SIZE.get(typ, 1) * cnt
                vo = e + 8 if size <= 4 else self.u32(e + 8)
                yield tag, typ, cnt, vo
                if tag in (330, 34665):
                    if cnt == 1:
                        stack.append(self.u32(e + 8))
                    else:
                        stack.extend(struct.unpack(self.bo + "%dI" % cnt, self.d[vo:vo + 4 * cnt]))
            stack.append(self.u32(off + 2 + 12 * n))

    def rational(self, vo, signed=False):
        a, b = struct.unpack(self.bo + ("ii" if signed else "II"), self.d[vo:vo + 8])
        return a / b if b else 0.0


def _parse_opcodes(data: bytes) -> list[dict]:
    """Parse a DNG opcode list (always big-endian)."""
    ops = []
    n = struct.unpack(">I", data[:4])[0]
    p = 4
    for _ in range(n):
        oid, ver, flags, size = struct.unpack(">IIII", data[p:p + 16])
        p += 16
        body = data[p:p + size]
        p += size
        op = {"id": oid, "flags": flags}
        if oid == 9:  # GainMap
            top, left, bottom, right, plane, planes, rp, cp, mpv, mph = struct.unpack(">10I", body[:40])
            sv, sh, ov, oh = struct.unpack(">4d", body[40:72])
            mp = struct.unpack(">I", body[72:76])[0]
            g = np.frombuffer(body[76:76 + 4 * mpv * mph * mp], ">f4").astype(np.float32)
            op.update(top=top, left=left, bottom=bottom, right=right, plane=plane, planes=planes,
                      spacing_v=sv, spacing_h=sh, origin_v=ov, origin_h=oh,
                      gains=g.reshape(mpv, mph, mp))
        elif oid == 3:  # FixVignetteRadial: gain = 1 + k0 r^2 + k1 r^4 + ... + k4 r^10
            v = struct.unpack(">7d", body[:56])
            op.update(k=v[:5], cx=v[5], cy=v[6])
        elif oid == 1:  # WarpRectilinear
            np_ = struct.unpack(">I", body[:4])[0]
            co = struct.unpack(">%dd" % (np_ * 6 + 2), body[4:4 + 8 * (np_ * 6 + 2)])
            op.update(planes=np_, coeffs=co)
        ops.append(op)
    return ops


def _exif_time(dt: str, subsec: str | None) -> float | None:
    """'YYYY:MM:DD HH:MM:SS' (+ optional sub-second digits) -> seconds on an arbitrary fixed epoch."""
    import datetime

    try:
        t = datetime.datetime.strptime(dt.strip()[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    sec = (t - datetime.datetime(2000, 1, 1)).total_seconds()
    if subsec and subsec.strip().isdigit():
        sec += float("0." + subsec.strip())
    return sec


def read_frame_meta(path: str, light: bool = False) -> FrameMeta:
    """Read gimbal angles, exposure and (unless light=True) the DNG GainMap.

    light=True reads only the first 1 MB (fast enough to scan SD cards for the folder browser).
    """
    import os

    with open(path, "rb") as fh:
        data = fh.read(1 << 20) if light else fh.read()
    head = data[:400_000].decode("latin1")
    m = re.search(r"<x:xmpmeta.*?</x:xmpmeta>", head, re.S)
    xmp = m.group(0) if m else ""
    yaw = _xmp_float(xmp, "drone-dji:GimbalYawDegree")
    pitch = _xmp_float(xmp, "drone-dji:GimbalPitchDegree")
    roll = _xmp_float(xmp, "drone-dji:GimbalRollDegree") or 0.0
    if yaw is None or pitch is None:
        raise ValueError(f"{os.path.basename(path)}: no DJI gimbal angles in XMP")

    fm = FrameMeta(path=path, name=os.path.basename(path), yaw=yaw, pitch=pitch, roll=roll)
    mm = re.search(r'drone-dji:DroneModel="([^"]+)"', xmp)
    fm.model = mm.group(1) if mm else ""

    t = _Tiff(data)
    dto = subsec = None
    try:
        for tag, typ, cnt, vo in t.walk():
            if vo + 8 > len(data):
                continue
            if tag == 41989:
                fm.focal_35mm = float(t.u16(vo))
            elif tag == 37386:
                fm.focal_mm = t.rational(vo)
            elif tag == 33434:
                fm.exposure_time = t.rational(vo)
            elif tag == 33437:
                fm.fnumber = t.rational(vo)
            elif tag == 34855:
                fm.iso = float(t.u16(vo))
            elif tag == 51022 and not light:  # OpcodeList3 (applied to demosaiced linear image)
                for op in _parse_opcodes(data[vo:vo + cnt]):
                    if op["id"] == 9:
                        fm.gain_map = op
                    elif op["id"] == 3:
                        fm.vignette_radial = op
            elif tag == 36867 and typ == 2:  # DateTimeOriginal
                dto = data[vo:vo + cnt].split(b"\0")[0].decode("latin1")
            elif tag == 37521 and typ == 2:  # SubSecTimeOriginal
                subsec = data[vo:vo + cnt].split(b"\0")[0].decode("latin1")
            elif tag == 272 and typ == 2 and not fm.model:  # EXIF Model, e.g. "FC3682" (no DroneModel in XMP)
                fm.model = data[vo:vo + cnt].split(b"\0")[0].decode("latin1").strip()
    except (struct.error, IndexError, ValueError):
        if not light:
            raise
    if dto:
        fm.capture_time = _exif_time(dto, subsec)
    return fm
