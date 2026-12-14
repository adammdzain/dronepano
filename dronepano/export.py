"""Exports: 16-bit TIFF (sRGB ICC), JPEG and Linear DNG, all with GPano (360°) XMP metadata."""
from __future__ import annotations

import numpy as np
import tifffile
from PIL import ImageCms


def highlight_rolloff(lin: np.ndarray, knee: float = 0.7) -> np.ndarray:
    """Soft shoulder: values above `knee` (by max channel) approach 1.0 smoothly, keeping hue;
    values far beyond white (>1, e.g. the sun or clipped, WB-tinted data) fade to neutral white."""
    m = lin.max(axis=2, keepdims=True)
    k1 = 1.0 - knee
    mm = np.where(m > knee, knee + k1 * np.tanh((m - knee) / k1), m)
    out = lin * (mm / np.maximum(m, 1e-9))
    d = np.clip((m - 1.0) / 1.5, 0.0, 1.0)  # 0 at white, 1 at 2.5x white
    d = d * d * (3 - 2 * d)
    return out * (1 - d) + mm * d


def srgb_encode_u16(lin: np.ndarray, ev: float = 0.0, out: np.ndarray | None = None,
                    rolloff: bool = False) -> np.ndarray:
    x = np.maximum(lin * (2.0 ** ev), 0)
    if rolloff:
        x = highlight_rolloff(x)
    x = np.clip(x, 0, 1)
    x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    x = x * 65535 + 0.5
    if out is None:
        return x.astype(np.uint16)
    out[...] = x
    return out


def srgb_icc() -> bytes:
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def gpano_xmp(W: int, H: int, heading: float = 0.0) -> bytes:
    return f"""<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about="" xmlns:GPano="http://ns.google.com/photos/1.0/panorama/"
   GPano:ProjectionType="equirectangular"
   GPano:UsePanoramaViewer="True"
   GPano:FullPanoWidthPixels="{W}"
   GPano:FullPanoHeightPixels="{H}"
   GPano:CroppedAreaImageWidthPixels="{W}"
   GPano:CroppedAreaImageHeightPixels="{H}"
   GPano:CroppedAreaLeftPixels="0"
   GPano:CroppedAreaTopPixels="0"
   GPano:PoseHeadingDegrees="{heading:.1f}"/>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>""".encode("utf-8")


def u16_to_u8(img_u16: np.ndarray) -> np.ndarray:
    return ((img_u16.astype(np.uint32) + 128) // 257).astype(np.uint8)


def write_tiff(path: str, img: np.ndarray, heading: float = 0.0, software: str = "DronePano"):
    """RGB TIFF (uint8 or uint16), LZW + horizontal predictor, sRGB ICC, GPano XMP."""
    H, W = img.shape[:2]
    tifffile.imwrite(
        path,
        img,
        photometric="rgb",
        compression="lzw",
        predictor=True,
        rowsperstrip=64,
        iccprofile=srgb_icc(),
        software=software,
        extratags=[(700, 1, None, gpano_xmp(W, H, heading), True)],
        bigtiff=img.nbytes > 3_900_000_000,
        maxworkers=4,
    )


# backwards-compatible name
def write_tiff16(path: str, img_u16: np.ndarray, software: str = "DronePano"):
    write_tiff(path, img_u16, software=software)


_SRGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                         [0.2126729, 0.7151522, 0.0721750],
                         [0.0193339, 0.1191920, 0.9503041]])


def _srational(vals, den=10000):
    return [v for x in vals for v in (int(round(x * den)), den)]


def linear_encode_u16(lin: np.ndarray, ev: float, headroom_stops: int, out: np.ndarray) -> np.ndarray:
    """Linear (no curve) uint16 for DNG: 65535 = 2**headroom_stops x white, so highlights above white survive."""
    x = lin * (2.0 ** (ev - headroom_stops) * 65535) + 0.5
    np.clip(x, 0, 65535, out=x)
    out[...] = x
    return out


def dng_headroom_stops(lin: np.ndarray, max_stops: int = 4) -> int:
    """Whole stops above white needed to keep the brightest real highlights (99.99th pct of the max channel)."""
    p = float(np.percentile(lin.max(axis=-1), 99.99)) if lin.size else 1.0
    return int(min(max_stops, max(0, np.ceil(np.log2(max(p, 1e-6))))))


def write_dng(path: str, img_u16: np.ndarray, headroom_stops: int, heading: float = 0.0,
              software: str = "DronePano"):
    """Linear DNG (LinearRaw, 3 x uint16) for Camera Raw / Lightroom.
    `img_u16`: linear sRGB (D65), white-balanced, from linear_encode_u16. White sits at 65535 / 2**headroom_stops
    and BaselineExposure lifts it back, so the file opens at the TIFF's brightness with highlights recoverable.
    shortcut: integer, not float -- macOS ImageIO (Preview, 360 Viewer) decodes float DNGs as black."""
    H, W = img_u16.shape[:2]
    cm = np.linalg.inv(_SRGB_TO_XYZ).ravel()  # ColorMatrix1: XYZ -> camera (= linear sRGB)
    tags = [
        (50706, 1, 4, (1, 4, 0, 0), True),                 # DNGVersion
        (50707, 1, 4, (1, 1, 0, 0), True),                 # DNGBackwardVersion
        (50708, 2, None, "DronePano Linear", True),        # UniqueCameraModel
        (50717, 4, 1, 65535, True),                        # WhiteLevel (the sensor-white point is lower, see above)
        (50721, 10, 9, _srational(cm), True),              # ColorMatrix1
        (50778, 3, 1, 21, True),                           # CalibrationIlluminant1 = D65
        (50728, 5, 3, (1, 1, 1, 1, 1, 1), True),           # AsShotNeutral: already white-balanced
        (50730, 10, 1, (int(headroom_stops) * 100, 100), True),  # BaselineExposure
        (700, 1, None, gpano_xmp(W, H, heading), True),
    ]
    tifffile.imwrite(
        path,
        img_u16,
        photometric=34892,  # LinearRaw
        planarconfig="contig",
        subfiletype=0,
        rowsperstrip=64,
        software=software,
        metadata=None,  # no tifffile JSON description
        extratags=tags,
        bigtiff=False,  # DNG readers reject BigTIFF; full-res 16-bit RGB is ~0.95 GB
    )


def write_jpeg(path: str, img_u8: np.ndarray, heading: float = 0.0, quality: int = 95):
    """8-bit JPEG with GPano XMP (APP1) so Facebook/Google/Kuula etc. recognise it as 360°."""
    import cv2

    ok, buf = cv2.imencode(".jpg", img_u8[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    data = buf.tobytes()
    H, W = img_u8.shape[:2]
    xmp = b"http://ns.adobe.com/xap/1.0/\x00" + gpano_xmp(W, H, heading)
    app1 = b"\xff\xe1" + (len(xmp) + 2).to_bytes(2, "big") + xmp
    with open(path, "wb") as fh:
        fh.write(data[:2] + app1 + data[2:])  # right after SOI