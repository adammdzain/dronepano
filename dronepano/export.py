"""16-bit TIFF export with sRGB ICC profile and GPano (360°) XMP metadata."""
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
