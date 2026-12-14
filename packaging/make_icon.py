"""Draws the DronePano app icon (globe in the UI's accent blue) and writes packaging/DronePano.icns."""
import os
import shutil
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
S = 1024
SS = 4  # supersampling


def draw(size=S):
    n = size * SS
    img = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    # macOS icon grid: 824px rounded square centred in 1024, radius ~185
    m, r = int(100 / 1024 * n), int(185 / 1024 * n)
    bg = Image.new("RGBA", (n, n))
    g = ImageDraw.Draw(bg)
    for y in range(n):  # vertical gradient
        t = y / n
        g.line([(0, y), (n, y)], fill=(int(28 - 12 * t), int(34 - 14 * t), int(44 - 18 * t), 255))
    mask = Image.new("L", (n, n), 0)
    ImageDraw.Draw(mask).rounded_rectangle([m, m, n - m, n - m], r, fill=255)
    shadow = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle([m, m + n // 90, n - m, n - m + n // 90], r, fill=(0, 0, 0, 110))
    img.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(n / 80)))
    img.paste(bg, (0, 0), mask)

    d = ImageDraw.Draw(img)
    blue, blue2 = (79, 163, 255, 255), (79, 163, 255, 150)
    c, R = n / 2, 0.29 * n
    w1, w2 = int(0.034 * n), int(0.022 * n)
    d.ellipse([c - R, c - R, c + R, c + R], outline=blue, width=w1)            # globe
    d.ellipse([c - R, c - R * 0.38, c + R, c + R * 0.38], outline=blue, width=w2)  # equator / horizon
    d.ellipse([c - R * 0.42, c - R, c + R * 0.42, c + R], outline=blue2, width=w2)  # meridian
    # the drone at the centre of its sphere
    dr = 0.03 * n
    d.ellipse([c - dr, c - dr, c + dr, c + dr], fill=(255, 255, 255, 240))
    return img.resize((size, size), Image.LANCZOS)


def main():
    base = draw()
    iconset = os.path.join(HERE, "DronePano.iconset")
    shutil.rmtree(iconset, ignore_errors=True)
    os.makedirs(iconset)
    for px in (16, 32, 128, 256, 512):
        base.resize((px, px), Image.LANCZOS).save(os.path.join(iconset, f"icon_{px}x{px}.png"))
        base.resize((px * 2, px * 2), Image.LANCZOS).save(os.path.join(iconset, f"icon_{px}x{px}@2x.png"))
    base.save(os.path.join(HERE, "icon_1024.png"))
    subprocess.run(["iconutil", "-c", "icns", iconset, "-o", os.path.join(HERE, "DronePano.icns")], check=True)
    shutil.rmtree(iconset)
    print("wrote", os.path.join(HERE, "DronePano.icns"))


if __name__ == "__main__":
    sys.exit(main())
