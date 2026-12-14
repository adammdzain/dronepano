# DronePano

Turns a DJI drone sphere panorama (e.g. the 35 DNG files a Mini 3 Pro saves in
`DCIM/PANORAMA/100_xxxx`) into a single **2:1 equirectangular panorama** — 16-bit TIFF by default, or JPEG, or a linear DNG for Lightroom —
through a web app that runs on your own computer. Works on **macOS** and **Windows**, offline.

---

## Download

**Ready-made Mac app (Apple Silicon: M1 or newer, macOS 13+):**
[**DronePano.zip** from the latest release](https://github.com/adammdzain/dronepano/releases/latest)
— unzip and drag **DronePano.app** into **Applications**. No Python needed, works offline.

The app is free and not signed with a paid Apple developer certificate, so the first time macOS says it
*"cannot be opened"* / *"Apple could not verify…"*. To allow it once:

1. Try to open DronePano, click **Done** / **OK** on the warning.
2. Open **System Settings → Privacy & Security**, scroll down to *"DronePano was blocked…"* and click
   **Open Anyway**, then confirm.

(Or in Terminal: `xattr -dr com.apple.quarantine /Applications/DronePano.app`.)

**Intel Mac or Windows:** use the source code below (`start.command` / `start.bat`).

To view the panoramas as 360° spheres on a Mac, see the companion
[360 Viewer](https://github.com/adammdzain/360-viewer).

---

## Start the app

### macOS (MacBook)

1. Install **Python 3.10 or newer** once, from <https://www.python.org/downloads/macos/>
   (or `brew install python` if you use Homebrew).
2. Copy the whole `DronePano` folder to your Mac (e.g. into your home folder or Documents).
3. Double-click **`start.command`**.
   - If macOS says it *"cannot be opened because it is from an unidentified developer"*:
     right-click `start.command` → **Open** → **Open**. (Only needed the first time.)
   - If double-clicking does nothing, open **Terminal** and run
     `bash ~/path/to/DronePano/start.command` once — after that, double-click works.
4. The first start installs the libraries (~150 MB, a few minutes). Your browser then opens
   **http://127.0.0.1:8765**. Keep the Terminal window open while you use the app; close it to quit.
5. macOS will ask whether *Terminal* may access your **Desktop / Documents / Downloads** folders or
   **removable volumes** (the drone's SD card) the first time you browse there — click **Allow**,
   otherwise those folders appear empty.

### Windows

Install Python 3.10+ from <https://www.python.org/downloads/windows/> (tick *Add python.exe to PATH*),
then double-click **`start.bat`**.

---

## Mac app (DronePano.app — no Python, no browser, works offline)

`build_mac.sh` turns this folder into a standalone **`dist/DronePano.app`** for Apple Silicon Macs
(about 240 MB). It bundles Python and every library, and shows the interface in its own window
instead of a browser tab. Internet is needed only while building.

```
bash build_mac.sh        # needs uv (or Python 3.12); takes ~1 minute after the first download
```

Then drag `dist/DronePano.app` into **Applications**. Closing the window quits the app; if a panorama is
still rendering it asks first. Logs go to `~/Library/Logs/DronePano/DronePano.log`.

The build also runs a self-test of the bundle. You can run it again, or stitch from the command line with
the bundled app:

```
dist/DronePano.app/Contents/MacOS/DronePano --selftest
dist/DronePano.app/Contents/MacOS/DronePano --stitch "/path/to/100_0798" --width 8192 -o out.tif
```

Files: `mac_app.py` (native-window launcher), `packaging/DronePano.spec` (PyInstaller recipe and
macOS permissions text), `packaging/make_icon.py` (app icon). Intel Macs need their own build made on an
Intel Mac. Copied to another Mac, the unsigned app must be opened once with right-click → **Open**
(or *System Settings → Privacy & Security → Open Anyway*).

---

## Using it

1. **Source folder** — browse to the folder holding one panorama's DNG files and click it.
   You'll see the frames laid out by where the drone pointed, the camera model, and whether the
   exposure was locked or varied. Warnings appear if something is off (missing frames, brackets…).
   A folder containing several panorama folders (like `DCIM/PANORAMA`) offers
   **Stitch all N panoramas here**.
2. **Output** — size, format (TIFF / JPEG / DNG), 8 or 16 bit, which compass direction sits in the
   middle of the image, and where to save. The size list shows the memory each size needs and warns
   if your computer is short on RAM. *Advanced* has interpolation, blending, exposure and highlight
   options; the defaults are the recommended neutral settings.
3. **Stitch panorama** — progress, time left and a log appear under **Jobs**. You can queue more
   panoramas while one is rendering, or cancel. When done: a preview, a 360° viewer you can drag
   around, and **Show in Finder / Explorer** for the file.

Output defaults: saved next to the DNGs as `100_xxxx_360_16bit.tif` (full resolution) or
`100_xxxx_360_8192px_16bit.tif` etc. for smaller sizes (`.jpg` / `_16bit.dng` for the other formats), plus
`_preview.jpg` and `_report.json`.

**DNG** is a *Linear DNG* for editing in Lightroom / Camera Raw: the stitched linear data with your EV setting
applied, but no highlight roll-off and no clipping, so exposure, highlight recovery and white balance stay
editable. It is 16-bit and uncompressed (≈ 0.95 GB at full size). Highlights above white are kept by storing white
up to 4 stops below the top of the range (chosen per panorama) and setting the DNG's *BaselineExposure* to match, so it
opens at the TIFF's brightness — with Lightroom's default look, which is a bit punchier than the TIFF. The app
ignores its own `_360…_16bit.dng` files when it lists a folder's drone frames. (A floating-point DNG would be
the textbook choice, but macOS — Preview, 360 Viewer — shows those as black.)
The area above the highest frames that the drone never photographs is filled with black; the image is
always exactly 2:1 and tagged as a 360° photo (GPano metadata).

**Speed / memory** (35 × 12 MP frames): the first render of a panorama develops the RAWs and aligns
the frames (~1–2 min); both are cached, so re-rendering at another size or format skips that.
A full-resolution 16-bit render (≈ 17,700 × 8,850) needs about 5 GB of RAM — fine on a 16 GB Mac;
on an 8 GB Mac pick 12,288 or smaller (the app suggests this automatically).
The cache lives in `~/Library/Caches/DronePano` (Mac) or `%LOCALAPPDATA%\DronePano` (Windows), is
trimmed automatically to 10 GB, and can be cleared from the top bar.

---

## How it works

1. **Metadata**: DJI gimbal yaw/pitch/roll from each DNG's XMP; the DNG `OpcodeList3` GainMap
   (DJI's lens-vignetting correction, up to ~5.8× in the corners) and, on cameras that use it instead
   (e.g. FC3682, 4000×3000), the `FixVignetteRadial` opcode; exposure from EXIF. The frame size is read from
   the files, so 4032×3024 (Mini 3 Pro) and 4000×3000 sensors both work.
2. **RAW develop** (LibRaw via `rawpy`): AHD demosaic, as-shot white balance, no auto-brightening,
   linear output; GainMap applied in camera RGB; converted to linear sRGB; clipped sensor pixels
   recorded per frame.
3. **Alignment**: SIFT features matched only between frames that overlap according to the gimbal
   angles; gimbal-consistency + RANSAC filtering; bundle adjustment of every frame's rotation plus
   shared focal length, radial distortion and principal point, with a weak prior to the gimbal pose
   (keeps the horizon level and holds featureless sky frames in place).
4. **Exposure**: each frame scaled by its EXIF exposure (shutter × ISO / f²) — exact for RAW data, so
   locked and variable-exposure sets both work. Residual vignetting fitted from overlaps and removed.
   EXIF only undoes the camera's own exposure changes, not the light changing during the ~1 minute
   capture (dawn, dusk): the first and last columns of a DJI sphere are neighbours, so that drift would
   show as one seam. Auto therefore fits a single brightening/darkening rate over capture time
   (EXIF `DateTimeOriginal`) from all overlaps and evens it out when it reaches 0.25 EV (e.g. +0.54 EV
   on a dawn set, 65 s). It then evens out single *odd frames*: now and then a DJI frame comes out
   0.15-0.4 EV brighter or darker than every neighbour with identical recorded settings. A frame is only
   corrected when it is off by at least 0.15 EV, at least 85 % of its (≥ 4) neighbours each see a real
   part of that offset, and the offset is the same in the darker and brighter half of the overlap — a
   gain error scales everything, sun glare lifts the dark half more, so flare frames are left alone.
   Worst frame first, then re-checked. Free per-frame overlap matching is only used when EXIF is missing
   (per frame, overlap statistics are biased by moving clouds and flare); *Camera data only* turns both
   the drift fit and the odd-frame check off.
5. **Clipped highlights**: seams avoid blown-out areas when another frame saw them properly; where all
   frames are clipped (the sun) the least-exposed frame is used. With variable exposure a
   hue-preserving highlight roll-off is applied automatically.
6. **Render**: centre-weighted seams, bicubic remap onto the sphere, 7-level multiband blending on a
   horizontally padded canvas (seamless 360° wrap).
7. **Export**: TIFF (LZW + predictor, sRGB ICC, GPano XMP), JPEG (GPano XMP) or Linear DNG (LinearRaw,
   linear sRGB with an sRGB→XYZ ColorMatrix, D65, BaselineExposure = headroom, GPano XMP).

## Command line (optional)

```
python stitch.py "/path/to/100_0798"                     # full-resolution 16-bit TIFF
python stitch.py <folder> --width 8192 -o small.tif
python stitch.py <folder> --format dng                  # linear DNG for Lightroom
python compare.py ours.tif reference.tif --outdir cmp    # compare with another stitcher's output
```

## Tests and tools

`tools/simulate_exposure.py` turns a locked-exposure set into a realistic auto-exposure set;
`tools/run_sim.py` stitches it and `tools/eval_vs_truth.py` scores brightness evenness against the
locked stitch. Results on the 100_0798 set (4096 px):

| set | median dev. | 95% within | > 0.25 EV | from clipped data |
|---|---|---|---|---|
| moderate, 3.7 EV spread | 0.03 EV | 0.11 EV | 0.12 % | 0.10 % |
| harsh, blown sky | 0.02 EV | 0.10 EV | 0.32 % | 0.34 % (1.04 % without clip handling) |

Not supported yet: exposure *brackets* (several shots per gimbal position for HDR) — the app detects
them and refuses rather than producing a broken result.

## License

MIT — see `LICENSE`. The ready-made app bundles open-source libraries listed in `THIRD_PARTY_NOTICES.md`.
