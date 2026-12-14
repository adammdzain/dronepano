# Third-party software

DronePano's own code is MIT-licensed (see `LICENSE`). The ready-made `DronePano.app` download also bundles the
following open-source components, each under its own license:

| Component | License |
|---|---|
| Python | PSF License |
| NumPy, SciPy | BSD-3-Clause |
| OpenCV (opencv-python-headless) | Apache-2.0 |
| rawpy | MIT; bundles **LibRaw** (LGPL-2.1 or CDDL-1.0, user's choice) |
| tifffile, imagecodecs | BSD-3-Clause (imagecodecs bundles several codec libraries under their own permissive licenses) |
| Pillow | MIT-CMU (HPND) |
| Flask, Werkzeug, Jinja2 | BSD-3-Clause |
| pywebview | BSD-3-Clause |
| PyInstaller bootloader | GPL-2.0 with the PyInstaller bootloader exception (allows distributing bundled apps under any license) |

LibRaw is linked dynamically inside the app bundle
(`DronePano.app/Contents/Frameworks/`), so it can be replaced; its source is at <https://www.libraw.org>.
