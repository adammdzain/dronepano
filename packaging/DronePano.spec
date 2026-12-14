# PyInstaller spec for DronePano.app (macOS, Apple Silicon). Build with:  bash build_mac.sh
import os
import sys

from PyInstaller.utils.hooks import collect_all

sys.path.insert(0, os.path.abspath(os.path.join(SPECPATH, "..")))
from dronepano import __version__  # noqa: E402

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))

# tifffile writes LZW through imagecodecs, which loads its codec extensions lazily, so PyInstaller
# cannot see them; collect the whole package explicitly.
ic_datas, ic_binaries, ic_hidden = collect_all("imagecodecs")

a = Analysis(
    [os.path.join(ROOT, "mac_app.py")],
    pathex=[ROOT],
    binaries=ic_binaries,
    datas=[(os.path.join(ROOT, "web"), "web")] + ic_datas,
    hiddenimports=ic_hidden + ["app", "stitch"],
    excludes=["tkinter", "_tkinter", "matplotlib", "IPython", "pytest", "PyQt5", "PyQt6", "PySide2", "PySide6",
              "gi", "qtpy", "cefpython3", "clr", "clr_loader", "pythonnet"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DronePano",
    debug=False,
    strip=False,
    upx=False,
    console=False,
    argv_emulation=False,
    target_arch="arm64",
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="DronePano")

app = BUNDLE(
    coll,
    name="DronePano.app",
    icon=os.path.join(SPECPATH, "DronePano.icns"),
    bundle_identifier="app.dronepano.DronePano",
    version=__version__,
    info_plist={
        "CFBundleName": "DronePano",
        "CFBundleDisplayName": "DronePano",
        "CFBundleShortVersionString": __version__,
        "CFBundleVersion": __version__,
        "LSMinimumSystemVersion": "12.0",
        "LSApplicationCategoryType": "public.app-category.photography",
        "NSHighResolutionCapable": True,
        "NSRequiresAquaSystemAppearance": False,
        # The UI is served from 127.0.0.1 inside the app; allow the web view to load it over http.
        "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
        # Shown by macOS the first time the app browses these places.
        "NSDesktopFolderUsageDescription": "DronePano opens drone panorama DNG files and saves stitched panoramas on your Desktop.",
        "NSDocumentsFolderUsageDescription": "DronePano opens drone panorama DNG files and saves stitched panoramas in Documents.",
        "NSDownloadsFolderUsageDescription": "DronePano opens drone panorama DNG files and saves stitched panoramas in Downloads.",
        "NSRemovableVolumesUsageDescription": "DronePano reads panorama DNG files directly from your drone's SD card.",
        "NSNetworkVolumesUsageDescription": "DronePano opens panorama DNG files stored on network drives.",
    },
)
