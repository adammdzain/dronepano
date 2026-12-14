"""Cross-platform system helpers (Windows / macOS / Linux): RAM, peak memory, cache dir, reveal file."""
from __future__ import annotations

import os
import platform
import subprocess
import sys


def total_ram_gb() -> float:
    try:
        if sys.platform == "win32":
            import ctypes

            class MEMSTAT(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = MEMSTAT()
            st.dwLength = ctypes.sizeof(MEMSTAT)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return st.ullTotalPhys / 2 ** 30
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5)
            return int(out.stdout.strip()) / 2 ** 30
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    except Exception:
        return 0.0


def peak_rss_gb() -> float:
    """Peak resident memory of this process so far."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE  # 64-bit handle; default int truncates it
            fn = k32.K32GetProcessMemoryInfo
            fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
            return pmc.PeakWorkingSetSize / 2 ** 30
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 2 ** 30 if sys.platform == "darwin" else r / 2 ** 20  # bytes on macOS, KiB on Linux
    except Exception:
        return 0.0


def cpu_name() -> str:
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                 timeout=5)
            if out.stdout.strip():
                return out.stdout.strip()
        return platform.processor() or platform.machine()
    except Exception:
        return platform.machine()


def app_data_dir() -> str:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~\\AppData\\Local")
        return os.path.join(base, "DronePano")
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Caches/DronePano")
    return os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "DronePano")


def reveal(path: str) -> None:
    """Show a file in Explorer / Finder (or open its folder on Linux)."""
    path = os.path.abspath(path)
    if sys.platform == "win32":
        subprocess.Popen(["explorer", "/select,", path])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", path])
    else:
        subprocess.Popen(["xdg-open", os.path.dirname(path)])


def browse_roots() -> list[dict]:
    """Starting points for the folder browser: home, desktop/pictures, drives / mounted volumes."""
    home = os.path.expanduser("~")
    roots = [{"name": "Home", "path": home}]
    for sub in ("Desktop", "Pictures", "Downloads"):
        p = os.path.join(home, sub)
        if os.path.isdir(p):
            roots.append({"name": sub, "path": p})
    if sys.platform == "win32":
        import string
        for d in string.ascii_uppercase:
            p = f"{d}:\\"
            if os.path.exists(p):
                roots.append({"name": f"{d}:", "path": p})
    elif sys.platform == "darwin":
        try:
            for v in sorted(os.listdir("/Volumes")):
                roots.append({"name": v, "path": os.path.join("/Volumes", v)})
        except OSError:
            pass
    else:
        for base in ("/media", "/mnt"):
            if os.path.isdir(base):
                roots.append({"name": base, "path": base})
    return roots


BYTES_PER_PIXEL = 34.0   # peak process memory per output pixel (measured: 5.9 GB at 17664 x 8832)
BASE_MEMORY_GB = 1.0     # frames, caches and Python itself


def estimate_peak_gb(width: int) -> float:
    return BASE_MEMORY_GB + width * (width // 2) * BYTES_PER_PIXEL / 2 ** 30


def recommended_width(ram_gb: float, native: int = 17664) -> int:
    """Largest output width that should render without heavy swapping."""
    if ram_gb <= 0:
        return 12288
    budget = max(0.5, ram_gb * 0.65 - BASE_MEMORY_GB) * 2 ** 30
    w = int((budget / BYTES_PER_PIXEL * 2) ** 0.5)  # W*H = W^2/2 pixels
    if w >= native:
        return native
    return max(4096, w // 512 * 512)
