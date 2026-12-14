"""Run the pipeline on a simulated variable-exposure cache (see simulate_exposure.py).

python tools/run_sim.py <dng-folder> <sim_cache> <out.tif> [--width 4096] [pipeline option=value ...]
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dronepano.pipeline import Options, Pipeline  # noqa: E402

folder, cache, out = sys.argv[1:4]
kw = {"width": 4096, "levels": 6}
for arg in sys.argv[4:]:
    k, v = arg.lstrip("-").split("=")
    d = getattr(Options(), k)
    kw[k] = (v.lower() in ("1", "true", "yes")) if isinstance(d, bool) else (type(d)(v) if d is not None else int(v))
exp = json.load(open(os.path.join(cache, "exposures.json"))) if os.path.exists(os.path.join(cache, "exposures.json")) else {}


class SimPipeline(Pipeline):
    def load(self):
        super().load()
        for m in self.metas:
            if m.name in exp:
                m.exposure_time = exp[m.name]["exposure_time"]


if __name__ == "__main__":
    t = time.time()
    p = SimPipeline(folder, out, Options(**kw), cache_dir=cache)
    p.run()
    print(f"gains {p.gains.min():.3f}..{p.gains.max():.3f}  done {time.time() - t:.0f}s")
