"""Times one recommendation query (hard filter included) for the runtime quoted in the report.
Run from the repo root:  python3 docs/report/time_queries.py           (SR Legacy)
                         DATASET=combined python3 docs/report/time_queries.py   (SR Legacy + FNDDS)
Reported in the paper: Apple M1 Pro, 32 GB RAM, macOS 14.6.1, Python 3.13.7."""
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from evaluate import make_profiles, recommend  # noqa: E402
import dataset  # noqa: E402

profiles = [p for _, p in make_profiles()]
for p in profiles[:5]:
    recommend(p, 10)                                   # warm-up, not timed
times = []
for p in profiles:
    start = time.perf_counter()
    recommend(p, 10)
    times.append(time.perf_counter() - start)
print(f"{dataset.DATASET}: mean {1000 * statistics.mean(times):.1f} ms, "
      f"median {1000 * statistics.median(times):.1f} ms over {len(times)} queries")
