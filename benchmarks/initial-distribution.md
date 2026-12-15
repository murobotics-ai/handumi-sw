# Initial joint distribution

On a local bi_piper_follower conversion with 562 episodes, 200,835 frames,
14 values per state and one Parquet file per episode, the median time for
the complete report fell from 1.319 s to 0.343 s (74%). The original
profile attributed 1.304 of 1.330 s to extracting the first states.

| Revision or change | Median of seven warm runs |
| --- | ---: |
| b9258f0 | 1.319 s |
| Convert only candidate states to Python | 0.643 s |
| Also open each shard directly with ParquetFile | 0.343 s |

All three produced identical SHA-256 digests of the sorted JSON report.
This measures local reads and computation, excluding process startup and
YAML output. File size, layout and storage affect the result.

Run from the checkout with the same converted dataset on each revision.
The measurements used a Core Ultra 9 275HX, CPUs 2–5, Python 3.12.3,
NumPy 2.2.6 and PyArrow 24.0.0.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 2-5 .venv/bin/python - "$DATASET" <<'PY'
import cProfile, hashlib, json, statistics, sys, timeit
from handumi.dataset.initial_distribution import initial_distribution

def run():
    return initial_distribution(sys.argv[1])

print(hashlib.sha256(json.dumps(run(), sort_keys=True).encode()).hexdigest())
cProfile.run("run()", sort="cumulative")
print(statistics.median(timeit.repeat(run, number=1, repeat=7)))
PY
```
