# State and action comparison

A profile of 562 Parquet shards (200,835 rows of 14-dimensional float32
states and actions) showed 1.244 s of the 1.931 s alignment check in the
Python function itself, including conversion to nested Python lists.

| Change | Median for the check |
| --- | ---: |
| b9258f0 | 2.179 s |
| Convert dense Arrow vectors directly to NumPy | 0.482 s |
| Also read each shard directly with ParquetFile | 0.235 s |

The check ran in 89% less time. Median time for the full analysis,
including hashing about 8 GB of local data, went from 5.154 s to 2.811 s.
The alignment summary and complete report excluding generation time
matched the original. Storage, cache state and the number of shards affect
the results.

To reproduce, use the same local dataset on both revisions. Measurements
used Python 3.12.3, PyArrow 24.0.0 and NumPy 2.2.6 on a Core Ultra 9 275HX.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 2-5 .venv/bin/python - "$DATASET" <<'PY'
import cProfile, hashlib, json, statistics, sys, timeit
from pathlib import Path
from handumi.dataset.analysis import _state_action_alignment, analyze_dataset

root = Path(sys.argv[1])
def alignment():
    return _state_action_alignment(root, json.loads((root/"meta/info.json").read_text()))

def analysis():
    result = analyze_dataset(root)
    result.pop("generated_at")
    return result

for run in (alignment, analysis):
    print(hashlib.sha256(json.dumps(run(), sort_keys=True).encode()).hexdigest())
    cProfile.run("run()", sort="cumulative")
    print(statistics.median(timeit.repeat(run, number=1, repeat=5)))
PY
```
