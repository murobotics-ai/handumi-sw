# Dataset payload fingerprints

Hashing the same 637 files (8,030,125,997 bytes, including 71 video shards)
took **2.351 s on b9258f0 and 0.753 s with four workers** (68% less wall
time). In the baseline profile, updating SHA-256 accounted for 1.774 s of
2.414 s. Independent files can be read in parallel while the final digest
still consumes records in sorted path order.

The median for the full dataset analysis fell from 5.154 s to 3.688 s.
Both the manifest and the analysis report, excluding the generation time,
matched the original. These are five-run local medians after warming the
filesystem cache. Cold storage, concurrent load and the number of available
cores can change the gain. This does not reduce the bytes hashed.

Use the same unmodified converted dataset on each revision. Measurements
used a Core Ultra 9 275HX, Python 3.12.3, NumPy 2.2.6 and PyArrow 24.0.0.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 2-5 .venv/bin/python - "$DATASET" <<'PY'
import cProfile, hashlib, json, statistics, sys, timeit
from handumi.dataset.analysis import analyze_dataset, dataset_payload_manifest

for operation in (dataset_payload_manifest, analyze_dataset):
    def run():
        result = operation(sys.argv[1])
        result.pop("generated_at", None)
        return result

    print(hashlib.sha256(json.dumps(run(), sort_keys=True).encode()).hexdigest())
    cProfile.run("run()", sort="cumulative")
    print(statistics.median(timeit.repeat(run, number=1, repeat=5)))
PY
```
