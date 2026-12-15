# Raw episode loading and quality checks

A profile of the first three episodes of a local 562-episode towel capture
counted 47,289 calls to the Hugging Face row formatter. Each diagnostic
column caused another pass over all columns, including unrelated features.
Projecting only the needed columns and formatting batches of up to 1,024
frames reduced median wall time from **9.349 s to 1.593 s (83%)**. An
intermediate version formatting whole episodes took 1.677 s. Bounded
batches limit temporary tensor allocations on longer recordings.

The digest covering state and signal bytes and the quality reports was
identical for all three versions. LeRobot metadata loading accounts for
most of the remaining time. The timing includes opening each episode but
excludes interpreter startup, imports and downloads.

Use the same local capture with b9258f0 and the change. On a Core Ultra 9
275HX, Python 3.12.3, NumPy 2.2.6 and LeRobot 0.5.1, run from the checkout
with DATASET set to the raw capture directory.

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
taskset -c 2-5 .venv/bin/python - "$DATASET" <<'PY'
import cProfile, hashlib, json, statistics, sys, timeit
from pathlib import Path
from handumi.dataset.reader import load_raw_episode
from handumi.dataset.quality import validate_episode

root = Path(sys.argv[1])
def run():
    result = []
    for index in range(3):
        d = load_raw_episode(root=root, repo_id=f"local/{root.name}", episode=index)
        result.append([hashlib.sha256(x.tobytes()).hexdigest()
                       for x in [d.states, *d.signals.values()]])
        result.append(validate_episode(d.states, fps=d.fps, signals=d.signals,
                                       episode_index=index).to_dict())
    return result

print(hashlib.sha256(json.dumps(run(), sort_keys=True).encode()).hexdigest())
cProfile.run("run()", sort="cumulative")
print(statistics.median(timeit.repeat(run, number=1, repeat=5)))
PY
```
