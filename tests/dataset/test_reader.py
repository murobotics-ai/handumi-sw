"""Hub snapshot helpers for LeRobot datasets."""

from __future__ import annotations

import json
from pathlib import Path

from handumi.dataset.reader import ensure_dataset, ensure_metadata


def _write_info(root: Path, *, videos: bool = True) -> None:
    features = {"observation.state": {"dtype": "float32"}}
    if videos:
        features["observation.images.cam"] = {"dtype": "video"}
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(
        json.dumps({"total_episodes": 1, "features": features})
    )


def _write_parquet(root: Path) -> None:
    dest = root / "data" / "chunk-000"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "episode_000000.parquet").write_bytes(b"parquet")


def _write_video(root: Path) -> None:
    dest = root / "videos" / "observation.images.cam" / "chunk-000"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "episode_000000.mp4").write_bytes(b"video")


def test_ensure_dataset_downloads_the_full_hub_tree(tmp_path, monkeypatch) -> None:
    dest = tmp_path / "tblock-all-piper-clean-bi_piper_follower"
    seen: list[dict[str, object]] = []

    def fake_download(resolved, *, allow_patterns=None):
        seen.append({"repo_id": resolved.repo_id, "allow_patterns": allow_patterns})
        _write_info(resolved.root)
        _write_parquet(resolved.root)
        _write_video(resolved.root)
        (resolved.root / "README.md").write_text("# dataset\n")

    monkeypatch.setattr("handumi.dataset.reader._download_hub_snapshot", fake_download)
    info = ensure_dataset(repo_id="murobotics/tblock-all-piper-clean-bi_piper_follower", root=dest)
    assert info["total_episodes"] == 1
    assert seen == [
        {"repo_id": "murobotics/tblock-all-piper-clean-bi_piper_follower", "allow_patterns": None}
    ]
    assert (dest / "data" / "chunk-000" / "episode_000000.parquet").is_file()
    assert (dest / "videos" / "observation.images.cam" / "chunk-000" / "episode_000000.mp4").is_file()
    assert (dest / "README.md").is_file()


def test_ensure_dataset_skips_a_complete_local_tree(tmp_path, monkeypatch) -> None:
    dest = tmp_path / "already-local"
    _write_info(dest)
    _write_parquet(dest)
    _write_video(dest)
    monkeypatch.setattr(
        "handumi.dataset.reader._download_hub_snapshot",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("complete trees must not fetch")),
    )
    info = ensure_dataset(repo_id="murobotics/already-local", root=dest)
    assert info["total_episodes"] == 1


def test_ensure_dataset_refetches_when_only_metadata_is_present(tmp_path, monkeypatch) -> None:
    dest = tmp_path / "meta-only"
    _write_info(dest)
    fetched = []

    def fake_download(resolved, *, allow_patterns=None):
        fetched.append(allow_patterns)
        _write_parquet(resolved.root)
        _write_video(resolved.root)

    monkeypatch.setattr("handumi.dataset.reader._download_hub_snapshot", fake_download)
    ensure_dataset(repo_id="murobotics/meta-only", root=dest)
    assert fetched == [None]


def test_ensure_metadata_still_limits_the_download_to_meta(tmp_path, monkeypatch) -> None:
    dest = tmp_path / "meta-fetch"
    seen: list[list[str] | None] = []

    def fake_download(resolved, *, allow_patterns=None):
        seen.append(allow_patterns)
        _write_info(resolved.root, videos=False)

    monkeypatch.setattr("handumi.dataset.reader._download_hub_snapshot", fake_download)
    ensure_metadata(repo_id="murobotics/meta-fetch", root=dest)
    assert seen == [["meta/**"]]


def test_load_raw_episode_batches_only_diagnostics(monkeypatch) -> None:
    from types import SimpleNamespace

    import numpy as np
    from datasets import Dataset
    from lerobot.datasets.io_utils import hf_transform_to_torch

    from handumi.dataset.raw import (
        HANDUMI_CAPTURE_SCHEMA,
        HANDUMI_STATE_SEMANTICS,
        HANDUMI_TRACKING_SCHEMA,
    )
    from handumi.dataset.reader import load_raw_episode

    info = {
        "handumi": {
            "tracking_schema": HANDUMI_TRACKING_SCHEMA,
            "capture_schema": HANDUMI_CAPTURE_SCHEMA,
            "state_semantics": HANDUMI_STATE_SEMANTICS,
            "sources": {},
        }
    }
    count = 1025
    order = np.arange(count)[::-1]
    states = np.arange(count * 16, dtype=np.float32).reshape(count, 16)
    clock = 2**55 + np.arange(count, dtype=np.int64)
    table = Dataset.from_dict(
        {
            "action": states,
            "observation.valid": [[1] * 8] * count,
            "observation.tracking.device_time_ns": clock[:, None],
            "observation.images.workspace": ["unused"] * count,
        }
    ).select(order.tolist())
    calls = []

    def transform(batch):
        assert "observation.images.workspace" not in batch
        calls.append(len(batch["action"]))
        return hf_transform_to_torch(batch)

    table.set_transform(transform)
    dataset = SimpleNamespace(meta=SimpleNamespace(info=info), fps=20, hf_dataset=table)
    monkeypatch.setattr("handumi.dataset.reader.open_dataset", lambda *a, **kw: dataset)

    result = load_raw_episode(episode=0, source="action")

    assert calls == [1024, 1]
    assert result.fps == 20
    np.testing.assert_array_equal(result.states, states[order], strict=True)
    np.testing.assert_array_equal(
        result.signals["observation.tracking.device_time_ns"], clock[order], strict=True
    )
    assert result.signals["observation.valid"].shape == (count, 8)
