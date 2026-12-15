"""Check frame boundaries and values when decoding Arrow vectors."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from handumi.dataset.analysis import _state_action_alignment, _vector_matrix


@pytest.mark.parametrize(
    "kind",
    [pa.list_(pa.float32()), pa.list_(pa.float32(), 2), pa.large_list(pa.float64())],
)
def test_vector_matrix_preserves_slices_and_child_nulls(kind) -> None:
    chunk = pa.array([[8, 9], [1, None], [2, -np.inf]], type=kind)
    for column in [
        pa.chunked_array([chunk.slice(1)]),
        pa.chunked_array([chunk.slice(2), chunk.slice(0, 1)]),
    ]:
        np.testing.assert_array_equal(
            _vector_matrix(column),
            np.asarray(column.to_pylist(), dtype=np.float64),
            strict=True,
        )


def test_ragged_vectors_do_not_move_values_between_frames() -> None:
    data = pa.chunked_array([[[1.0], [2.0, 3.0, 4.0]]])
    with pytest.raises(ValueError):
        _vector_matrix(data)


def test_alignment_counts_nonfinite_rows_and_partial_differences(tmp_path: Path) -> None:
    chunk = tmp_path / "data" / "chunk-000"
    chunk.mkdir(parents=True)
    table = pa.table(
        {
            "observation.state": [[1.0, 1.0], [2.0, np.inf], [3.0, np.nan], [4.0, 2.0]],
            "action": [[1.0, 1.0], [2.0, np.inf], [-1.0, np.nan], [4.0, 3.0]],
        }
    )
    pq.write_table(table, chunk / "file-000.parquet", row_group_size=2)
    info = {"features": {key: {"shape": [2]} for key in table.column_names}}
    assert _state_action_alignment(tmp_path, info) == {
        "comparable": True,
        "rows": 4,
        "finite_rows": 2,
        "exact_equal_rows": 2,
        "exact_equal_fraction": 0.5,
        "max_abs_difference": 4.0,
    }
