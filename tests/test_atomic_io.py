from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from polyfid.io import atomic_save_npz, atomic_write_parquet


def _temporary_outputs(destination: Path) -> list[Path]:
    return list(destination.parent.glob(f".{destination.name}.*.tmp"))


def test_atomic_npz_replaces_complete_destination(tmp_path: Path) -> None:
    destination = tmp_path / "embeddings.npz"
    np.savez_compressed(destination, values=np.asarray([0]))

    atomic_save_npz(destination, {"values": np.asarray([1, 2, 3])})

    with np.load(destination, allow_pickle=False) as payload:
        assert payload["values"].tolist() == [1, 2, 3]
    assert not _temporary_outputs(destination)


def test_atomic_npz_failure_leaves_no_partial_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "embeddings.npz"

    def fail_after_partial_write(handle: object, **_: object) -> None:
        handle.write(b"partial")
        raise OSError("simulated interrupted write")

    monkeypatch.setattr(np, "savez_compressed", fail_after_partial_write)
    with pytest.raises(OSError, match="interrupted write"):
        atomic_save_npz(destination, {"values": np.asarray([1])})

    assert not destination.exists()
    assert not _temporary_outputs(destination)


def test_atomic_parquet_failure_preserves_complete_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "metrics.parquet"
    original = pd.DataFrame({"value": [1, 2]})
    atomic_write_parquet(original, destination)

    def fail_after_partial_write(
        self: pd.DataFrame,
        path: str | Path,
        *,
        index: bool = False,
    ) -> None:
        del self, index
        Path(path).write_bytes(b"partial")
        raise OSError("simulated interrupted write")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_after_partial_write)
    with pytest.raises(OSError, match="interrupted write"):
        atomic_write_parquet(pd.DataFrame({"value": [3]}), destination)

    pd.testing.assert_frame_equal(pd.read_parquet(destination), original)
    assert not _temporary_outputs(destination)
