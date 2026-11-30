from __future__ import annotations

import runpy
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT / "scripts/prepare_formal_a800_batches.py"


def test_writing_formal_batches_prepares_slurm_log_directories(
    tmp_path: Path,
) -> None:
    namespace = runpy.run_path(str(SCRIPT))
    log_dirs = tuple(tmp_path / name for name in ("chemprop", "trans", "periogt", "grin"))
    namespace["write_batches"].__globals__["FORMAL_LOG_DIRS"] = log_dirs

    inventory = namespace["write_batches"](tmp_path / "batches")

    assert len(inventory) == 26
    assert sum(int(row["jobs"]) for row in inventory) == 8610
    assert all(directory.is_dir() for directory in log_dirs)
