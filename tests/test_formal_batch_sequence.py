from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest


PROJECT = Path(__file__).resolve().parents[1]
SEQUENCE = PROJECT / "scripts/submit_formal_batch_sequence.sh"


@pytest.mark.parametrize("submission_fails", [False, True])
def test_ordered_batches_wait_and_keep_restart_records(
    tmp_path: Path, submission_fails: bool
) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls = tmp_path / "calls"
    events = tmp_path / "events"
    active = tmp_path / "active"
    helpers = {
        "squeue": (
            '#!/usr/bin/env bash\n'
            'if [[ "$*" == *"%A"* ]]; then\n'
            '  if [[ -f "${FAKE_ACTIVE}" ]]; then cat "${FAKE_ACTIVE}"; fi\n'
            '  echo 99999\n'
            'fi\n'
        ),
        "sleep": (
            '#!/usr/bin/env bash\n'
            'if [[ "$1" == "300" ]]; then\n'
            '  echo drain >> "${FAKE_EVENTS}"\n'
            '  : > "${FAKE_ACTIVE}"\n'
            'fi\n'
        ),
        "sbatch": (
            '#!/usr/bin/env bash\n'
            'printf "%s\\n" "$*" >> "${FAKE_CALLS}"\n'
            'echo submit >> "${FAKE_EVENTS}"\n'
            'if [[ "${FAKE_FAIL}" == "1" ]]; then echo "submission failed" >&2; exit 2; fi\n'
            'count=$(wc -l < "${FAKE_CALLS}")\n'
            'job_id=$((9000 + count))\n'
            'printf "%s\\n" "${job_id}" > "${FAKE_ACTIVE}"\n'
            'printf "Submitted batch job %s\\n" "${job_id}"\n'
        ),
    }
    for name, content in helpers.items():
        p = fake_bin / name
        p.write_text(content)
        p.chmod(0o755)

    batches = []
    jobs = []
    for index in range(2):
        job = tmp_path / f"job_{index}.sbatch"
        job.write_text("#!/usr/bin/env bash\n")
        batch = tmp_path / f"batch_{index}.txt"
        batch.write_text(f"{job}\n")
        batches.append(batch)
        jobs.append(job)
    sequence = tmp_path / "sequence.txt"
    sequence.write_text("# order\n" + "\n".join(map(str, batches)) + "\n")
    inherited_record = tmp_path / "unused_combined_record.tsv"
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "TARGET_QOS": "16gpus",
        "SUBMIT_LOG": str(tmp_path / "submit.log"),
        "ACCEPTED_LIST": str(inherited_record),
        "FAKE_CALLS": str(calls),
        "FAKE_EVENTS": str(events),
        "FAKE_ACTIVE": str(active),
        "FAKE_FAIL": "1" if submission_fails else "0",
    }
    result = subprocess.run(
        ["bash", str(SEQUENCE), str(sequence)],
        env=env, capture_output=True, text=True, timeout=20,
    )
    if submission_fails:
        assert result.returncode == 2
        assert len(calls.read_text().splitlines()) == 1
        assert not Path(f"{batches[1]}.accepted.tsv").exists()
        return

    assert result.returncode == 0, result.stdout + result.stderr
    assert events.read_text().splitlines() == ["submit", "drain", "submit", "drain"]
    for batch, job in zip(batches, jobs):
        records = Path(f"{batch}.accepted.tsv").read_text().splitlines()
        assert len(records) == 1
        assert records[0].split("\t")[0] == str(job)
    assert not inherited_record.exists()

    subprocess.run(
        ["bash", str(SEQUENCE), str(sequence)],
        env=env, capture_output=True, text=True, check=True, timeout=20,
    )
    assert calls.read_text().splitlines() == [f"--qos=16gpus {job}" for job in jobs]
