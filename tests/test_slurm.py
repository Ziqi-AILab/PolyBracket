from __future__ import annotations

import csv
import json
import os
import runpy
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml


PROJECT = Path(__file__).resolve().parents[1]
GENERATOR = PROJECT / "scripts" / "generate_job_matrix.py"
SELECTOR = PROJECT / "scripts" / "select_pretraining_recipe.py"
SLURM = PROJECT / "slurm"
SUBMITTER = PROJECT / "scripts" / "submit_slurms_limited.sh"
LAUNCHER = PROJECT / "scripts" / "launch_slurm_submitter.sh"


@pytest.fixture()
def generator_namespace() -> dict[str, object]:
    return runpy.run_path(str(GENERATOR))


def _assert_4090_scripts(paths: list[Path]) -> None:
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "#SBATCH --partition=gpu4090" in text
        assert "#SBATCH --gres=gpu:4090:1" in text
        assert "#SBATCH --qos=" not in text
        assert "source " not in text
        assert 'PYTHON_BIN="${PROJECT_DIR}/.conda/env/bin/python"' in text
        assert '"${PYTHON_BIN}" scripts/run_pretraining.py' in text
        assert "--learning-rate" in text
        assert "--boundary-fraction" in text
        assert "--interior-fraction" in text
        assert "--resume-existing" in text
        subprocess.run(["bash", "-n", str(path)], check=True, capture_output=True)


def test_development_matrix_is_exact_and_isolated(
    tmp_path: Path, generator_namespace: dict[str, object]
) -> None:
    jobs = generator_namespace["write_matrix"]("development", tmp_path)

    assert len(jobs) == 30
    assert Counter(job.arm for job in jobs) == {"A0": 6, "B0": 6, "A_att": 18}
    assert {job.seed for job in jobs} == {13, 37}
    assert {job.matrix for job in jobs} == {"development"}
    assert {job.learning_rate for job in jobs if job.arm == "A0"} == {
        1e-5,
        3e-5,
        1e-4,
    }
    assert {job.learning_rate for job in jobs if job.arm == "B0"} == {
        3e-5,
        1e-4,
        3e-4,
    }
    assert {
        (job.boundary_fraction, job.interior_fraction)
        for job in jobs
        if job.arm == "A_att"
    } == {(0.50, 0.40), (0.65, 0.25), (0.80, 0.10)}

    manifest = tmp_path / "development_manifest.tsv"
    with manifest.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(rows) == 30
    assert {row["matrix"] for row in rows} == {"development"}
    assert not (tmp_path / "formal_job_list.txt").exists()
    assert not (tmp_path / "controls_job_list.txt").exists()
    _assert_4090_scripts(sorted(tmp_path.glob("*.sbatch")))


def test_formal_and_controls_require_and_use_selected_recipe(
    tmp_path: Path, generator_namespace: dict[str, object]
) -> None:
    recipe_type = generator_namespace["SelectedRecipe"]
    recipe = recipe_type(3e-5, 1e-4, 0.65, 0.25)
    write_matrix = generator_namespace["write_matrix"]

    with pytest.raises(ValueError, match="selected development recipe"):
        write_matrix("formal", tmp_path / "missing")

    formal_dir = tmp_path / "formal"
    formal = write_matrix("formal", formal_dir, recipe)
    assert len(formal) == 30
    assert Counter(job.arm for job in formal) == {
        "B0": 5,
        "A0": 5,
        "A_att": 5,
        "A_gcl": 5,
        "A_eqs": 5,
        "B_eqs": 5,
    }
    assert {job.learning_rate for job in formal if job.arm in {"B0", "B_eqs"}} == {1e-4}
    assert {job.learning_rate for job in formal if job.arm not in {"B0", "B_eqs"}} == {3e-5}
    assert not (formal_dir / "controls_job_list.txt").exists()
    _assert_4090_scripts(sorted(formal_dir.glob("*.sbatch")))

    controls_dir = tmp_path / "controls"
    controls = write_matrix("controls", controls_dir, recipe)
    assert len(controls) == 12
    assert Counter(job.arm for job in controls) == {
        "matched_random_masking": 3,
        "permuted_boundary_masking": 3,
        "equivalence_only": 3,
        "topology_negative_only": 3,
    }
    assert {job.seed for job in controls} == {42, 123, 777}
    assert not (controls_dir / "formal_job_list.txt").exists()
    _assert_4090_scripts(sorted(controls_dir.glob("*.sbatch")))


def test_selected_recipe_loader_accepts_only_declared_candidates(
    tmp_path: Path, generator_namespace: dict[str, object]
) -> None:
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(
        "selected_recipe:\n"
        "  warm_learning_rate: 0.00003\n"
        "  scratch_learning_rate: 0.0001\n"
        "  boundary_fraction: 0.65\n"
        "  interior_fraction: 0.25\n",
        encoding="utf-8",
    )
    recipe = generator_namespace["load_selected_recipe"](recipe_path)
    assert recipe.warm_learning_rate == 3e-5
    assert recipe.scratch_learning_rate == 1e-4

    recipe_path.write_text(
        "warm_learning_rate: 0.00002\n"
        "scratch_learning_rate: 0.0001\n"
        "boundary_fraction: 0.65\n"
        "interior_fraction: 0.25\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="warm_learning_rate"):
        generator_namespace["load_selected_recipe"](recipe_path)


def test_recipe_selector_uses_final_validation_mean_from_dev_seeds_only(
    tmp_path: Path,
) -> None:
    namespace = runpy.run_path(str(SELECTOR))
    manifest_path = tmp_path / "development_manifest.tsv"
    fields = (
        "matrix",
        "arm",
        "seed",
        "learning_rate",
        "boundary_fraction",
        "interior_fraction",
        "output_dir",
    )
    rows: list[dict[str, object]] = []

    def add(
        arm: str,
        seed: int,
        learning_rate: float,
        boundary: float,
        interior: float,
        final_loss: float,
        *,
        matrix: str = "development",
    ) -> None:
        run_dir = tmp_path / f"{matrix}_{arm}_{seed}_{learning_rate}_{boundary}"
        run_dir.mkdir(parents=True)
        metrics = run_dir / "metrics.jsonl"
        metrics.write_text(
            '{"epoch": 0, "validation_mlm_loss": 9.9}\n'
            + f'{{"epoch": 2, "validation_mlm_loss": {final_loss}}}\n',
            encoding="utf-8",
        )
        (run_dir / "run_result.json").write_text(
            json.dumps({"metrics_path": str(metrics)}) + "\n",
            encoding="utf-8",
        )
        rows.append(
            {
                "matrix": matrix,
                "arm": arm,
                "seed": seed,
                "learning_rate": learning_rate,
                "boundary_fraction": boundary,
                "interior_fraction": interior,
                "output_dir": str(run_dir),
            }
        )

    for seed, loss in ((13, 1.2), (37, 1.0)):
        add("A0", seed, 1e-5, 0.65, 0.25, loss)
    for seed, loss in ((13, 0.8), (37, 0.9)):
        add("A0", seed, 3e-5, 0.65, 0.25, loss)
    for seed, loss in ((13, 1.0), (37, 1.1)):
        add("B0", seed, 3e-5, 0.65, 0.25, loss)
    for seed, loss in ((13, 0.9), (37, 0.8)):
        add("B0", seed, 1e-4, 0.65, 0.25, loss)
    for seed, loss in ((13, 0.75), (37, 0.85)):
        add("A_att", seed, 3e-5, 0.50, 0.40, loss)
    for seed, loss in ((13, 0.65), (37, 0.70)):
        add("A_att", seed, 3e-5, 0.65, 0.25, loss)
    # A formal seed with an unrealistically small loss must not affect selection.
    add("A0", 42, 1e-4, 0.65, 0.25, 0.01, matrix="formal")

    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    output = tmp_path / "selected_recipe.yaml"
    result = namespace["select_recipe"](manifest_path, output)
    assert result["selection"]["development_seeds"] == [13, 37]
    assert result["selected_recipe"] == {
        "warm_learning_rate": 3e-5,
        "scratch_learning_rate": 1e-4,
        "boundary_fraction": 0.65,
        "interior_fraction": 0.25,
    }
    loaded = yaml.safe_load(output.read_text(encoding="utf-8"))
    assert loaded["selected_recipe"] == result["selected_recipe"]


def test_static_templates_use_real_single_gpu_cli_entries() -> None:
    templates = {
        "continued_pretrain.sbatch": ("gpu4090", "gpu:4090:1", "run_pretraining.py"),
        "embedding_cache.sbatch": ("gpua800", "gpu:a800:1", "embeddings cache"),
        "fidelity_evaluate.sbatch": ("gpua800", "gpu:a800:1", "fidelity evaluate"),
        "fidelity_invariance.sbatch": ("gpua800", "gpu:a800:1", "fidelity invariance"),
        "fidelity_boundary_mlm.sbatch": ("gpua800", "gpu:a800:1", "fidelity boundary-mlm"),
        "fidelity_retention.sbatch": ("gpua800", "gpu:a800:1", "fidelity retention"),
        "downstream_adaptation.sbatch": ("gpua800", "gpu:a800:1", "downstream adapt"),
        "chemprop_baseline.sbatch": ("gpua800", "gpu:a800:1", "downstream baseline"),
        "transpolymer_external_reference.sbatch": (
            "gpua800",
            "gpu:a800:1",
            "downstream external-baseline",
        ),
    }
    assert {path.name for path in (SLURM / "templates").glob("*.sbatch")} == set(templates)
    for name, (partition, gpu, command) in templates.items():
        path = SLURM / "templates" / name
        text = path.read_text(encoding="utf-8")
        assert f"#SBATCH --partition={partition}" in text
        assert text.count(gpu) == 1
        assert "#SBATCH --qos=" not in text
        assert "source " not in text
        assert 'PYTHON_BIN="${PROJECT_DIR}/.conda/env/bin/python"' in text
        assert command in text
        subprocess.run(["bash", "-n", str(path)], check=True, capture_output=True)


def test_submitter_requires_launch_time_qos_and_enforces_queue_limit() -> None:
    text = SUBMITTER.read_text(encoding="utf-8")
    assert "TARGET_QOS to 8gpus or 16gpus" in text
    assert 'squeue -r -u "${USER}" -h -t R,PD -o "%q"' in text
    assert 'awk -v q="${TARGET_QOS}"' in text
    assert "if (( current_rp < 16 )); then" in text
    assert "sleep 300" in text
    assert text.splitlines().count("  sleep 3") == 2
    assert 'sbatch --qos="${TARGET_QOS}"' in text
    assert "response=" in text
    assert 'cd "${project_dir}"' in text
    assert "accepted_list=" in text
    assert "Already accepted; skipping" in text
    subprocess.run(["bash", "-n", str(SUBMITTER)], check=True, capture_output=True)


def test_submitter_restart_skips_scripts_already_accepted_by_slurm(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls = tmp_path / "sbatch_calls.txt"
    for name, body in {
        "squeue": "#!/usr/bin/env bash\nexit 0\n",
        "sleep": "#!/usr/bin/env bash\nexit 0\n",
        "sbatch": (
            "#!/usr/bin/env bash\n"
            "printf '%s\\n' \"$*\" >> \"${FAKE_SBATCH_CALLS}\"\n"
            "printf 'Submitted batch job 9001\\n'\n"
        ),
    }.items():
        path = fake_bin / name
        path.write_text(body, encoding="utf-8")
        path.chmod(0o755)

    jobs = []
    for index in range(2):
        job = tmp_path / f"job_{index}.sbatch"
        job.write_text("#!/usr/bin/env bash\n", encoding="utf-8")
        jobs.append(job.resolve())
    job_list = tmp_path / "jobs.txt"
    job_list.write_text("".join(f"{job}\n" for job in jobs), encoding="utf-8")
    accepted = tmp_path / "accepted.tsv"
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "TARGET_QOS": "8gpus",
        "ACCEPTED_LIST": str(accepted),
        "SUBMIT_LOG": str(tmp_path / "submit.log"),
        "FAKE_SBATCH_CALLS": str(calls),
    }

    for _ in range(2):
        subprocess.run(
            ["bash", str(SUBMITTER), str(job_list)],
            cwd=tmp_path,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )

    assert calls.read_text(encoding="utf-8").splitlines() == [
        f"--qos=8gpus {job}" for job in jobs
    ]
    accepted_paths = [
        line.split("\t", 1)[0]
        for line in accepted.read_text(encoding="utf-8").splitlines()
    ]
    assert accepted_paths == [str(job) for job in jobs]


def test_submitter_retries_observed_qos_submit_race(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls = tmp_path / "sbatch_calls.txt"
    for name, body in {
        "squeue": "#!/usr/bin/env bash\nexit 0\n",
        "sleep": "#!/usr/bin/env bash\nexit 0\n",
        "sbatch": (
            "#!/usr/bin/env bash\n"
            "printf '%s\\n' \"$*\" >> \"${FAKE_SBATCH_CALLS}\"\n"
            "attempts=$(wc -l < \"${FAKE_SBATCH_CALLS}\")\n"
            "if [[ \"${attempts}\" -eq 1 ]]; then\n"
            "  printf 'sbatch: error: QOSMaxSubmitJobPerUserLimit\\n' >&2\n"
            "  exit 1\n"
            "fi\n"
            "printf 'Submitted batch job 9002\\n'\n"
        ),
    }.items():
        path = fake_bin / name
        path.write_text(body, encoding="utf-8")
        path.chmod(0o755)

    job = (tmp_path / "job.sbatch").resolve()
    job.write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    job_list = tmp_path / "jobs.txt"
    job_list.write_text(f"{job}\n", encoding="utf-8")
    accepted = tmp_path / "accepted.tsv"
    submit_log = tmp_path / "submit.log"
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "TARGET_QOS": "8gpus",
        "ACCEPTED_LIST": str(accepted),
        "SUBMIT_LOG": str(submit_log),
        "FAKE_SBATCH_CALLS": str(calls),
    }
    subprocess.run(
        ["bash", str(SUBMITTER), str(job_list)],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    assert len(calls.read_text(encoding="utf-8").splitlines()) == 2
    assert "Submitted batch job 9002" in accepted.read_text(encoding="utf-8")
    assert "waiting 300 seconds and retrying" in submit_log.read_text(encoding="utf-8")


def test_launcher_uses_one_nohup_process_and_reports_pid_and_logs() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert text.count("nohup bash") == 1
    assert "setsid" not in text
    assert "submit_pid=$!" in text
    assert "PID_FILE=" in text
    assert "SUBMIT_LOG=" in text
    assert "NOHUP_LOG=" in text
    assert "ACCEPTED_LIST=" in text
    subprocess.run(["bash", "-n", str(LAUNCHER)], check=True, capture_output=True)


def test_pretraining_entrypoint_resumes_latest_readable_state_and_skips_final_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    entrypoint = PROJECT / "scripts/run_pretraining.py"
    namespace = runpy.run_path(str(entrypoint))
    checkpoint_root = tmp_path / "checkpoints"
    paths_config = tmp_path / "paths.yaml"
    paths_config.write_text(
        "project_root: " + str(tmp_path / "project") + "\n"
        "shared_data_root: " + str(tmp_path / "data") + "\n"
        "shared_model_root: " + str(tmp_path / "models") + "\n"
        "checkpoint_root: " + str(checkpoint_root) + "\n",
        encoding="utf-8",
    )
    run_id = "pilot_A0_seed-13_lr-1e-05_b-0.65_i-0.25"
    checkpoint_dir = checkpoint_root / "dev" / run_id
    checkpoint_dir.mkdir(parents=True)
    last = checkpoint_dir / "last.pt"
    latest = checkpoint_dir / "token-050.pt"
    torch.save({"training_state": {"global_step": 10}}, last)
    torch.save({"training_state": {"global_step": 50}}, latest)
    (checkpoint_dir / "token-100.pt").write_bytes(b"interrupted checkpoint")
    captured = []

    def fake_run(config):
        captured.append(config)
        return SimpleNamespace(status="complete")

    namespace["main"].__globals__["run_pretraining"] = fake_run
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(entrypoint),
            "--arm", "A0",
            "--seed", "13",
            "--learning-rate", "1e-5",
            "--stage", "pilot",
            "--paths-config", str(paths_config),
            "--resume-existing",
        ],
    )
    namespace["main"]()
    assert captured[0].resume_path == latest

    (checkpoint_dir / "final_model").mkdir()
    captured.clear()
    namespace["main"]()
    assert captured == []


def test_cpu_only_baselines_have_no_slurm_template() -> None:
    names = {path.name for path in (SLURM / "templates").glob("*.sbatch")}
    assert "downstream_adaptation.sbatch" in names
    assert "chemprop_baseline.sbatch" in names
    assert not any(
        method in name
        for name in names
        for method in ("ecfp", "rdkit", "tanimoto", "classical")
    )
    assert all("cpu" not in name for name in names)
    assert "downstream_frozen_probe.sbatch" not in names


def test_fidelity_template_accepts_supplemental_topology_controls() -> None:
    text = (SLURM / "templates/fidelity_evaluate.sbatch").read_text(encoding="utf-8")
    assert "POLYFID_SUPPLEMENTAL_CONTROLS" in text
    assert "--supplemental-controls" in text


def test_frozen_probe_is_local_and_has_no_slurm_template() -> None:
    assert not (SLURM / "templates/downstream_frozen_probe.sbatch").exists()
    readme = (SLURM / "README.md").read_text(encoding="utf-8")
    assert "polyfid downstream\nevaluate` defaults to CPU and runs locally" in readme
    assert not (SLURM / "templates/property_views.sbatch").exists()
