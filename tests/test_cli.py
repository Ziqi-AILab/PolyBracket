from __future__ import annotations

from typer.testing import CliRunner

from polyfid.cli import app


runner = CliRunner()


def _help(*arguments: str) -> str:
    result = runner.invoke(app, [*arguments, "--help"])
    assert result.exit_code == 0, result.output
    return result.output


def test_fidelity_cli_exposes_complete_evaluation_suite() -> None:
    help_text = _help("fidelity")
    assert "evaluate" in help_text
    assert "invariance" in help_text
    assert "boundary-mlm" in help_text
    assert "retention" in help_text
    assert "property-views" in help_text
    assert "uniform-mlm" in help_text
    evaluate_help = _help("fidelity", "evaluate")
    assert "--supplemental-controls" in evaluate_help
    assert "--base-checkpoint" in evaluate_help
    property_help = _help("fidelity", "property-views")
    assert "--probe-state" in property_help
    assert "--semantic-control-rows" in property_help


def test_downstream_cli_exposes_probe_adaptation_and_baselines() -> None:
    help_text = _help("downstream")
    assert "evaluate" in help_text
    assert "select-lr" in help_text
    assert "adapt" in help_text
    assert "baseline" in help_text
    assert "external-baseline" in help_text
    assert "external-prepare" in help_text
    assert "probe-external" in help_text
    assert "--model-output" in _help("downstream", "adapt")
    assert "--method" in _help("downstream", "baseline")
    assert "--model-root" not in _help("downstream", "external-baseline")
    assert "--probe-state-dir" in _help("downstream", "evaluate")
    assert "--metrics-output" in _help("downstream", "evaluate")
    assert "default: cpu" in _help("downstream", "evaluate").casefold()
    assert "--validation-losses" in _help("downstream", "select-lr")


def test_data_cli_separates_public_rebuild_from_project_preparation() -> None:
    help_text = _help("data")
    assert "prepare" in help_text
    assert "rebuild-public" in help_text
    rebuild_help = _help("data", "rebuild-public")
    assert "--output-root" in rebuild_help
    assert "--pi1m-max-source-rows" in rebuild_help
    assert "--zinc-smoke-count" in rebuild_help


def test_token_efficiency_statistics_cli_exposes_local_analysis_options() -> None:
    help_text = _help("token-efficiency-statistics")
    assert "--manifest" in help_text
    assert "--output" in help_text
    assert "--bootstrap-resamples" in help_text
    assert "--bootstrap-chunk-size" in help_text
