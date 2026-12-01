from pathlib import Path

from support_ops.evals.loader import load_dataset
from support_ops.evals.offline.runtime import OutputStep
from support_ops.evals.offline.scripts import OFFLINE_SCRIPTS
from support_ops.evals.offline.scripts import __file__ as scripts_file


def test_offline_scripts_cover_every_case() -> None:
    case_ids = {case.case_id for case in load_dataset().cases}
    assert set(OFFLINE_SCRIPTS) == case_ids


def test_every_offline_stage_has_output_step() -> None:
    for script in OFFLINE_SCRIPTS.values():
        for steps in script.stages.values():
            assert not steps or any(isinstance(step, OutputStep) for step in steps)


def test_offline_script_builders_do_not_read_eval_expectation_fields() -> None:
    source = Path(scripts_file).read_text(encoding="utf-8")
    assert "load_dataset(" not in source
    assert "support_ops.evals.schema" not in source
