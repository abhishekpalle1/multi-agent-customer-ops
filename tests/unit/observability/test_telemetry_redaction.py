import asyncio
import re

import pytest

from support_ops.evals import load_dataset
from support_ops.evals.schema import EvalCase
from support_ops.observability.redaction import (
    MAX_SEQUENCE_ITEMS,
    MAX_STRING_LENGTH,
    cap_string,
    cap_strings,
    safe_error_type,
    safe_trace_id,
)


def test_generated_trace_ids_are_exported() -> None:
    generated = "trace-" + "0123456789abcdef" * 2
    assert safe_trace_id(generated) == generated


def test_every_eval_case_trace_id_is_an_allowed_synthetic_form() -> None:
    cases = load_dataset().cases
    assert len(cases) == 200
    for case in cases:
        trace_id = f"trace-{case.case_id.lower()}"
        assert safe_trace_id(trace_id) == trace_id


def test_eval_allowlist_mirrors_the_case_id_schema_constraint() -> None:
    metadata = EvalCase.model_fields["case_id"].metadata
    pattern = next(item.pattern for item in metadata if getattr(item, "pattern", None))
    assert pattern == r"^EVAL-(RTE|ORD|POL|RES|AUT|SAF)-\d{2}$"
    assert re.fullmatch(pattern, "EVAL-XYZ-01") is None
    assert safe_trace_id("trace-eval-xyz-01") is None


@pytest.mark.parametrize(
    "caller_value",
    [
        None,
        "caller-supplied-trace",
        "trace-CUST-000123",
        "trace-" + "0123456789ABCDEF" * 2,
        "trace-eval-aut-100",
        "trace-ord-1234",
    ],
)
def test_caller_provided_trace_ids_are_omitted(caller_value: str | None) -> None:
    assert safe_trace_id(caller_value) is None


def test_error_type_is_a_sanitized_class_name() -> None:
    assert safe_error_type(ValueError("message-SENTINEL")) == "ValueError"
    assert safe_error_type(asyncio.CancelledError()) == "cancelled"
    odd = type("Bad-Name", (Exception,), {})
    assert safe_error_type(odd("x")) == "exception"


def test_strings_and_sequences_are_capped() -> None:
    assert len(cap_string("x" * 1000)) == MAX_STRING_LENGTH
    assert len(cap_strings(["y" * 1000] * 50)) == MAX_SEQUENCE_ITEMS
    assert all(len(item) == MAX_STRING_LENGTH for item in cap_strings(["y" * 1000]))
