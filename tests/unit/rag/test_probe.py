"""Classification of the live embedding-contract probe (pure; no network)."""

import math

from support_ops.rag.probe import DimensionProbe, ProbeCall, ProbeReport


def _call(
    count: int, indices: tuple[object, ...], dimension: int = 4, inputs: int = 2
) -> ProbeCall:
    return ProbeCall(dimension, inputs, count, indices, (dimension,) * count, (1.0,) * count, None)


def _single(index: object = None) -> ProbeCall:
    return _call(1, (index,), inputs=1)


def _probe(listed: ProbeCall, cosines: tuple[float, ...] = (1.0, 1.0)) -> DimensionProbe:
    return DimensionProbe(4, (_single(), _single()), listed, cosines)


def test_observed_omitted_zero_indexes_satisfy_the_contract() -> None:
    probe = _probe(_call(2, (None, 1)))
    report = ProbeReport("m", _single(), (probe,))

    assert probe.list_behaviour == "one_per_input"
    assert probe.indices_supported
    assert probe.listed.omitted_zero_index
    assert probe.listed.normalized_indices == (0, 1)
    assert probe.dimension_honoured
    assert probe.normalized
    assert report.contract_holds


def test_explicit_indexes_also_satisfy_the_contract() -> None:
    probe = DimensionProbe(4, (_single(0), _single(0)), _call(2, (0, 1)), (1.0, 1.0))

    assert ProbeReport("m", _single(0), (probe,)).contract_holds


def test_invalid_indexes_aggregation_and_mismatches_break_the_contract() -> None:
    assert _probe(_call(2, (None, None))).list_behaviour == "invalid_indices"
    assert _probe(_call(2, (None, 0))).list_behaviour == "invalid_indices"
    assert _probe(_call(1, (None,))).list_behaviour == "aggregated"
    assert _probe(_call(2, (0, 1)), (1.0, 0.5)).list_behaviour == "unexpected"
    assert _probe(_call(2, (0, 1)), (1.0, math.nan)).list_behaviour == "unexpected"
    bad_single = DimensionProbe(4, (_single(None), _single(3)), _call(2, (None, 1)), (1.0, 1.0))
    assert not bad_single.indices_supported
    assert not ProbeReport("m", _single(), (bad_single,)).contract_holds
    wrong_dimension = DimensionProbe(768, (_single(), _single()), _call(2, (None, 1)), (1.0, 1.0))
    assert not wrong_dimension.dimension_honoured
    report = ProbeReport("m", _single(), (_probe(_call(2, (None, None))),))
    assert not report.contract_holds
