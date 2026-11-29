from support_ops.observability.attributes import (
    Attr,
    ResourceAttr,
    SpanName,
    agent_span_name,
    llm_span_name,
    tool_span_name,
)

# Fragments that would indicate content, identifiers, money or secrets in a key name.
_FORBIDDEN_KEY_FRAGMENTS = (
    "call_id",
    "customer_id",
    "order_id",
    "item_id",
    "case_ref",
    "action_id",
    "approval_id",
    "amount",
    "idempotency",
    "provider_reference",
    "message",
    "prompt_text",
    "content",
    "query",
    "instruction",
    "response",
    "arguments",
    "raw_arg",
    "result_metadata",
    "url",
    "header",
    "api_key",
    "stack",
)


def test_attribute_keys_are_unique_and_privacy_safe() -> None:
    keys = [member.value for member in Attr] + [member.value for member in ResourceAttr]
    assert len(keys) == len(set(keys))
    for key in keys:
        assert not any(fragment in key for fragment in _FORBIDDEN_KEY_FRAGMENTS), key


def test_tool_call_id_is_not_an_exported_key() -> None:
    assert "support.tool.call_id" not in {member.value for member in Attr}


def test_span_names_are_closed_forms() -> None:
    assert agent_span_name("triage") == "agent.triage"
    assert llm_span_name("order") == "llm.order"
    assert tool_span_name("search_policy") == "tool.search_policy"
    assert tool_span_name(None) == "tool.unknown"
    assert {name.value for name in SpanName} >= {"customer_operation", "provider.call"}
