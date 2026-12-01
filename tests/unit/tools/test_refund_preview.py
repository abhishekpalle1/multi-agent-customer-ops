from datetime import UTC, datetime
from decimal import Decimal

from support_ops.domain.enums import Currency, OrderStatus, RequestReason
from support_ops.domain.models import OrderFacts, OrderLineFacts, RefundSelection
from support_ops.domain.refund_preview import RefundPreviewInput, preview_refund

AT = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)


def d(value: str) -> Decimal:
    return Decimal(value)


def build_line(
    *, refunded_quantity: int = 0, refunded_amount: Decimal = Decimal("0.00")
) -> OrderLineFacts:
    return OrderLineFacts(
        order_item_id="ITEM-1",
        product_id="SKU-1",
        quantity=1,
        unit_price=d("100.00"),
        discount_amount=d("0.00"),
        tax_amount=d("0.00"),
        refunded_quantity=refunded_quantity,
        refunded_amount=refunded_amount,
        returnable=True,
    )


def build_order(
    line: OrderLineFacts,
    *,
    shipping_amount: Decimal = Decimal("0.00"),
    shipping_refunded_amount: Decimal = Decimal("0.00"),
) -> OrderFacts:
    return OrderFacts(
        order_id="ORD-UNIT-1",
        customer_id="CUST-10",
        currency=Currency.USD,
        status=OrderStatus.DELIVERED,
        placed_at=AT,
        shipped_at=AT,
        delivered_at=AT,
        shipping_amount=shipping_amount,
        shipping_refunded_amount=shipping_refunded_amount,
        lines=(line,),
    )


def test_preview_refund_damaged_includes_shipping() -> None:
    line = build_line()
    line = line.model_copy(update={"tax_amount": d("10.00"), "discount_amount": d("5.00")})
    order_facts = build_order(line, shipping_amount=d("8.00"))
    result = preview_refund(
        RefundPreviewInput(
            order=order_facts,
            reason=RequestReason.DAMAGED_ITEM,
            items=(RefundSelection(order_item_id="ITEM-1", quantity=1),),
            evaluated_at=AT,
        )
    )
    assert result.policy_eligible
    assert result.shipping_included
    assert result.calculation is not None
    assert result.calculation.total_refund_amount == d("113.00")


def test_preview_refund_change_of_mind_excludes_shipping() -> None:
    order_facts = build_order(build_line(), shipping_amount=d("7.00"))
    result = preview_refund(
        RefundPreviewInput(
            order=order_facts,
            reason=RequestReason.CHANGE_OF_MIND,
            items=(RefundSelection(order_item_id="ITEM-1", quantity=1),),
            evaluated_at=AT,
        )
    )
    assert result.policy_eligible
    assert not result.shipping_included
    assert result.calculation is not None
    assert result.calculation.shipping_refund_amount == d("0.00")
    assert result.calculation.total_refund_amount == d("100.00")


def test_preview_refund_ineligible_returns_no_calculation() -> None:
    order_facts = build_order(build_line(refunded_quantity=1, refunded_amount=d("100.00")))
    result = preview_refund(
        RefundPreviewInput(
            order=order_facts,
            reason=RequestReason.DAMAGED_ITEM,
            items=(RefundSelection(order_item_id="ITEM-1", quantity=1),),
            evaluated_at=AT,
        )
    )
    assert not result.policy_eligible
    assert result.calculation is None
