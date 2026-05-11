"""Regression tests for empty text content blocks in the streaming aggregator.

When an upstream stream emits a ``content_block_start`` event whose
``content_block`` payload omits the ``text`` field (observed on Bedrock for
empty-text preambles that precede ``tool_use`` blocks), the aggregator was
producing ``(Beta)TextBlock`` instances with ``text=None`` — violating the
schemas' own declaration of ``text: str``. Consumers re-validating the
aggregated message then failed with pydantic ``string_type`` errors.

These tests drive ``accumulate_event`` with synthetic events and assert that
the resulting block has ``text == ""`` (the implicit contract for an empty
text block).
"""

from __future__ import annotations

import httpx

from anthropic.types import (
    Usage,
    Message,
    TextBlock,
    RawContentBlockStartEvent,
)
from anthropic.types.beta import (
    BetaUsage,
    BetaTextBlock,
    BetaRawContentBlockStartEvent,
)
from anthropic.types.parsed_message import ParsedMessage
from anthropic.lib.streaming._messages import accumulate_event as accumulate_event_standard
from anthropic.lib.streaming._beta_messages import accumulate_event as accumulate_event_beta
from anthropic.types.beta.parsed_beta_message import ParsedBetaMessage


def _empty_beta_snapshot() -> ParsedBetaMessage[None]:
    return ParsedBetaMessage(
        id="msg_123",
        type="message",
        role="assistant",
        content=[],
        model="claude-opus-4-7",
        stop_reason=None,
        stop_sequence=None,
        usage=BetaUsage(input_tokens=1, output_tokens=1),
    )


def _empty_standard_snapshot() -> ParsedMessage[None]:
    return ParsedMessage(
        id="msg_123",
        type="message",
        role="assistant",
        content=[],
        model="claude-opus-4-7",
        stop_reason=None,
        stop_sequence=None,
        usage=Usage(input_tokens=1, output_tokens=1),
    )


class TestEmptyTextBlockBeta:
    def test_content_block_start_without_text_field_yields_empty_string(self) -> None:
        # Build a BetaTextBlock without setting `text`. This mirrors the
        # upstream payload where `content_block_start` omits the key entirely.
        block_without_text = BetaTextBlock.model_construct(type="text")
        event = BetaRawContentBlockStartEvent.model_construct(
            type="content_block_start",
            index=0,
            content_block=block_without_text,
        )

        snapshot = accumulate_event_beta(
            event=event,
            current_snapshot=_empty_beta_snapshot(),
            request_headers=httpx.Headers(),
        )

        assert len(snapshot.content) == 1
        content = snapshot.content[0]
        assert content.type == "text"
        assert content.text == ""

    def test_content_block_start_with_explicit_null_text_yields_empty_string(self) -> None:
        # Variant: the key is present but the value is null. The aggregator
        # should still produce a well-formed block.
        event = BetaRawContentBlockStartEvent.model_construct(
            type="content_block_start",
            index=0,
            content_block=BetaTextBlock.model_construct(type="text", text=None),  # type: ignore[arg-type]
        )

        snapshot = accumulate_event_beta(
            event=event,
            current_snapshot=_empty_beta_snapshot(),
            request_headers=httpx.Headers(),
        )

        content = snapshot.content[0]
        assert content.type == "text"
        assert content.text == ""

    def test_non_empty_text_deltas_still_accumulate(self) -> None:
        # Guard against the fix breaking the happy path: a normal text block
        # with deltas should still produce the concatenated string.
        from anthropic.types.beta import BetaTextDelta, BetaRawContentBlockDeltaEvent

        snapshot = accumulate_event_beta(
            event=BetaRawContentBlockStartEvent.model_construct(
                type="content_block_start",
                index=0,
                content_block=BetaTextBlock.model_construct(type="text", text=""),
            ),
            current_snapshot=_empty_beta_snapshot(),
            request_headers=httpx.Headers(),
        )
        snapshot = accumulate_event_beta(
            event=BetaRawContentBlockDeltaEvent(
                type="content_block_delta",
                index=0,
                delta=BetaTextDelta(type="text_delta", text="hello "),
            ),
            current_snapshot=snapshot,
            request_headers=httpx.Headers(),
        )
        snapshot = accumulate_event_beta(
            event=BetaRawContentBlockDeltaEvent(
                type="content_block_delta",
                index=0,
                delta=BetaTextDelta(type="text_delta", text="world"),
            ),
            current_snapshot=snapshot,
            request_headers=httpx.Headers(),
        )

        content = snapshot.content[0]
        assert content.type == "text"
        assert content.text == "hello world"


class TestEmptyTextBlockStandard:
    def test_content_block_start_without_text_field_yields_empty_string(self) -> None:
        block_without_text = TextBlock.model_construct(type="text")
        event = RawContentBlockStartEvent.model_construct(
            type="content_block_start",
            index=0,
            content_block=block_without_text,
        )

        snapshot = accumulate_event_standard(
            event=event,
            current_snapshot=_empty_standard_snapshot(),
        )

        assert len(snapshot.content) == 1
        content = snapshot.content[0]
        assert content.type == "text"
        assert content.text == ""

    def test_aggregated_message_revalidates(self) -> None:
        # The original bug surfaced when consumers re-validated the final
        # aggregated message through pydantic. With `text=None`, this raises
        # a `string_type` error. After the fix it should round-trip cleanly.
        event = RawContentBlockStartEvent.model_construct(
            type="content_block_start",
            index=0,
            content_block=TextBlock.model_construct(type="text"),
        )
        snapshot = accumulate_event_standard(
            event=event,
            current_snapshot=_empty_standard_snapshot(),
        )

        # Round-trip through the (non-parsed) Message schema to confirm the
        # block satisfies `text: str`.
        Message.model_validate(snapshot.model_dump())
