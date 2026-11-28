from __future__ import annotations

import pytest

from inference_benchmark.errors import RemoteStreamError, SSEError
from inference_benchmark.sse import (
    SSEParser,
    is_done_event,
    parse_nonstream_payload,
    parse_stream_data,
)


def test_sse_parser_basic_and_flush() -> None:
    parser = SSEParser()
    assert parser.feed_line("event: message") == []
    assert parser.feed_line('data: {"a": 1}') == []
    events = parser.feed_line("")
    assert len(events) == 1
    assert events[0].data == '{"a": 1}'
    assert events[0].event == "message"
    assert parser.feed_line("data: unfinished") == []
    flushed = parser.flush()
    assert flushed[0].data == "unfinished"


def test_sse_parser_multiline_data_and_comments() -> None:
    parser = SSEParser()
    parser.feed_line(": keepalive")
    parser.feed_line("data: first")
    parser.feed_line("data: second")
    events = parser.feed_line("")
    assert events[0].data == "first\nsecond"
    assert parser.flush() == []


def test_sse_parser_crlf_and_space_handling() -> None:
    parser = SSEParser()
    parser.feed_line("data:no-space\r\n")
    events = parser.feed_line("\r\n")
    assert events[0].data == "no-space"


def test_is_done() -> None:
    assert is_done_event("[DONE]")
    assert is_done_event(" [DONE] ")
    assert not is_done_event('{"choices":[]}')


def test_parse_stream_content_role_finish_usage() -> None:
    chunk = parse_stream_data(
        '{"id":"chatcmpl-1","model":"m","choices":[{"index":0,'
        '"delta":{"role":"assistant","content":"hello"},"finish_reason":null}]}'
    )
    assert chunk is not None
    assert chunk.content == "hello"
    assert chunk.role == "assistant"
    assert chunk.response_id == "chatcmpl-1"
    assert chunk.model == "m"
    assert chunk.usage is None


def test_parse_stream_usage_only_chunk() -> None:
    chunk = parse_stream_data(
        '{"id":"x","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":20,'
        '"total_tokens":30}}'
    )
    assert chunk is not None
    assert chunk.content is None
    assert chunk.usage is not None
    assert chunk.usage.completion_tokens == 20


def test_parse_stream_keepalive_returns_none() -> None:
    assert parse_stream_data('{"id":"x","choices":[]}') is None


def test_parse_stream_malformed_json() -> None:
    with pytest.raises(SSEError, match="malformed"):
        parse_stream_data("{not-json}")


def test_parse_stream_non_object() -> None:
    with pytest.raises(SSEError, match="object"):
        parse_stream_data("[]")


def test_parse_stream_error_envelope() -> None:
    with pytest.raises(RemoteStreamError, match="rate limited"):
        parse_stream_data('{"error":{"message":"rate limited","code":"429"}}')


def test_parse_stream_choices_not_list() -> None:
    with pytest.raises(SSEError, match="choices"):
        parse_stream_data('{"choices":{}}')


def test_parse_stream_legacy_text() -> None:
    chunk = parse_stream_data('{"choices":[{"text":"legacy","finish_reason":"stop"}]}')
    assert chunk is not None
    assert chunk.content == "legacy"
    assert chunk.finish_reason == "stop"


def test_parse_nonstream_response() -> None:
    parsed = parse_nonstream_payload(
        {
            "id": "chatcmpl-2",
            "model": "m",
            "choices": [
                {
                    "message": {"role": "assistant", "content": "answer"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
        }
    )
    assert parsed.content == "answer"
    assert parsed.finish_reason == "stop"
    assert parsed.response_id == "chatcmpl-2"
    assert parsed.usage.completion_tokens == 4


def test_parse_nonstream_legacy_text() -> None:
    parsed = parse_nonstream_payload({"choices": [{"text": "legacy"}]})
    assert parsed.content == "legacy"


def test_parse_nonstream_error_object() -> None:
    with pytest.raises(RemoteStreamError, match="bad"):
        parse_nonstream_payload({"error": {"message": "bad"}})


def test_parse_nonstream_no_choices() -> None:
    with pytest.raises(SSEError, match="choices"):
        parse_nonstream_payload({"choices": []})
