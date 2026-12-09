import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from app.utils.summarization import should_summarize, build_summary_prompt, summarize_messages, SUMMARY_THRESHOLD

def test_should_summarize_short_conversation():
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    assert should_summarize(messages, threshold=10) is False

def test_should_summarize_long_conversation():
    messages = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"} for i in range(12)]
    assert should_summarize(messages, threshold=10) is True

def test_should_summarize_exactly_at_threshold():
    messages = [{"role": "user", "content": "x"} for _ in range(SUMMARY_THRESHOLD)]
    assert should_summarize(messages) is False

def test_should_summarize_one_over_threshold():
    messages = [{"role": "user", "content": "x"} for _ in range(SUMMARY_THRESHOLD + 1)]
    assert should_summarize(messages) is True

def test_build_summary_prompt_no_existing_summary():
    messages = [{"role": "user", "content": "analyse well A"}, {"role": "assistant", "content": "Sure."}]
    prompt = build_summary_prompt(messages, existing_summary="")
    assert "analyse well A" in prompt
    assert "summary" in prompt.lower()
    assert "Previous summary" not in prompt

def test_build_summary_prompt_with_existing_summary():
    messages = [{"role": "user", "content": "now compare well B"}]
    prompt = build_summary_prompt(messages, existing_summary="User asked about well A.")
    assert "well A" in prompt
    assert "well B" in prompt
    assert "Previous summary" in prompt

def test_build_summary_prompt_truncates_long_content():
    long_msg = [{"role": "user", "content": "x" * 1000}]
    prompt = build_summary_prompt(long_msg, existing_summary="")
    # content is truncated at 500 chars
    assert "x" * 501 not in prompt

@pytest.mark.asyncio
async def test_summarize_messages_below_threshold():
    messages = [{"role": "user", "content": f"msg {i}"} for i in range(5)]
    summary, result = await summarize_messages(messages, existing_summary="old summary")
    assert summary == "old summary"
    assert result == messages  # unchanged

@pytest.mark.asyncio
async def test_summarize_messages_above_threshold():
    messages = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"} for i in range(12)]

    mock_response = MagicMock()
    mock_response.choices[0].message.content = "This is a generated summary."

    with patch("app.utils.summarization.AsyncOpenAI") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
        mock_client_cls.return_value = mock_client

        new_summary, trimmed = await summarize_messages(messages, existing_summary="")

    assert new_summary == "This is a generated summary."
    assert trimmed[0]["role"] == "system"
    assert "This is a generated summary." in trimmed[0]["content"]
    # recent 4 messages are kept
    assert len(trimmed) == 5  # 1 system + 4 recent
