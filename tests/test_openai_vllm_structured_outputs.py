import pytest

import lightrag.llm.openai as openai_mod
from lightrag.extraction_utils import should_retry_without_response_format
from lightrag.legal_document.types import LegalExtractionResult


class _FakeCompletions:
    def __init__(self, calls, finish_reason, content):
        self.calls = calls
        self.finish_reason = finish_reason
        self.content = content

    async def create(self, **kwargs):
        self.calls.append(("create", kwargs))
        message = type("M", (), {"content": self.content, "reasoning_content": ""})()
        choice = type("C", (), {"message": message, "finish_reason": self.finish_reason})()
        return type("R", (), {"choices": [choice]})()

    async def parse(self, **kwargs):
        self.calls.append(("parse", kwargs))
        return await self.create(**kwargs)


class _FakeClient:
    def __init__(self, completions):
        self.chat = type("Chat", (), {"completions": completions})()

    async def close(self):
        return None


def _install(monkeypatch, enabled, finish_reason="stop", content='{"entities":[],"relations":[]}'):
    calls = []
    completions = _FakeCompletions(calls, finish_reason, content)
    monkeypatch.setattr(openai_mod, "_VLLM_STRUCTURED_OUTPUTS", enabled)
    monkeypatch.setattr(
        openai_mod, "create_openai_async_client", lambda **_: _FakeClient(completions)
    )
    return calls


async def _complete(**kwargs):
    return await openai_mod.openai_complete_if_cache(
        "m", "prompt", extra_body={"chat_template_kwargs": {"enable_thinking": False}}, **kwargs
    )


def test_relation_schema_has_no_source_ids():
    relation_schema = LegalExtractionResult.model_json_schema()["$defs"]["LegalExtractedRelation"]
    assert "source_ids" not in relation_schema["properties"]


@pytest.mark.asyncio
async def test_pydantic_response_format_sent_as_vllm_structured_outputs(monkeypatch):
    calls = _install(monkeypatch, enabled=True)

    result = await _complete(response_format=LegalExtractionResult)

    method, kwargs = calls[0]
    assert method == "create"
    assert "response_format" not in kwargs
    structured = kwargs["extra_body"]["structured_outputs"]
    assert structured["disable_any_whitespace"] is True
    assert set(structured["json"]["required"]) == {"entities", "relations"}
    assert kwargs["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert result == '{"entities":[],"relations":[]}'


@pytest.mark.asyncio
async def test_cut_off_structured_output_triggers_delimiter_fallback(monkeypatch):
    _install(monkeypatch, enabled=True, finish_reason="length", content='{"entities":[')

    with pytest.raises(openai_mod.StructuredOutputLengthError) as exc_info:
        await _complete(response_format=LegalExtractionResult)

    assert should_retry_without_response_format(exc_info.value)


@pytest.mark.asyncio
async def test_disabled_flag_keeps_parse_path(monkeypatch):
    calls = _install(monkeypatch, enabled=False)

    await _complete(response_format=LegalExtractionResult)

    method, kwargs = calls[0]
    assert method == "parse"
    assert kwargs["response_format"] is LegalExtractionResult
    assert "structured_outputs" not in kwargs["extra_body"]
