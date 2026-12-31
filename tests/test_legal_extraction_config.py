import asyncio

from lightrag.constants import DEFAULT_LEGAL_ENTITY_TYPES
from lightrag.legal_document import pipeline


class _Tokenizer:
    def __deepcopy__(self, memo):
        raise AssertionError("the tokenizer must be shared, not copied for every shard")


def test_legal_extraction_shares_the_tokenizer_and_leaves_the_caller_config_unchanged(
    monkeypatch,
):
    async def no_statuses(_ids):
        return {}

    monkeypatch.setattr(pipeline, "load_legal_document_statuses", no_statuses)
    monkeypatch.setattr(
        pipeline,
        "classify_chunk_extraction_mode",
        lambda _chunk: pipeline.ExtractionMode.KG_LLM,
    )
    monkeypatch.setattr(pipeline, "extract_legal_rule_kg", lambda *_: ({}, {}))
    seen = {}

    async def extract_entities(_chunks, config, *_args, **_kwargs):
        seen.update(config)
        return []

    tokenizer = _Tokenizer()
    config = {"workspace": "ws", "tokenizer": tokenizer, "addon_params": {"language": "Vietnamese"}}
    asyncio.run(
        pipeline.extract_legal_entities(
            {"c1": {"content": "x", "full_doc_id": "1"}},
            config,
            None,
            None,
            None,
            None,
            extract_entities,
            None,
        )
    )

    assert seen["tokenizer"] is tokenizer
    assert seen["addon_params"]["entity_types"] == DEFAULT_LEGAL_ENTITY_TYPES
    assert seen["addon_params"]["language"] == "Vietnamese"
    assert config["addon_params"] == {"language": "Vietnamese"}
