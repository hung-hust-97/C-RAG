from __future__ import annotations

from types import SimpleNamespace

from lightrag.pipeline.stages.chunking import _compute_chunk_id
from lightrag.utils import compute_mdhash_id

WS = "173e23f9-4811-47ef-bd86-14823d2fa0c2"
OLD_DOC = "7d8f5744-c7fb-4683-9085-2e7fca5e3b07"
NEW_DOC = "ad37e611-3a75-4292-95df-3848a9915a21"
TEXT = "[02:06] speaker 1: the same words in both uploads"


def _event(doc_id, generation_id=None, storage_workspace_id=None):
    return SimpleNamespace(
        workspace_id=WS,
        doc_id=doc_id,
        generation_id=generation_id,
        storage_workspace_id=storage_workspace_id,
    )


def test_same_text_in_two_general_documents_gets_two_ids():
    old = _compute_chunk_id(TEXT, _event(OLD_DOC), is_legal=False)
    new = _compute_chunk_id(TEXT, _event(NEW_DOC), is_legal=False)

    assert old != new
    assert old.startswith("chunk-") and new.startswith("chunk-")


def test_general_chunk_id_is_stable_when_the_document_is_chunked_again():
    first = _compute_chunk_id(TEXT, _event(NEW_DOC), is_legal=False)

    assert _compute_chunk_id(TEXT, _event(NEW_DOC), is_legal=False) == first
    assert _compute_chunk_id(TEXT + "!", _event(NEW_DOC), is_legal=False) != first


def test_legal_chunk_id_still_depends_on_content_only():
    expected = compute_mdhash_id(TEXT, prefix="chunk-", workspace=WS)

    assert _compute_chunk_id(TEXT, _event("legal-1"), is_legal=True) == expected
    assert _compute_chunk_id(TEXT, _event("legal-2"), is_legal=True) == expected


def test_generation_uses_its_storage_workspace():
    storage = "4c9290e9-4440-48ae-860d-5c0c204fda76"
    event = _event("legal-1", generation_id="g1", storage_workspace_id=storage)

    assert _compute_chunk_id(TEXT, event, is_legal=True) == compute_mdhash_id(
        TEXT, prefix="chunk-", workspace=storage
    )
