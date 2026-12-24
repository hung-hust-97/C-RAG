from __future__ import annotations

import re
import unicodedata
from typing import Any

LEGAL_DOC_TYPES = (
    "Bộ luật",
    "Luật",
    "Pháp lệnh",
    "Nghị định",
    "Thông tư liên tịch",
    "Thông tư",
    "Quyết định",
    "Nghị quyết",
    "Chỉ thị",
)

_DOC_TYPE_BY_KEY = {doc_type.casefold(): doc_type for doc_type in LEGAL_DOC_TYPES}

# The whole name must be "<type> [số] <number>/<symbol>": a longer name such as
# "Nghị định 01/2020/NĐ-CP của Chính phủ" may say more than the document itself.
_DOCUMENT_NAME_RE = re.compile(
    r"^(?P<doctype>"
    + "|".join(re.escape(doc_type) for doc_type in LEGAL_DOC_TYPES)
    + r")\s+(?:số\s*:?\s*)?(?P<code>\d{1,5}/[\w\-/&.]+)$",
    re.IGNORECASE,
)


def canonical_legal_document_name(name: Any) -> Any:
    """Return one spelling for a numbered legal document; any other name is unchanged.

    "Thông Tư Số 52/2016/tt-btc" and "thông tư 52/2016/TT-BTC" are the same document.
    """
    if not isinstance(name, str):
        return name
    match = _DOCUMENT_NAME_RE.match(
        re.sub(r"\s+", " ", unicodedata.normalize("NFC", name)).strip()
    )
    if not match:
        return name
    doc_type = _DOC_TYPE_BY_KEY[match.group("doctype").casefold()]
    return f"{doc_type} {match.group('code').upper()}"


def _rename(item: Any, *fields: str) -> Any:
    if not isinstance(item, dict):
        return item
    changes = {
        field: canonical_legal_document_name(item[field])
        for field in fields
        if field in item
    }
    return {**item, **changes}


def canonicalize_legal_document_names(results: list) -> list:
    """Rename numbered legal documents in extraction results to their one spelling.

    Entities that become the same name are joined, and relations that would then link a
    document to itself are dropped. *results* is not mutated.
    """
    renamed: list[Any] = []
    for item in results:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            renamed.append(item)
            continue
        nodes, edges = item

        if isinstance(nodes, dict):
            new_nodes: Any = {}
            for name, values in nodes.items():
                new_nodes.setdefault(canonical_legal_document_name(name), []).extend(
                    _rename(value, "entity_name") for value in values
                )
        elif isinstance(nodes, list):
            new_nodes = [_rename(node, "entity_name") for node in nodes]
        else:
            new_nodes = nodes

        if isinstance(edges, dict):
            new_edges: Any = {}
            for (src, tgt), values in edges.items():
                key = (
                    canonical_legal_document_name(src),
                    canonical_legal_document_name(tgt),
                )
                if key[0] != key[1]:
                    new_edges.setdefault(key, []).extend(
                        _rename(value, "src_id", "tgt_id") for value in values
                    )
        elif isinstance(edges, list):
            new_edges = [
                edge
                for edge in (_rename(edge, "src_id", "tgt_id") for edge in edges)
                if not isinstance(edge, dict)
                or edge.get("src_id") is None
                or edge.get("src_id") != edge.get("tgt_id")
            ]
        else:
            new_edges = edges

        renamed.append(type(item)((new_nodes, new_edges)))
    return renamed
