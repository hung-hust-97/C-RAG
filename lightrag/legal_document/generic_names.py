from __future__ import annotations

import re
from typing import Any

GENERIC_LEGAL_STRUCTURE_NAME = re.compile(
    r"^(Điều\s+\d+[a-zđ]?(\s*,\s*Khoản\s+[\d\s,và-]+)?(\s*,\s*Điểm\s+[a-zđ\d\s,và-]+)?|Khoản\s+\d+[a-zđ]?|Điểm\s+[a-zđ]\d?|Viện dẫn\s+.+|\d{4}-\d{2}-\d{2})$",
    re.IGNORECASE,
)


def is_generic_legal_structure_name(name: Any) -> bool:
    """Return True if *name* matches a generic legal-structure, citation, or ISO date name."""
    if not isinstance(name, str):
        return False
    cleaned = name.strip()
    if not cleaned:
        return False
    return bool(GENERIC_LEGAL_STRUCTURE_NAME.match(cleaned))


def _edge_key_is_generic(key: Any) -> bool:
    if isinstance(key, (tuple, list)) and len(key) == 2:
        src, tgt = key
        return is_generic_legal_structure_name(src) or is_generic_legal_structure_name(
            tgt
        )
    return is_generic_legal_structure_name(key)


def _edge_dict_is_generic(edge: Any) -> bool:
    if not isinstance(edge, dict):
        return False
    src = edge.get("src_id") if "src_id" in edge else edge.get("src")
    tgt = edge.get("tgt_id") if "tgt_id" in edge else edge.get("tgt")
    return is_generic_legal_structure_name(src) or is_generic_legal_structure_name(tgt)


def drop_generic_legal_structure_items(results: list) -> tuple[list, int, int]:
    """Drop generic legal-structure entities and touching relations from extraction results.

    Returns ``(filtered_results, dropped_entities, dropped_relations)`` without mutating
    *results*, preserving container types and item order.
    """
    filtered_results: list[Any] = []
    dropped_entities = 0
    dropped_relations = 0

    for item in results:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            filtered_results.append(item)
            continue

        maybe_nodes, maybe_edges = item

        if isinstance(maybe_nodes, dict):
            new_nodes: Any = {}
            for name, node_val in maybe_nodes.items():
                if is_generic_legal_structure_name(name):
                    dropped_entities += 1
                else:
                    new_nodes[name] = node_val
        elif isinstance(maybe_nodes, list):
            new_nodes = []
            for node in maybe_nodes:
                if isinstance(node, dict) and is_generic_legal_structure_name(
                    node.get("entity_name")
                ):
                    dropped_entities += 1
                else:
                    new_nodes.append(node)
        else:
            new_nodes = maybe_nodes

        if isinstance(maybe_edges, dict):
            new_edges: Any = {}
            for edge_key, edge_val in maybe_edges.items():
                if _edge_key_is_generic(edge_key):
                    dropped_relations += 1
                else:
                    new_edges[edge_key] = edge_val
        elif isinstance(maybe_edges, list):
            new_edges = []
            for edge in maybe_edges:
                if _edge_dict_is_generic(edge):
                    dropped_relations += 1
                else:
                    new_edges.append(edge)
        else:
            new_edges = maybe_edges

        if isinstance(item, list):
            filtered_results.append([new_nodes, new_edges])
        else:
            filtered_results.append((new_nodes, new_edges))

    return filtered_results, dropped_entities, dropped_relations
