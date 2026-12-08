"""Candidate membership for vector-backed retrieval comparisons."""
from __future__ import annotations

import hashlib
import json

POPULATION_POLICY = "indexed-candidates-v1"


def indexed_chunks(meta, reconstructed):
    """Use artifact row order and retain the original map for diagnostics."""
    ids = [m.chunk_id for m in meta]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate indexed chunk IDs")
    missing = set(ids) - reconstructed.keys()
    if missing:
        raise ValueError(f"Indexed chunk IDs missing from reconstructed map: {len(missing)}")
    return {cid: reconstructed[cid] for cid in ids}


def population_record(indexed, reconstructed):
    """Membership digest only; content and snapshot identity are separate."""
    ids = sorted(indexed)
    digest = hashlib.sha256(json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
    return {"policy": POPULATION_POLICY, "candidate_count": len(ids),
            "reconstructed_count": len(reconstructed),
            "not_indexed_count": len(set(reconstructed) - set(indexed)),
            "candidate_ids_sha256": digest}
