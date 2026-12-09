"""Execution support contract (P10). Structural support is not model availability.

Historical recipe resolution is intentionally separate from runtime support checks.
"""
from rag.indexes.population import LEXICAL_POPULATION

QUERY_RUNNERS = frozenset({"query", "eval", "answer", "pipe_check", "diag", "exp"})
SPARSE_RUNNERS = frozenset({"eval", "exp"})  # exp delegates retrieval to eval
LEXICAL_RUNNERS = frozenset({"query", "eval"})


def validate_execution(resolved, runner):
    sp = resolved.pipeline
    if resolved.population_policy == LEXICAL_POPULATION:
        if runner not in LEXICAL_RUNNERS:
            raise ValueError(f"lexical population is not supported by {runner}")
        return
    if runner in QUERY_RUNNERS and sp.needs_sparse_query() and runner not in SPARSE_RUNNERS:
        raise ValueError(f"{runner}: learned sparse is not wired; use eval")
    if runner == "answer" and resolved.generation is None:
        raise ValueError("answer requires a generation block")
    if runner not in QUERY_RUNNERS | {"embed"}:
        return
    # Vector artifacts always contain dense rows. ColBERT token vectors are not persisted.
    reps = resolved.embedding.representations
    if len(set(reps)) != len(reps) or "dense" not in reps or set(reps) - {"dense", "sparse"}:
        raise ValueError("index representations must be dense or dense+sparse")
    if "sparse" in reps and not sp.embed_model.startswith("flag:"):
        raise ValueError("learned sparse artifacts require flag: embedder")
    if runner in QUERY_RUNNERS and sp.needs_sparse_query() and "sparse" not in reps:
        raise ValueError("learned sparse retrieval requires a declared sparse artifact")
    norm = resolved.embedding.normalization
    if norm not in ("model_native", "none"):
        raise ValueError(f"unsupported normalization: {norm}")
    if norm == "none" and (sp.embed_model.startswith("flag:") or "/" not in sp.embed_model):
        raise ValueError("normalization=none is only wired for sentence-transformers")
    if resolved.index.metric not in ("cosine", "dot", "l2"):
        raise ValueError(f"unsupported index metric: {resolved.index.metric}")
