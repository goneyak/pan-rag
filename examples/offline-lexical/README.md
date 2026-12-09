# Offline lexical walkthrough

All inputs here are invented. Two evidence-bearing documents are present; a third golden case deliberately refers to an absent document. This is a functional demonstration, not a representative benchmark or a human-validated production dataset.

From the repository root, after installing the locked core/dev dependencies with `uv sync --locked`:

```bash
WORK=$(mktemp -d)
PY="$PWD/.venv/bin/python"
"$PY" runners/parse.py examples/offline-lexical/docs/*.md --parser markdown --out "$WORK/parsed"
"$PY" runners/query.py orchard --recipe examples/offline-lexical/recipe.json --parsed-dir "$WORK/parsed"
"$PY" runners/eval_run.py --recipe examples/offline-lexical/recipe.json --parsed-dir "$WORK/parsed" --golden examples/offline-lexical/golden.jsonl --min-status approved --pass-at 5 --out "$WORK/a.jsonl"
"$PY" runners/eval_run.py --recipe examples/offline-lexical/recipe.json --parsed-dir "$WORK/parsed" --golden examples/offline-lexical/golden.jsonl --min-status approved --pass-at 5 --out "$WORK/b.jsonl"
cmp "$WORK/a.jsonl" "$WORK/b.jsonl"
"$PY" runners/compare.py "$WORK/a.jsonl" "$WORK/b.jsonl"
echo "Results: $WORK"
```

Expected: orchard is ranked first for the query; two cases pass and the deliberately absent case is classified `not_in_index`. The two JSONL files are identical, and the verified paired comparison reports zero change. Sidecars may differ in output path and runtime evidence. The result files and their `.spec.json` sidecars form inseparable sealed pairs. Each evaluation needs a fresh output path.

The direct Python commands intentionally avoid invoking uv or optional dependency installation during execution. No dense index, embedder, reranker, generator, model download, service credentials or network is needed. The recipe includes inert placeholders for mandatory configuration fields; it is not a vector-index build recipe. The missing policy path is intentional: rewrite, filtering and decomposition are off. Do not enable them without a real policy file.

For custom lexical metadata, place a `document_metadata.json` file alongside the parsed artifacts, keyed by their filename stems; see [P09](../../knowledge/p09-corpus-independence.md). Use real source IDs and validated evidence annotations in your own golden set.
