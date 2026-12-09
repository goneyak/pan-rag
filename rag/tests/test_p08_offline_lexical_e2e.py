"""P08: real parsed-artifact → chunk → BM25 → evaluator CLI entry points.

Synthetic sources only; model, dense leaf, vector loader and network are tripwires.
"""
from __future__ import annotations

import hashlib
import json
import socket
import sys

import pytest

from rag.indexes.population import LEXICAL_POPULATION, POPULATION_POLICY
from rag.parsers.markdown import MarkdownParser
from rag.paths import PROJECT_ROOT
from rag.pipeline.resolved import RecipeResolutionError, load_recipe, resolve
from rag.schema.document import RawDocument


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "runners"))
    import _corpus
    import eval_run
    import wiring
    import query
    import urllib.request

    parsed = tmp_path / "parsed"
    parsed.mkdir()
    monkeypatch.setattr(_corpus, "PARSED_DIR", parsed)
    monkeypatch.setattr(eval_run, "ROOT", tmp_path)
    monkeypatch.setattr(query, "ROOT", tmp_path)
    monkeypatch.setattr(wiring, "ROOT", tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected model, dense artifact, or network access")

    for module, attr in ((wiring, "build_embedder"), (eval_run, "build_embedder"),
                         (query, "build_embedder"), (wiring, "_dense"),
                         (eval_run, "load_index"), (eval_run, "read_artifact"),
                         (urllib.request, "urlopen"), (socket, "create_connection"),
                         (socket.socket, "connect")):
        monkeypatch.setattr(module, attr, forbidden)

    sources = {"orchard": "The moonpear orchard uses violet irrigation channels.",
               "observatory": "The skyglass observatory records turquoise star patterns."}
    for cid, text in sources.items():
        source = tmp_path / f"{cid}.md"
        source.write_text(f"# Field notes\n\n{text}\n", encoding="utf-8")
        doc = RawDocument(document_id=cid, source_path=str(source),
                          source_filename_raw=source.name,
                          content_hash="sha256:" + hashlib.sha256(source.read_bytes()).hexdigest(),
                          mime_type="text/markdown")
        art = MarkdownParser().parse(doc, source)
        (parsed / f"{cid}.parsed.json").write_text(art.model_dump_json(), encoding="utf-8")

    recipe = load_recipe("mgmt-slides-v1")[0]
    recipe = {"recipe_id": "synthetic-lexical", "index_run": "no-vector-index",
              **{k: recipe[k] for k in ("config", "chunking", "embedding", "index")}}
    recipe["config"].update(retriever="bm25", reranker="none", mmr=False,
                            rewrite=False, filter_mode="off", decompose=False,
                            dedup="off", top_k=3, embed_model="unavailable-model-must-not-load")
    recipe["population_policy"] = LEXICAL_POPULATION
    recipe_path = tmp_path / "recipe.json"
    recipe_path.write_text(json.dumps(recipe), encoding="utf-8")

    cases = []
    for cid, text in sources.items():
        cases.append({"case_id": cid, "query": cid, "type": "span", "answerable": True,
                      "split": "dev", "status": "approved",
                      "verification": {"against_original": True, "verified_by": "synthetic fixture"},
                      "gold_evidence": [{"evidence_id": "e", "source_document_id": cid,
                                        "locator": {"unit": "block", "external_ref": "block:1"},
                                        "modality": "text", "evidence_text": text,
                                        "match_policy": "span"}]})
    cases.append({"case_id": "missing", "query": "unknown unobtainium", "type": "span",
                  "answerable": True, "split": "dev", "status": "approved",
                  "verification": {"against_original": True, "verified_by": "synthetic fixture"},
                  "gold_evidence": [{"evidence_id": "e", "source_document_id": "absent",
                                    "locator": {"unit": "block", "external_ref": "block:1"},
                                    "modality": "text", "evidence_text": "unknown unobtainium",
                                    "match_policy": "span"}]})
    gold = tmp_path / "gold.jsonl"
    gold.write_text("".join(json.dumps(c)+"\n" for c in cases), encoding="utf-8")
    return recipe_path, gold, query, eval_run


def test_cli_query_and_eval_without_vectors_or_models(corpus, tmp_path, monkeypatch, capsys):
    recipe, gold, query, eval_run = corpus
    monkeypatch.setattr(sys, "argv", ["query.py", "moonpear", "--recipe", str(recipe)])
    query.main()
    output = capsys.readouterr().out
    assert "#1" in output and "moonpear orchard" in output
    assert LEXICAL_POPULATION in output
    assert not (tmp_path / "index").exists()

    out = tmp_path / "result.jsonl"
    monkeypatch.setattr(sys, "argv", ["eval_run.py", "--recipe", str(recipe),
                                     "--golden", str(gold), "--min-status", "approved",
                                     "--out", str(out)])
    eval_run.main()
    rows = {r["case_id"]: r for r in map(json.loads, out.read_text().splitlines())}
    assert rows["orchard"]["status"] == rows["observatory"]["status"] == "pass"
    assert rows["orchard"]["first_relevant_rank"] == rows["observatory"]["first_relevant_rank"] == 1
    assert rows["missing"]["failure_stage"] == "not_in_index"
    assert all(r["population_policy"] == LEXICAL_POPULATION for r in rows.values())
    side = json.loads((tmp_path / "result.jsonl.spec.json").read_text())
    population = side["_candidate_population"]
    assert population["candidate_count"] >= 2
    assert population["policy"] == side["_resolved"]["population_policy"] == LEXICAL_POPULATION
    assert all(r["candidate_ids_sha256"] == population["candidate_ids_sha256"] for r in rows.values())
    assert side["_metrics"]["population"]["not_in_index"] == 1
    assert side["_metrics"]["scorable"]["mrr"] == 1.0
    assert not (tmp_path / "index").exists()


def test_population_mode_is_identity_not_silent_fallback(corpus):
    recipe, _, _, _ = corpus
    lexical = resolve(recipe)
    indexed = resolve(recipe, overrides={"population_policy": POPULATION_POLICY})
    assert lexical.build_hash == indexed.build_hash
    assert lexical.resolved_hash != indexed.resolved_hash
    assert lexical.retrieval_hash != indexed.retrieval_hash


@pytest.mark.parametrize("override", [{"retriever": "dense"}, {"retriever": "hybrid"},
                                      {"reranker": "model"}, {"mmr": True},
                                      {"population_policy": "typo"}])
def test_incompatible_lexical_settings_fail(corpus, override):
    recipe, _, _, _ = corpus
    with pytest.raises(RecipeResolutionError):
        resolve(recipe, overrides=override)


@pytest.mark.parametrize("mode", ["answer", "embed", "exp", "guard", "diag", "pipe_check"])
def test_unsupported_lexical_runners_fail_explicitly(corpus, mode):
    recipe, _, _, _ = corpus
    with pytest.raises(RecipeResolutionError, match="not supported"):
        resolve(recipe).pipeline_for(mode)


def test_no_implicit_fallback_when_index_is_requested(corpus):
    recipe, _, _, eval_run = corpus
    indexed = resolve(recipe, overrides={"population_policy": POPULATION_POLICY})
    with pytest.raises(pytest.fail.Exception, match="unexpected model"):
        eval_run.load_retrieval_population(["orchard"], indexed)


def test_duplicate_document_request_fails(corpus):
    recipe, _, _, eval_run = corpus
    with pytest.raises(RuntimeError, match="unique"):
        eval_run.load_retrieval_population(["orchard", "orchard"], resolve(recipe))



def test_repeat_offline_eval_sealed_identity(corpus, tmp_path, monkeypatch):
    from rag.contract.run_evidence import read_evaluation, require_comparable
    recipe, gold, _, evaluation = corpus
    def execute(path):
        monkeypatch.setattr(sys, "argv", ["eval_run.py", "--recipe", str(recipe),
                            "--golden", str(gold), "--min-status", "approved", "--out", str(path)])
        evaluation.main()
        return read_evaluation(path)
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    ra, sa = execute(a)
    rb, sb = execute(b)
    assert a.read_bytes() == b.read_bytes() and ra == rb
    require_comparable(sa, sb, same_recipe=True)
    before = (a.read_bytes(), (tmp_path / "a.jsonl.spec.json").read_bytes())
    with pytest.raises(FileExistsError, match="no append"):
        execute(a)
    assert before == (a.read_bytes(), (tmp_path / "a.jsonl.spec.json").read_bytes())
    records = [json.loads(line) for line in gold.read_text().splitlines()]
    records[0]["query"] += " changed"
    gold.write_text("".join(json.dumps(row)+"\n" for row in records))
    _, changed = execute(tmp_path / "c.jsonl")
    with pytest.raises(ValueError, match="golden_sha256"):
        require_comparable(sa, changed)
