"""P09: independent synthetic corpora, locators and arbitrary policy axes."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from rag.indexes.population import LEXICAL_POPULATION
from rag.parsers.html import HtmlParser
from rag.parsers.markdown import MarkdownParser
from rag.paths import PROJECT_ROOT
from rag.pipeline.resolved import load_recipe, resolve
from rag.schema.document import RawDocument, ParsedArtifact, RawPage, OutlineEntry
from rag.pipeline.runner import completeness_inputs
from rag.guards.completeness import check_completeness
from rag.query.filters import FilterResolver


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "runners"))
    import _corpus
    import eval_run
    import query
    import wiring

    monkeypatch.setattr(_corpus, "PARSED_DIR", tmp_path / "must-not-use")
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected vector or model path")
    for mod, name in ((eval_run, "load_index"), (eval_run, "build_embedder"),
                      (query, "build_embedder"), (wiring, "_dense")):
        monkeypatch.setattr(mod, name, forbidden)
    return _corpus, eval_run, query, wiring


def write_source(directory, stem, doc_id, text, fmt):
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / f"{stem}.{fmt}"
    body = f"# Field notes\n\n{text}\n" if fmt == "md" else f"<main><h1>Field notes</h1><p>{text}</p></main>"
    source.write_text(body, encoding="utf-8")
    doc = RawDocument(document_id=doc_id, source_path=str(source),
                      source_filename_raw=source.name,
                      content_hash="sha256:" + hashlib.sha256(source.read_bytes()).hexdigest(),
                      mime_type="text/markdown" if fmt == "md" else "text/html")
    parser = MarkdownParser() if fmt == "md" else HtmlParser()
    art = parser.parse(doc, source)
    assert art.status.value == "ok"
    (directory / f"{stem}.parsed.json").write_text(art.model_dump_json())
    source.unlink()  # reconstruction must not need the original


def make_recipe(tmp_path, axis, values):
    path = tmp_path / f"{axis}.yaml"
    path.write_text(json.dumps({"axes": [{"name": axis, "field": axis, "mode": "hard",
          "extract": [{"regex": f"{axis} (?P<v>{'|'.join(values)})", "to": "{v}"}]}]}))
    base = load_recipe("mgmt-slides-v1")[0]
    recipe = {"recipe_id": "synthetic-independent", "index_run": "unused",
              "population_policy": LEXICAL_POPULATION,
              **{k: base[k] for k in ("config", "chunking", "embedding", "index")}}
    recipe["config"].update(retriever="bm25", reranker="none", mmr=False,
                            rewrite=False, filter_mode="hard", decompose=False,
                            dedup="off", top_k=5, filter_config=str(path),
                            embed_model="must-not-load")
    dest = tmp_path / f"{axis}.json"
    dest.write_text(json.dumps(recipe))
    return dest, path


@pytest.mark.parametrize("axis,values,fmt,domain,unit", [
    ("sector", ["amber", "violet"], "html", "harbor registry", "dom"),
    ("material", ["cobalt", "jade"], "md", "ceramic kiln", "block"),
])
def test_independent_corpus_cli_with_custom_facets(tmp_path, monkeypatch, capsys,
                                                   isolated, axis, values, fmt, domain, unit):
    corpus, evaluation, query, wiring = isolated
    directory = tmp_path / "standalone" / "parsed"
    wanted = f"The {domain} inspection certificate has code 731."
    distractor = f"The {domain} inspection certificate has code 982."
    write_source(directory, "file-a", "source-alpha", wanted, fmt)
    write_source(directory, "file-b", "source-beta", distractor, fmt)
    (directory / "document_metadata.json").write_text(json.dumps({
        "file-a": {"facets": {axis: values[0]}, "doc_type": "certificate"},
        "file-b": {"facets": {axis: values[1]}, "doc_type": "certificate"}}))
    recipe, policy = make_recipe(tmp_path, axis, values)
    resolved = resolve(recipe)
    docs = corpus.documents(parsed_dir=directory)
    assert docs == ["file-a", "file-b"]
    _, _, chunks, _ = evaluation.load_retrieval_population(docs, resolved, parsed_dir=directory)
    assert {c.document_id for c in chunks.values()} == {"source-alpha", "source-beta"}
    assert {c.facets[axis] for c in chunks.values()} == set(values)
    assert all(c.edition is None and c.span.unit == unit and c.span.page_start is None
               and c.doc_type == "certificate" for c in chunks.values())
    question = f"{domain} {axis} {values[0]}"
    monkeypatch.setattr(sys, "argv", ["query.py", question, "--recipe", str(recipe),
                                     "--parsed-dir", str(directory)])
    query.main()
    output = capsys.readouterr().out
    assert "#1" in output and "731" in output and "982" not in output

    gold = tmp_path / "gold.jsonl"
    gold.write_text(json.dumps({"case_id": "c1", "query": question, "type": "certificate",
        "answerable": True, "split": "dev", "status": "approved",
        "verification": {"against_original": True, "verified_by": "synthetic fixture"},
        "gold_evidence": [{"evidence_id": "e", "source_document_id": "source-alpha",
                           "locator": {"unit": unit, "external_ref": "fixture"},
                           "modality": "text", "evidence_text": wanted, "match_policy": "span"}]})+"\n")
    out = tmp_path / "evaluation.jsonl"
    monkeypatch.setattr(sys, "argv", ["eval_run.py", "--recipe", str(recipe),
                        "--parsed-dir", str(directory), "--golden", str(gold),
                        "--min-status", "approved", "--out", str(out)])
    evaluation.main()
    row = json.loads(out.read_text())
    assert row["status"] == "pass" and row["first_relevant_rank"] == 1
    side = json.loads(Path(str(out)+".spec.json").read_text())
    assert side["_resolved"]["runtime"]["parsed_dir"] == str(directory.resolve())
    assert not (tmp_path / "index").exists()

    plan = FilterResolver.load(policy).resolve(question)
    a, required, contexts = completeness_inputs(plan, list(chunks), chunks)
    assert a == axis and required == [values[0]]
    assert {v for _, _, v in contexts} == set(values)


def test_legacy_slide_units_are_declared_not_guessed(tmp_path, isolated):
    corpus, evaluation, _, _ = isolated
    directory = tmp_path / "slides"
    directory.mkdir()
    artifact = ParsedArtifact(parsed_id="p", document_id="presentation",
        parser_id="synthetic", parser_version="1", status="ok",
        raw_pages=[RawPage(page_no=1, text="A fictional museum exhibit has 21 lanterns.")],
        outline=[OutlineEntry(level=1, title="Museum exhibit", page_no=1)])
    (directory / "deck.parsed.json").write_text(artifact.model_dump_json())
    (directory / "document_metadata.json").write_text(json.dumps({"deck": {"legacy_unit": "slide"}}))
    _, els, outline = corpus.load_lexical_document("deck", parsed_dir=directory,
                                     metadata=corpus.lexical_document_metadata(directory))
    assert all(e.unit == "slide" for e in els)
    assert outline.nodes[1].locator.unit == "slide"
    assert outline.nodes[1].locator.index == 1


@pytest.mark.parametrize("metadata", [
    {"unknown": {"facets": {"sector": "amber"}}},
    {"known": {"facets": {"sector": 123}}},
    {"known": {"unrecognized": "value"}},
    {"known": {"legacy_unit": ""}},
])
def test_invalid_metadata_fails(tmp_path, isolated, metadata):
    corpus, _, _, _ = isolated
    directory = tmp_path / "parsed"
    write_source(directory, "known", "doc", "Synthetic notes", "md")
    (directory / "document_metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        corpus.lexical_document_metadata(directory)


def test_explicit_corpus_cannot_use_default_golden_or_output(tmp_path, monkeypatch, isolated):
    _, evaluation, _, _ = isolated
    recipe, _ = make_recipe(tmp_path, "sector", ["amber", "violet"])
    monkeypatch.setattr(sys, "argv", ["eval_run.py", "--recipe", str(recipe),
                                     "--parsed-dir", str(tmp_path / "other")])
    with pytest.raises(SystemExit) as exc:
        evaluation.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("name", ["../escape", "a/b", "a\\b", ".."])
def test_document_stem_cannot_escape_selected_directory(tmp_path, isolated, name):
    corpus, _, _, _ = isolated
    with pytest.raises(ValueError, match="single filename"):
        corpus.path_of(name, parsed_dir=tmp_path)
