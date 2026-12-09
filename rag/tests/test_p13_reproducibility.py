"""Synthetic run evidence, mismatch and replay contracts."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace as NS
from pathlib import Path
import sys

import numpy as np
import pytest

from rag.contract.run_evidence import (publish_run, read_run, read_evaluation,
    require_comparable, inputs_record, replay_delivered, delivered_record, digest)
from rag.evaluation.retrieval import CaseResult, RunResult, EVALUATOR_VERSION
from rag.generators.base import ContextChunk
from rag.context import ContextBuilder
from rag.paths import PROJECT_ROOT


def fixture():
    c = CaseResult(case_id="a", type="span", status="pass", evaluator_version=EVALUATOR_VERSION,
                   population_policy="lexical-reconstructed-v1", candidate_ids_sha256="fixture",
                   first_relevant_rank=1, gold_count=1,
                   recall_at={k:1. for k in ("1","3","5","10")})
    side = {"_comparison":{"evaluator_version":EVALUATOR_VERSION,
                "golden_sha256":"gold", "selected_cases_sha256":"cases", "split":"dev",
                "min_status":"approved", "top_k":10, "pass_at":5,
                "population_policy":"lexical-reconstructed-v1", "inputs":{"chunks":"fixture"}},
            "_resolved":{"retrieval_hash":"r1"},
            "_candidate_population":{"candidate_ids_sha256":"fixture"},
            "_metrics":RunResult(cases=[c]).summary()}
    return [c.model_dump(mode="json")], side


def test_sealed_roundtrip_and_no_overwrite(tmp_path):
    rows, side = fixture()
    path = tmp_path / "r.jsonl"
    publish_run(path, rows, side)
    got, record = read_evaluation(path)
    assert got == {"a":rows[0]}
    require_comparable(record, record, same_recipe=True)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        publish_run(path, rows, side)
    assert path.read_bytes() == before


@pytest.mark.parametrize("fault", ["rows", "side", "orphan", "duplicate", "missing_side"])
def test_run_seal_refuses_invalid_artifact(tmp_path, fault):
    rows, side = fixture()
    path = tmp_path / "r.jsonl"
    sc = Path(str(path)+".spec.json")
    if fault == "duplicate":
        with pytest.raises(ValueError, match="duplicate"):
            publish_run(path, rows+rows, side)
        assert not path.exists() and not sc.exists()
        return
    publish_run(path, rows, side)
    if fault == "rows":
        path.write_bytes(path.read_bytes()+b"\n")
    elif fault == "side":
        d = json.loads(sc.read_bytes())
        d["_comparison"]["pass_at"] = 1
        sc.write_text(json.dumps(d))
    elif fault == "orphan":
        path.unlink()
        with pytest.raises(FileExistsError):
            publish_run(path, rows, side)
        return
    else:
        sc.unlink()
    with pytest.raises(ValueError):
        read_evaluation(path)


@pytest.mark.parametrize("field", ["evaluator_version","golden_sha256","selected_cases_sha256","split",
    "min_status","top_k","pass_at","population_policy","inputs"])
def test_comparison_rejects_any_population_or_metric_axis_change(field):
    _, side = fixture()
    b = copy.deepcopy(side)
    b["_comparison"][field] = "different"
    with pytest.raises(ValueError, match=field):
        require_comparable(side, b)


def test_retrieval_recipe_change_not_same_recipe_regression():
    _, side = fixture()
    b = copy.deepcopy(side)
    b["_resolved"]["retrieval_hash"] = "r2"
    require_comparable(side, b)
    with pytest.raises(ValueError, match="configuration"):
        require_comparable(side, b, same_recipe=True)


def test_valid_seal_with_incorrect_metrics_is_rejected(tmp_path):
    rows, side = fixture()
    side["_metrics"]["passed"] = 0
    path = tmp_path / "r.jsonl"
    publish_run(path, rows, side)
    with pytest.raises(ValueError, match="metrics disagree"):
        read_evaluation(path)


def test_input_digest_records_order_content_facets_and_vector_bytes():
    def chunk(text, facet):
        return NS(model_dump=lambda **kw: {"content":text,"facets":{"sector":facet}})
    a = {"a":chunk("one","x"),"b":chunk("two","y")}
    V = np.eye(2)
    first = inputs_record(a,V,[])
    assert first == inputs_record(a,V.copy(),[])
    assert first != inputs_record(dict(reversed(list(a.items()))),V,[])
    assert first != inputs_record({**a,"a":chunk("changed","x")},V,[])
    assert first != inputs_record({**a,"a":chunk("one","changed")},V,[])
    assert first != inputs_record(a,V+1,[])


def test_exact_fragment_replay_without_storing_body():
    c = ContextChunk(rank=3, chunk_id="a", content="x"*500, lane="prose")
    pkg = ContextBuilder(context_k=1,max_context_chars=300).assemble([c])
    record = delivered_record(pkg)
    assert record == [{"chunk_id":"a","rank":3,"chars":300,"sha256":digest(b"x"*300)}]
    row = {"context_ids":["a"],"raw_meta":{"delivered_fragments":record}}
    source = NS(content=c.content, edition=None, lane=NS(value="prose"), span=None)
    replayed = replay_delivered(row, {"a":source})
    assert replayed[0].content == "x"*300 and replayed[0].rank == 3
    source.content = "z"+source.content[1:]
    with pytest.raises(ValueError, match="content drift"):
        replay_delivered(row, {"a":source})
    with pytest.raises(ValueError, match="legacy"):
        replay_delivered({"context_ids":["a"]}, {"a":source})


def test_duplicate_snapshot_source_ids_rejected(tmp_path):
    from rag.snapshot import scan_dir
    for d in ("a","b"):
        (tmp_path/d).mkdir()
        (tmp_path/d/"same.txt").write_text(d)
    with pytest.raises(ValueError, match="duplicate source ID"):
        scan_dir(tmp_path)


def test_compare_cli_legacy_explicit_and_verified(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT/"runners"))
    import compare
    a,b = tmp_path/"a.jsonl", tmp_path/"b.jsonl"
    rows, side = fixture()
    publish_run(a,rows,side)
    publish_run(b,rows,side)
    monkeypatch.setattr(sys,"argv",["compare",str(a),str(b)])
    compare.main()
    assert "A/B observed input match" in capsys.readouterr().out
    old = tmp_path/"old.jsonl"
    old.write_text(json.dumps(rows[0])+"\n")
    monkeypatch.setattr(sys,"argv",["compare",str(a),str(old)])
    with pytest.raises(ValueError, match="sidecar missing"):
        compare.main()
    monkeypatch.setattr(sys,"argv",["compare",str(a),str(old),"--legacy-descriptive"])
    compare.main()
    assert "no inference" in capsys.readouterr().out
