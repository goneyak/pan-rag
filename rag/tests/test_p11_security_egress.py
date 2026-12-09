"""P11: synthetic inputs, mocked transports, no network or credentials."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
from datetime import date
from types import ModuleType, SimpleNamespace as NS
from urllib.request import Request

import pytest

from rag.guards import transport
from rag.guards.egress import check_egress
from rag.guards.transport import EgressDenied
from rag.schema.snapshot import Governance
from rag.schema.document import RawDocument
from rag.generators.databricks_chat import DatabricksChatGenerator
from rag.generators.base import ContextChunk
from rag.embedders.ollama import OllamaEmbedder
from rag.rerankers.llm_pointwise import LlmPointwiseReranker
from rag.paths import PROJECT_ROOT


def gov(allowed=True):
    return Governance(sensitivity="public", external_llm_allowed=allowed,
                      statement="synthetic authorization", decided_by="fixture",
                      decided_at=date(2026, 1, 1))


@pytest.mark.parametrize("bad", [None, "true", NS(external_llm_allowed=True), gov(False)])
def test_external_governance_fails_closed(bad):
    with pytest.raises(EgressDenied):
        transport.require_external(bad, destination="external_llm:fixture")


def test_truthy_string_never_authorizes():
    malformed = NS(sensitivity=NS(value="public"), external_llm_allowed="false")
    assert check_egress("q", [], governance=malformed).blocked


@pytest.mark.parametrize("url", ["https://remote.example/api/embed",
    "http://localhost.remote.example/api/embed", "http://127.0.0.1@remote.example/api/embed",
    "file:///etc/passwd", "http://192.168.1.5/api/embed", "http://localhost:bad/api/embed"])
def test_remote_local_transport_never_opens(monkeypatch, url):
    monkeypatch.setattr(transport, "_open", lambda *a, **k: pytest.fail("transport reached"))
    with pytest.raises(EgressDenied):
        transport.open_local(url, timeout=1)


def test_loopback_transport_uses_numeric_localhost(monkeypatch):
    got = []
    monkeypatch.setattr(transport, "_open", lambda req, **kw: got.append(req.full_url))
    transport.open_local(Request("http://localhost:11434/api/embed", data=b"synthetic"), timeout=1)
    assert got == ["http://127.0.0.1:11434/api/embed"]


def test_no_proxy_or_redirect(monkeypatch):
    seen = []
    class Opener:
        def open(self, req, timeout):
            return "fixture"
    def build(*handlers):
        seen.extend(handlers)
        return Opener()
    monkeypatch.setattr(transport.request, "build_opener", build)
    assert transport._open("https://example.invalid", timeout=1) == "fixture"
    assert seen[0].proxies == {}
    with pytest.raises(EgressDenied, match="redirect"):
        seen[1].redirect_request(None, None, 302, "", {}, "https://other.invalid")


@pytest.mark.parametrize("host", ["http://example.invalid", "https://user@example.invalid",
                                   "https://example.invalid/path", "https://example.invalid?x=1"])
def test_unsafe_serving_origin_rejected(host):
    with pytest.raises(EgressDenied):
        transport.serving_url(host, "model")


def test_direct_generation_denied_before_credentials(monkeypatch):
    gen = DatabricksChatGenerator(governance=None)
    monkeypatch.setattr(gen, "_auth", lambda: pytest.fail("credentials accessed"))
    monkeypatch.setattr(transport, "_open", lambda *a, **k: pytest.fail("transport reached"))
    with pytest.raises(EgressDenied):
        gen.generate("synthetic question", [])


def test_direct_generation_authorized_mock_payload(monkeypatch):
    gen = DatabricksChatGenerator(governance=gov())
    monkeypatch.setattr(gen, "_auth", lambda: ("https://fixture.invalid", "dummy"))
    seen = []
    def fake(req, **kw):
        seen.append(json.loads(req.data))
        return io.BytesIO(b'{"choices":[{"message":{"content":"fixture answer"}}]}')
    monkeypatch.setattr(transport, "_open", fake)
    result = gen.generate("synthetic question", [])
    assert result.answer == "fixture answer" and len(seen) == 1
    assert "synthetic question" in seen[0]["messages"][1]["content"]
    assert result.raw_meta["egress"]["verdict"] == "pass"


def test_ollama_embed_and_rerank_remote_endpoints_block(monkeypatch):
    monkeypatch.setattr(transport, "_open", lambda *a, **k: pytest.fail("transport reached"))
    with pytest.raises(EgressDenied):
        OllamaEmbedder(endpoint="https://remote.invalid").embed_query("fixture", {})
    with pytest.raises(EgressDenied):
        LlmPointwiseReranker(host="https://remote.invalid").score("q", ["fixture"])


def test_ollama_embed_and_rerank_local_mock_payload(monkeypatch):
    seen = []
    def fake(req, **kw):
        payload = json.loads(req.data)
        seen.append((req.full_url, payload))
        return io.BytesIO(b'{"embeddings":[[1,0]]}' if "/embed" in req.full_url else b'{"response":"7"}')
    monkeypatch.setattr(transport, "_open", fake)
    assert OllamaEmbedder().embed_query("fixture", {}) == [1, 0]
    assert LlmPointwiseReranker().score("q", ["fixture"]) == [7.]
    assert seen[0][1]["input"] == ["fixture"]
    assert "fixture" in seen[1][1]["prompt"]


def test_judge_denial_and_authorized_payload(monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "runners"))
    import judge_run
    monkeypatch.setattr(judge_run, "auth", lambda: pytest.fail("credentials accessed"))
    with pytest.raises(EgressDenied):
        judge_run.ask("model", "q", "expected", "criteria", "answer", governance=gov(False))
    monkeypatch.setattr(judge_run, "auth", lambda: ("https://fixture.invalid", "dummy"))
    seen = []
    def fake(req, **kw):
        seen.append(json.loads(req.data))
        return io.BytesIO(json.dumps({"choices":[{"message":{"content":json.dumps(
            {"verdict":"pass","why":"fixture"})}}]}).encode())
    monkeypatch.setattr(transport, "_open", fake)
    result = judge_run.ask("model", "q", "expected", "criteria", "answer", governance=gov())
    assert result["verdict"] == "pass" and result["egress"]["verdict"] == "pass"
    assert all(s in seen[0]["messages"][1]["content"] for s in ("expected", "criteria", "answer"))


def test_parser_blocks_before_sdk_and_uploads_exact_bytes(monkeypatch, tmp_path):
    # Load the adapter with a fake optional SDK even in core-only CI.
    from rag import registry
    sdk = ModuleType("databricks.sdk")
    calls = []
    def client(**kwargs):
        calls.append("client")
        return NS(files=NS(upload=lambda name, stream, overwrite: calls.append(
            (name, stream.read(), overwrite))))
    sdk.WorkspaceClient = client
    monkeypatch.setitem(sys.modules, "databricks.sdk", sdk)
    monkeypatch.setattr(registry, "register", lambda *a, **k: lambda cls: cls)
    spec = importlib.util.spec_from_file_location("p11_parser_fixture",
            PROJECT_ROOT / "rag" / "parsers" / "databricks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    path = tmp_path / "synthetic.pdf"
    data = b"synthetic document bytes"
    path.write_bytes(data)
    doc = RawDocument(document_id="synthetic", source_path=str(path),
                      source_filename_raw=path.name, mime_type="application/pdf",
                      content_hash="sha256:" + hashlib.sha256(data).hexdigest(),
                      metadata={"dbx_volume": "/Volumes/a/b/c", "dbx_warehouse": "fixture"})
    with pytest.raises(EgressDenied):
        mod.DatabricksParser().parse(doc, path)
    assert calls == []
    with pytest.raises(EgressDenied, match="differ"):
        mod.DatabricksParser(governance=gov()).parse(
            doc.model_copy(update={"content_hash":"sha256:wrong"}), path)
    assert calls == []
    parser = mod.DatabricksParser(governance=gov())
    def stop_after_upload(*a):
        raise RuntimeError("fixture stop")
    monkeypatch.setattr(parser, "_run_sql", stop_after_upload)
    result = parser.parse(doc, path)
    assert result.status.value == "failed"
    assert calls == ["client", ("/Volumes/a/b/c/synthetic.pdf", data, False)]
    assert "fixture stop" not in result.error


def test_cached_model_resolution_never_downloads(monkeypatch, tmp_path):
    hub = ModuleType("huggingface_hub")
    calls = []
    def snapshot_download(**kw):
        calls.append(kw)
        return str(tmp_path)
    hub.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    assert transport.cached_model_path("fixture/model") == str(tmp_path)
    assert calls == [{"repo_id": "fixture/model", "local_files_only": True}]
    assert transport.cached_model_path(str(tmp_path)) == str(tmp_path)
