"""Databricks `ai_parse_document` 를 **실제로 호출하는** 파서.

`dbx_json` 과 짝이다 — 이쪽이 **만들고**, 저쪽이 **이미 있는 것을 읽는다.**
파싱은 가장 비싼 단계라(쪽수 × 파서 속도, 실측 33쪽 37.5초) 결과를 파일로 남기고
다시 돌릴 때는 `dbx_json` 을 쓴다.

호출 경로
    로컬 파일 → UC 볼륨 업로드 → SQL warehouse
    SELECT to_json(ai_parse_document(content)) FROM READ_FILES(<볼륨경로>, format => 'binaryFile')

🔴 **반환형이 VARIANT 다** — `to_json(...)` 으로 감싸지 않으면 문자열로 못 받는다
(하네스 실측 2026-09-04, 9호출 전부 같은 오류).
▲ **warehouse 가 멈춰 있으면 첫 호출이 기동 시간만큼 걸린다**(수 분). timeout 을 넉넉히.
▲ `databricks-sdk` 가 필요하다 — 없으면 이 모듈은 적재되지 않고, `./run.sh parts` 가
   **"미구현" 이 아니라 "설치 안 됨"** 으로 보여준다.

설정은 `RawDocument.metadata` 로 받는다. **어디에도 박지 않는다** —
`runners/_corpus.py` 가 볼륨·판본을 박아두는 바람에 다른 코퍼스에 못 쓰게 됐던 것이 그 결합이다.
    dbx_volume    "/Volumes/<catalog>/<schema>/<volume>"   (필수)
    dbx_warehouse "<warehouse id>"                         (필수)
    dbx_profile   "~/.databrickscfg 의 프로필"              (없으면 기본)
    dbx_timeout_s  기본 900
"""
from __future__ import annotations

import json
import io
import hashlib
import time
from pathlib import Path

from databricks.sdk import WorkspaceClient

from rag import registry
from rag.guards.transport import require_external, EgressDenied
from rag.parsers.base import ParserBase
from rag.parsers.dbx_json import DatabricksJsonParser, coordinate_space_for
from rag.schema.document import ParsedArtifact, ParserStatus, RawDocument

SUFFIXES = (".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif")


def _lit(s: object) -> str:
    return "'" + str(s).replace("'", "\\'") + "'"


@registry.register("parser", "databricks")
class DatabricksParser(ParserBase):
    parser_id = "databricks/ai_parse_document"
    parser_version = "1"

    def __init__(self, governance=None):
        self.governance = governance

    def can_parse(self, doc: RawDocument) -> bool:
        # 설정이 없으면 **맡지 않는다.** 맡고 나서 실패하면 다른 파서 차례를 가로챈 것이 된다
        if not (doc.metadata.get("dbx_volume") and doc.metadata.get("dbx_warehouse")):
            return False
        return Path(doc.source_filename_raw).suffix.lower() in SUFFIXES

    def parse(self, doc: RawDocument, path: Path) -> ParsedArtifact:
        pid = self.parsed_id(doc)
        # Check before reading/uploading source or constructing the SDK client.
        require_external(self.governance, destination="external_llm:parsing")
        raw_bytes = path.read_bytes()
        if "sha256:" + hashlib.sha256(raw_bytes).hexdigest() != doc.content_hash:
            raise EgressDenied("parser source bytes differ from declared document")
        m = doc.metadata
        volume = str(m["dbx_volume"]).rstrip("/")
        remote = f"{volume}/{path.name}"
        try:
            w = (WorkspaceClient(profile=m["dbx_profile"]) if m.get("dbx_profile")
                 else WorkspaceClient())
            with io.BytesIO(raw_bytes) as f:
                w.files.upload(remote, f, overwrite=False)
            raw = self._run_sql(w, remote, str(m["dbx_warehouse"]),
                                int(m.get("dbx_timeout_s") or 900))
        except Exception as e:      # noqa: BLE001  — 원문을 그대로 남긴다. 요약하면 진단이 지워진다
            return ParsedArtifact(parsed_id=pid, document_id=doc.document_id,
                                  parser_id=self.parser_id, parser_version=self.parser_version,
                                  status=ParserStatus.FAILED,
                                  error=f"{type(e).__name__}: external parsing failed")

        # 벤더 원본을 **그대로 남긴다** — 계약 변환에서 뭔가 잃으면 여기로 돌아온다
        vendor = m.get("dbx_vendor_out")
        if vendor:
            Path(vendor).parent.mkdir(parents=True, exist_ok=True)
            Path(vendor).write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

        # 🔴 **형식 변환은 한 곳에서만 한다** — `dbx_json` 이 정본이다.
        # 여기서 또 옮기면 같은 매핑이 둘이 되고, 곧 갈라진다
        tmp = Path(vendor) if vendor else None
        if tmp is None:
            tmp = path.with_suffix(".ai_parse.json")
            tmp.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        doc2 = doc.model_copy(update={"metadata": {**m, "parsed_path": str(tmp)}})
        art = DatabricksJsonParser().parse(doc2, tmp)
        return art.model_copy(update={
            "parsed_id": pid,
            "parser_config": {**art.parser_config, "volume": remote,
                              # 좌표 frame 을 **선언**한다 — 하류가 계보를 추론하지 않게 (2026-09-29)
                              "coordinate_space": coordinate_space_for({**art.parser_config, "volume": remote}),
                              "warehouse": str(m["dbx_warehouse"])}})

    def _run_sql(self, w: WorkspaceClient, remote: str, warehouse: str, timeout_s: int) -> dict:
        sql = ("SELECT path, to_json(ai_parse_document(content)) AS parsed "
               f"FROM READ_FILES({_lit(remote)}, format => 'binaryFile')")
        r = w.statement_execution.execute_statement(
            statement=sql, warehouse_id=warehouse,
            wait_timeout="%ds" % min(max(timeout_s, 5), 50))
        deadline = time.time() + timeout_s
        while (r.status and r.status.state
               and r.status.state.value in ("PENDING", "RUNNING") and time.time() < deadline):
            time.sleep(2)
            r = w.statement_execution.get_statement(r.statement_id)
        state = r.status.state.value if r.status and r.status.state else "?"
        if state != "SUCCEEDED":
            err = (r.status.error.message if r.status and r.status.error else "") or ""
            raise RuntimeError(f"statement {state} — {err[:300]}")
        rows = (r.result.data_array or []) if r.result else []
        if not rows:
            raise RuntimeError(f"결과 0행 — 볼륨 경로를 확인한다: {remote}")
        return json.loads(rows[0][1])


__all__ = ["DatabricksParser"]
