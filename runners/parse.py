"""파싱 진입점 — **파일을 받아 파서를 고르고 돌린다.**

    ./run.sh parse <파일…> [--parser <이름>] [--out corpus/parsed]

🔴 **고르는 자리를 한 곳에 둔다.** 전에는 러너마다 `registry.get("parser", "markdown")` 를
박아놨다. 그러면 파서를 늘려도 **들어올 문이 없다.**

선택 규칙 — **chain 을 순서대로 걷는다** (P0-4a L4 · `[2026-09-29]`). `--chain a,b,c` 를 주면 그 순서,
`--parser x` 는 chain `[x]`, 둘 다 없으면 등록된 파서 이름순(옛 `pick()` 과 같은 순서 — 동작 동일).
`can_parse()` 가 거짓이면 **돌리지 않고 건너뛰고**, 실패(`status=failed`)면 다음으로, 첫 성공을 채택한다.
실제로 돌린 파서 이름이 순서대로 `ParsedArtifact.fallback_chain` 에 남는다 — **계획이 아니라 실적**이다.
chain 에 등록 안 된 이름이 있으면 **아무것도 돌리기 전에** 선다(EXAMPLE.yaml 의 `pypdf` 가 여기서 걸린다).

▲ 앞 판의 자기 규칙 *"파서가 둘 이상 섞일 일이 실제로 생기면 그때 연다"* 는 지켰다 — 이 코퍼스에
`m2026-07.parsed.json`(databricks) 과 `m2026-07-r2.parsed.json`(사람 정정) 이 **같은 document_id 로**
이미 있다. 두 번째 레인은 `--lane <이름>` 으로 `{doc}-{lane}.parsed.json` 에 쓴다(r2 선례와 같은 규약).
🔴 **selection·fusion(두 결과를 한 문서로 합치기)은 여기 없다** — `build_document` 가 둘 이상이면 선다 (P0-4b).

파싱본은 JSON 으로 남긴다 — 파싱은 **가장 비싼 단계**라(쪽수 × 파서 속도)
다시 돌리지 않으려면 결과가 파일로 있어야 한다.

🔴 **있는 파싱본은 덮어쓰지 않는다 — 채택한다** (P0-4a L1 · `[2026-09-29]`). databricks
파싱본은 비결정적이라 다시 만들 수 없는데(P-008), 전에는 존재 확인 없이 `write_text` 했다.
같은 원본에 두 번째 파서를 돌리는 순간 원본 파싱본이 사라지는 구조였고, 그게 두 번째 레인을
만들 수 없던 물리적 이유다. 다시 만들려면 `--overwrite` 를 **명시**한다(결정적 파서의 재생성 경로).
채택은 stdout 에 찍는다 — 조용히 건너뛰면 "다시 파싱했다" 와 구분이 안 된다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402

from rag import registry                                          # noqa: E402
from rag.schema.document import ParsedArtifact, ParserStatus, RawDocument  # noqa: E402

MIME = {".pdf": "application/pdf", ".md": "text/markdown", ".markdown": "text/markdown",
        ".json": "application/json", ".html": "text/html", ".txt": "text/plain",
        ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}


def raw_document(path: Path, doc_id: str | None = None, **extra) -> RawDocument:
    """파일 하나 → `RawDocument`. **이름에서 축을 추측하지 않는다** — 축은 코퍼스가 정한다."""
    return RawDocument(
        document_id=doc_id or path.stem, source_path=str(path),
        source_filename_raw=path.name,
        content_hash="sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(),
        mime_type=MIME.get(path.suffix.lower(), "application/octet-stream"),
        metadata=extra)


class ChainExhausted(RuntimeError):
    """맡을 수 있는 파서가 **전부 실패**했다. 실패 원문을 순서대로 든다."""
    def __init__(self, errors: list[tuple[str, str]]):
        self.errors = errors
        super().__init__(" → ".join(f"{n}: {e}" for n, e in errors))


def run_chain(doc: RawDocument, src: Path,
              chain: list[tuple[str, object]]) -> tuple[str, ParsedArtifact, list[tuple[str, str]]] | None:
    """chain 을 순서대로 걷는다 — `(채택 이름, artifact, 실패 목록)`. 맡을 파서가 없으면 `None`.

    · `can_parse()` 거짓 → **돌리지 않는다.** 안 돌린 것은 실적이 아니라 `fallback_chain` 에도 안 적는다
    · `status=failed` → 원문을 모아 다음으로
    · 첫 성공을 채택하고 **거기서 멈춘다** — 뒤 파서는 돌리지 않는다(비용이 1급 기준, RUNBOOK §2)
    · 전부 실패 → `ChainExhausted`. 실패를 "맡을 파서 없음" 으로 뭉개지 않는다

    `fallback_chain` = 실제로 돌린 이름들, 채택이 마지막. 옛 파싱본은 `[]` 로 남는다(재기록하지 않는다 — P-008).
    """
    tried: list[str] = []
    errors: list[tuple[str, str]] = []
    for name, parser in chain:
        if not parser.can_parse(doc):
            continue
        tried.append(name)
        art = parser.parse(doc, src)
        if art.status is ParserStatus.FAILED:
            errors.append((name, art.error or "?"))
            continue
        return name, art.model_copy(update={"fallback_chain": list(tried)}), errors
    if not tried:
        return None
    raise ChainExhausted(errors)


def existing_state(dst: Path) -> tuple[str, ParsedArtifact | None]:
    """`dst` 자리에 무엇이 있나 — `("none"|"ok"|"failed"|"invalid", artifact)`.

    · `ok`      채택한다 — 파서를 돌리지 않는다
    · `failed`  실패로 기록된 파일. 결과가 아니라 다시 시도한다 (parse.py 는 이런 파일을 만들지 않는다)
    · `invalid` 파싱본이 아니다(깨진 JSON·다른 스키마). 🔴 **덮어쓰지도 채택하지도 않고 선다** —
                무엇이 거기 있는지 모르는데 지우는 것은 조용한 손실이다. `--overwrite` 로만 넘는다
    """
    if not dst.is_file():
        return "none", None
    try:
        art = ParsedArtifact.model_validate_json(dst.read_text(encoding="utf-8"))
    except Exception:
        return "invalid", None
    return ("failed" if art.status is ParserStatus.FAILED else "ok"), art


def main() -> int:
    ap = argparse.ArgumentParser(description="파일을 파싱해 ParsedArtifact JSON 으로 남긴다")
    ap.add_argument("paths", nargs="+")
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--parser", default=None, help="그 파서만 시도한다 (= --chain 이름 하나)")
    which.add_argument("--chain", default=None,
                       help="쉼표로 이은 파서 이름 순서. 앞이 실패하면 다음으로. 등록 안 된 이름이 있으면 돌리기 전에 선다")
    ap.add_argument("--lane", default=None,
                    help="두 번째 레인 이름 — `{doc}-{lane}.parsed.json` 에 쓴다 (본선 `{doc}.parsed.json` 은 안 건드린다)")
    ap.add_argument("--out", default="corpus/parsed", help="파싱본을 둘 곳")
    ap.add_argument("--overwrite", action="store_true",
                    help="있는 파싱본을 다시 만든다. 없으면 **채택**하고 파서를 돌리지 않는다 "
                         "(비결정적 파서 보호 — P-008)")
    ap.add_argument("--parsed", default=None,
                    help="이미 파싱된 결과(어댑터가 읽을 JSON) 경로. 파일 하나일 때만")
    # ── Databricks 파서용. **코드에 박지 않는다** — 코퍼스마다 다르다
    ap.add_argument("--dbx-volume", default=None, help="UC 볼륨 경로 /Volumes/<c>/<s>/<v>")
    ap.add_argument("--dbx-warehouse", default=None, help="SQL warehouse id")
    ap.add_argument("--dbx-profile", default=None, help="~/.databrickscfg 프로필")
    ap.add_argument("--egress-governance", default=None, help="explicit Governance JSON for external parsing")
    ap.add_argument("--vendor", default="corpus/vendor",
                    help="공급자 원본(ai_parse JSON)을 남길 곳 — 계약 변환에서 잃은 것을 되짚는 자리")
    a = ap.parse_args()

    unavailable = registry.load_builtins()
    have = sorted(registry.available("parser")["parser"])
    if not have:
        print("✗ 파서가 하나도 안 올라왔다.")
        for m, why in unavailable.items():
            print(f"    · {m}: {why}")
        return 1
    print(f"파서 {len(have)}개: {have}\n")

    # ── chain 확정 — 🔴 **등록 안 된 이름은 돌리기 전에 선다.** 절반 돌리고 서면 어디까지 됐는지 모른다
    names = (a.chain.split(",") if a.chain else [a.parser] if a.parser else list(have))
    names = [n.strip() for n in names if n.strip()]
    unknown = [n for n in names if n not in have]
    if unknown:
        print(f"✗ chain 에 등록 안 된 파서가 있다: {unknown} — 있는 것: {have}")
        for m, why in unavailable.items():
            if any(m.endswith(u) for u in unknown):
                print(f"    · {m}: 적재 실패 — {why}")
        return 1
    print(f"chain: {' → '.join(names)}" + (f"  · lane={a.lane}" if a.lane else "") + "\n")

    out_dir = (ROOT / a.out) if not Path(a.out).is_absolute() else Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rc = 0
    for raw in a.paths:
        # 🔴 **심링크를 따라가지 않는다** `[실측 2026-09-18]`. `.resolve()` 는 따라가서
        # **코퍼스가 선언한 이름을 원본 파일명으로 덮어쓴다** — 다른 코퍼스 실측:
        # `<판본>_<장번호>.jpg` 로 정규화된 이름이 심링크 너머 원본 파일명으로 바뀌어
        # `document_id` 가 판본을 잃었다. 판본이 7개면 같은 id 가 7번 충돌한다.
        # `abspath` 는 `..` 만 정규화하고 심링크는 그대로 둔다 — 코퍼스가 정한 이름이 남는다.
        # ▲ `runners/profile.py` 도 같은 결함이었다 — 같은 방식으로 고쳤다 `[2026-09-18]`
        src = Path(os.path.abspath(raw))
        if not src.is_file():
            print(f"  ✗ 없다: {src}")
            rc = 1
            continue
        extra = {"parsed_path": str(Path(a.parsed).resolve())} if a.parsed else {}
        if a.dbx_volume and a.dbx_warehouse:
            vend = (ROOT / a.vendor) if not Path(a.vendor).is_absolute() else Path(a.vendor)
            extra.update(dbx_volume=a.dbx_volume, dbx_warehouse=a.dbx_warehouse,
                         dbx_vendor_out=str(vend / f"{src.stem}.ai_parse.json"))
            if a.dbx_profile:
                extra["dbx_profile"] = a.dbx_profile
        doc = raw_document(src, **extra)

        # ── 🔴 있는 파싱본은 채택한다 — 파서를 돌리기 **전에** 본다 (비결정적 파서는 돌리는 순간 끝이다)
        dst = out_dir / f"{doc.document_id}{'-' + a.lane if a.lane else ''}.parsed.json"
        state, existing = existing_state(dst)
        if state == "ok" and not a.overwrite:
            # 🔴 **그 원본에서 만든 파싱본인가** (2026-09-29 · 사용자 실측). 내용이 바뀌었거나 stem 만 같은 다른
            # 문서(`sample.md` vs `sample.html`)면 채택도 덮어쓰기도 하지 않고 **선다** — 조용한 재사용이 가장 나쁘다
            have = existing.source_content_hash
            if have is None:
                print(f"  ● {src.name:28} parser={existing.parser_id:16} 채택(기존 파싱본 · 파서 안 돌림)"
                      f" ▲ 옛 파싱본이라 원본 해시가 없다 — **대조 불가**(P-008 재파싱 금지)")
                continue
            if have != doc.content_hash:
                print(f"  ✗ {src.name:28} {dst.name} 은 **원본이 다르다** — 파싱본 원본 "
                      f"{existing.source_filename or '?'} ({have[7:19]}…) ≠ 지금 {src.name} ({doc.content_hash[7:19]}…). "
                      f"채택도 덮어쓰기도 안 한다. 같은 문서를 고친 거면 --overwrite, 다른 문서면 --lane 또는 다른 이름")
                rc = 1
                continue
            print(f"  ● {src.name:28} parser={existing.parser_id:16} 채택(기존 파싱본 · 파서 안 돌림 · 원본 해시 일치)"
                  f" — 다시 만들려면 --overwrite")
            continue
        if state == "invalid" and not a.overwrite:
            print(f"  ✗ {src.name:28} {dst.name} 자리에 **파싱본이 아닌 파일**이 있다 — "
                  f"덮어쓰지 않는다. 확인 뒤 --overwrite")
            rc = 1
            continue
        if state == "failed":
            print(f"  ▲ {src.name:28} 실패로 기록된 파싱본이 있다 — 채택하지 않고 다시 시도한다")
        if a.overwrite and state != "none":
            print(f"  ▲ {src.name:28} 덮어쓴다 — 기존"
                  f"{' parser=' + existing.parser_id if existing else ' 파일'} 을 다시 만든다")

        try:
            from rag.guards.transport import load_governance, EgressDenied
            chain = [(n, registry.get("parser", n)(governance=load_governance(a.egress_governance))
                      if n == "databricks" else registry.get("parser", n)()) for n in names]
            got = run_chain(doc, src, chain)
        except EgressDenied as ex:
            print(f"  ✗ external parsing blocked: {ex}")
            rc = 1
            continue
        except ChainExhausted as ex:
            for n, err in ex.errors:
                print(f"  ✗ {src.name}  parser={n}  실패 — {err}")
            print(f"  ✗ {src.name}: chain 전부 실패 ({' → '.join(n for n, _ in ex.errors)})")
            rc = 1
            continue
        if got is None:
            # 🔴 **조용히 건너뛰지 않는다.** 맡을 파서가 없는 것은 결과가 아니라 결함이다
            print(f"  ✗ {src.name}: 맡을 파서가 없다 (chain: {names})")
            rc = 1
            continue
        name, art, errors = got
        # 🔴 어느 원본에서 왔는지를 파싱본에 박는다 — 다음 채택이 이걸 대조한다
        art = art.model_copy(update={"source_content_hash": doc.content_hash, "source_filename": src.name})
        for n, err in errors:
            print(f"  ▲ {src.name}  parser={n}  실패 → 다음 파서로 — {err}")

        units = art.units()
        blocks = sum(len(u.blocks or []) for u in units)
        dst.write_text(json.dumps(art.model_dump(mode="json"), ensure_ascii=False), encoding="utf-8")
        print(f"  ● {src.name:28} parser={name:16} {art.status.value:8} "
              f"unit {len(units):>3} · block {blocks:>4} · outline {len(art.outline):>3}"
              + (f"  chain {' → '.join(art.fallback_chain)}" if len(art.fallback_chain) > 1 else ""))
        print(f"      → {dst.relative_to(ROOT) if dst.is_relative_to(ROOT) else dst}"
              f"  ({dst.stat().st_size/1024:.0f}KB)")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
