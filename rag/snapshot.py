"""층 0 로직 — 코퍼스를 **훑고 · 대조한다** (RUNBOOK §0). 계약은 `rag/schema/snapshot.py`.

🔴 **왜 러너가 아니라 여기인가** — 대조는 **여러 자리에서 불려야** 한다.
`runners/snapshot.py` 가 사람을 위해 부르고, `embed_run` 이 **색인을 만들기 전에** 부른다.
러너 안에 두면 두 번째 호출자가 복사하게 되고, 복사된 검사는 곧 어긋난다.

🔴 **"사람이 기억해서 돌리는 검사"는 §0 의 전제를 못 막는다.** §0 이 막으려는 것은
*"코퍼스가 조용히 바뀌는 것"* 인데, 그 변화를 사람이 알아채서 검사를 돌릴 수 있었다면
애초에 조용하지 않았던 것이다. ⇒ **색인을 만드는 자리가 스스로 부른다.**
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from rag.schema.snapshot import SourceFile, SourceSnapshot, derive_snapshot_id, file_hash


def scan_dir(docs_dir: Path) -> list[SourceFile]:
    """문서 폴더를 훑어 파일 목록과 해시를 만든다.

    ▲ **숨김 파일은 건너뛴다** — `.DS_Store` 가 코퍼스 동일성을 흔들면 안 된다.
    """
    out: list[SourceFile] = []
    for p in sorted(docs_dir.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        data = p.read_bytes()
        out.append(SourceFile(
            source_id=p.stem, path=str(p.relative_to(docs_dir.parent)),
            content_hash=file_hash(data), bytes=len(data)))
    ids = [f.source_id for f in out]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate source ID in document directory")
    return out


def load_snapshot(path: Path) -> SourceSnapshot:
    return SourceSnapshot(**json.loads(path.read_text(encoding="utf-8")))


@dataclass
class VerifyResult:
    """대조 결과. **`ok` 하나로 뭉개지 않는다** — 무엇이 어떻게 달라졌는지가 다음 수를 정한다."""

    ok: bool
    missing: list[str] = field(default_factory=list)   # 스냅샷에 있는데 지금 없다
    added: list[str] = field(default_factory=list)     # 지금 있는데 스냅샷에 없다
    changed: list[str] = field(default_factory=list)   # 같은 이름, 다른 내용
    declared_id: str | None = None
    live_id: str | None = None
    declared_count: int = 0
    live_count: int = 0

    def reason(self) -> str:
        """왜 어긋났나 — 한 줄. 사람이 읽고 바로 다음 수를 정할 수 있어야 한다."""
        if self.ok:
            return "일치"
        bits = []
        for label, items in (("없어짐", self.missing), ("새로 생김", self.added),
                             ("내용이 바뀜", self.changed)):
            if items:
                bits.append(f"{label} {len(items)}({', '.join(items[:4])}"
                            f"{'…' if len(items) > 4 else ''})")
        if not bits:
            bits.append(f"snapshot_id 불일치 — 선언 {self.declared_id} · 현재 {self.live_id}")
        return " · ".join(bits)


def verify(docs_dir: Path, snapshot_path: Path) -> VerifyResult:
    """지금 파일이 스냅샷과 같은가.

    🔴 **`live_id` 를 다시 계산해 대조까지 한다** — 목록과 해시가 하나씩 맞아도
    파생 규칙이 바뀌면 id 가 달라진다. 그 경우도 **비교 불가**다.
    """
    snap = load_snapshot(snapshot_path)
    now = scan_dir(docs_dir)
    want = {f.source_id: f for f in snap.files}
    have = {f.source_id: f for f in now}

    missing = sorted(set(want) - set(have))
    added = sorted(set(have) - set(want))
    changed = sorted(k for k in set(want) & set(have)
                     if want[k].content_hash != have[k].content_hash)
    live_id = derive_snapshot_id(now) if now else None
    ok = not (missing or added or changed) and live_id == snap.source_snapshot_id
    return VerifyResult(ok=ok, missing=missing, added=added, changed=changed,
                        declared_id=snap.source_snapshot_id, live_id=live_id,
                        declared_count=len(snap.files), live_count=len(now))


__all__ = ["scan_dir", "load_snapshot", "verify", "VerifyResult"]
