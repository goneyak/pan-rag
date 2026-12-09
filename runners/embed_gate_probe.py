"""임베딩 호환성 게이트 — 실물 청크가 **현재 런타임에서** 온전히 임베딩되나 (D-021).

**`truncate: false` 가 판정자다.** 넘으면 HTTP 400 이 난다 —
`prompt_eval_count` 로 추론하지 않는다. 관측값으로만 기록한다.

같이 재는 것: **자/토큰 실측 분포.** 청킹용 추정 상수의 근거가 된다.
▲ 그 상수는 **실험용 근사치이고 안전 판정에는 쓰지 않는다.**
"""
from __future__ import annotations

import json
import statistics
import sys
import urllib.error
import urllib.request
from rag.guards.transport import open_local
from pathlib import Path

from _boot import ROOT                                            # noqa: F401,E402

from _corpus import default_document                            # noqa: E402
from chunk_probe import probe, recipe_chunk_args               # noqa: E402
# 🔴 청커 기준점은 `--recipe` 로 **명시** (P0-2 2e) — env 를 안 읽는다
ARGV, CHUNK = recipe_chunk_args(sys.argv)

EP = "http://127.0.0.1:11434"
MODEL = ARGV[2] if len(ARGV) > 2 else "bge-m3"
# 🔴 **판본 이름을 박지 않는다** (P-023) — 없으면 코퍼스의 **첫 문서**다.
# 앞 판은 `"2026-08"` 이었고, 그건 **앞 코퍼스의 판본**이라 새 코퍼스에서는
# 없는 문서를 조용히 찾다가 빈 결과를 냈다
DOC = ARGV[1] if len(ARGV) > 1 else default_document()


def embed(text: str) -> tuple[bool, object]:
    req = urllib.request.Request(
        f"{EP}/api/embed",
        data=json.dumps({"model": MODEL, "input": text, "truncate": False}).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with open_local(req, timeout=120) as r:
            return True, json.loads(r.read()).get("prompt_eval_count")
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}"


# 🔴 `runpy` 를 걷어냈다 `[09-21 audit C1]` — 조립 정본은 `rag/chunkers/build.py`
chunks = probe(DOC, chunk_args=CHUNK)[0].chunks

ok, fail, ratios = [], [], []
for c in chunks:
    passed, info = embed(c.content)
    if passed:
        ok.append((c, info))
        if info:
            ratios.append(len(c.content) / info)
    else:
        fail.append((c, info))

print(f"■ 임베딩 호환성 — {DOC} · model={MODEL} · truncate=false\n")
print(f"  검사한 청크   {len(chunks)}")
print(f"  통과          {len(ok)}")
print(f"  🔴 초과(FAIL) {len(fail)}")

if ratios:
    rs = sorted(ratios)
    print(f"\n  ── 자/토큰 실측 ({len(rs)}건) ──")
    print(f"  min {rs[0]:.2f} · p10 {rs[int(len(rs)*.1)]:.2f} · 중앙 {statistics.median(rs):.2f} "
          f"· p90 {rs[int(len(rs)*.9)]:.2f} · max {rs[-1]:.2f}")
    print(f"  ▲ **보수적으로 쓰려면 최솟값({rs[0]:.2f}) 쪽**이다 — 크게 잡으면 토큰을 과소 추정한다")

if ok:
    tk = sorted(t for _, t in ok if t)
    print(f"\n  ── 실제 토큰 수 ──")
    print(f"  min {tk[0]} · 중앙 {statistics.median(tk):.0f} · p90 {tk[int(len(tk)*.9)]} · max {tk[-1]}")

    # ── 한도별 초과 — 후보 모델을 거르는 축 ─────────────────────────────
    # ▲ **이 토큰 수는 현재 모델의 토크나이저로 잰 것이다.** 다른 모델은 자/토큰이
    #   달라(실측 1.41~2.98) 같은 청크가 다른 토큰 수가 된다. 아래는 **근사**이고,
    #   후보를 확정하려면 그 모델에서 직접 재야 한다
    print(f"\n  ── 한도별 초과 (현재 토크나이저 기준 근사) ──")
    for lim in (512, 1024, 2048, 4096, 8192):
        over = [t for t in tk if t > lim]
        mark = "🔴" if len(over) > len(tk) * .1 else ("▲" if over else "●")
        print(f"  {mark} {lim:>5} tok 초과: {len(over):>3}건 ({len(over)/len(tk)*100:5.1f}%)"
              + (f" · 최장 {max(over)}tok = 한도의 {max(over)/lim:.1f}배" if over else ""))


if fail:
    print(f"\n  ── FAIL 목록 (silent truncate 를 허용하지 않는다) ──")
    for c, msg in fail:
        print(f"  [{c.lane.value:<6}] {c.chunk_id[-16:]:<18} 추정 {c.token_count:>6}tok  {msg}")
