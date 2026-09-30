"""색인 런 이름 규칙 — **구성이 색인을 정한다.** 의존성 없음.

🔴 **왜 별도 모듈인가 (`[실측 2026-09-16]`)** — 처음엔 `wiring.py` 에 뒀다. 그런데
`wiring` 은 `PipelineSpec`(pydantic)을 끌어오고, `exp_store` 는 **의존성 없이** 돌아야 해서
지연 import 가 **항상 ImportError** 로 떨어졌다. 그 결과 *"규칙에 없는 조합"* 과
*"규칙을 못 읽었다"* 를 구분하지 못했고, **전 런이 색인 미확정으로 보였다.**
⇒ 규칙은 **가장 가벼운 자리**에 둔다. `wiring` 과 `exp_store` 가 둘 다 이것을 읽는다.

🔴 **왜 이름을 파생시키나** — `RAGKIT_INDEX_RUN`·`RAGKIT_TABLE_CHUNKER`·`RAGKIT_REPEAT_HEADER`
를 **손으로** 맞추게 돼 있었고, 어긋나면 `load_index()` 가 벡터와 청크를 다른 기준으로 합쳐
**조용히 빈 색인**이 된다(HANDOFF 함정). 파생시키면 사람이 고를 자리가 없어진다.

▲ 근본 해결은 `PipelineSpec` 에 `index_run` 필드를 두는 것이다 — 스키마 변경이라 `[별건]`.
"""
from __future__ import annotations

# (embed_model, table_chunker, repeat_header) → 색인 런 접두어.
# 🔴 **`repeat_header` 는 `record`·`both` 에서만 의미가 있다** — `block` 은 표 한 장이
# 청크라 헤더 반복 개념이 없다. 그래서 block 행은 헤더 축을 `"-"` 로 둔다
INDEX_RUNS: dict[tuple[str, str, str], str] = {
    ("bge-m3", "block", "-"): "R2",
    ("bge-m3", "record", "on"): "R2REC",
    ("bge-m3", "record", "off"): "R2RECNH",
    ("bge-m3", "both", "on"): "R2MS",
    ("flag:BAAI/bge-m3", "block", "-"): "R2FLAG",
    ("qwen3-embedding:0.6b", "block", "-"): "R2Q3",
    ("nlpai-runs/KURE-v1", "block", "-"): "R2KURE",
}

#: 규칙에 등재되지 않은 조합 — 호출 쪽이 새 이름을 정하고 여기 등재해야 한다
UNKNOWN = None


def header_axis(table_chunker: str, repeat_header: str | None) -> str:
    """헤더 축 정규화. **`block` 이면 `"-"`** — 그 구성에서 헤더는 변수가 아니다."""
    if (table_chunker or "block") == "block":
        return "-"
    return repeat_header or "on"


def index_run_for(embed_model: str | None, table_chunker: str | None = "block",
                  repeat_header: str | None = None) -> str | None:
    """구성 → 색인 런 접두어. **모르는 조합이면 `None`** — 지어내지 않는다.

    `None` 은 *"그 조합의 색인이 아직 이름조차 없다"* 는 뜻이다.
    호출 쪽이 새 이름을 정해 색인을 만들고, 만들면 `INDEX_RUNS` 에 등재한다.
    """
    # 🔴 **모델을 지어내지 않는다** `[09-21 audit C4-A]` — 여기가 `or "bge-m3"` 였다.
    # 이 함수의 규율(*"모르는 조합이면 None"*)을 **자기가 어기고 있었다**: 모델이 없으면
    # 그건 모르는 조합이지 bge-m3 조합이 아니다. 지어내면 **엉뚱한 색인 이름**이 나온다
    if not (embed_model or "").strip():
        return None
    tc = table_chunker or "block"      # ▲ 알고리즘 축(B)은 기본값을 남긴다
    return INDEX_RUNS.get((embed_model, tc, header_axis(tc, repeat_header)))


def required_fields(table_chunker: str | None) -> tuple[str, ...]:
    """이름을 정하려면 **무슨 필드가 사이드카에 있어야 하나.**

    `block` 은 `repeat_header` 를 요구하지 않는다 — 없어도 이름이 정해진다.
    이걸 구분하지 않으면 `block` 런 전부가 *"헤더 필드 없음"* 으로 미확정이 된다.
    """
    if (table_chunker or "block") == "block":
        return ("embed_model", "table_chunker")
    return ("embed_model", "table_chunker", "repeat_header")
