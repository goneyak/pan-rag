"""구성 = **하나의 선언.** 그리고 **순서 규약을 여기서 강제한다.**

🔴 **왜 객체가 필요한가 — 실측 2026-09-15에 같은 실수를 두 번 했다.**

  ① 분해를 리랭커 **앞**에 뒀더니 결과가 **비트 단위로 동일**했다(통과 29 · MRR 0.5794).
     리랭커가 후보를 전부 다시 채점해 순서를 버리기 때문이다 — **D-033 을 그대로 반복**
  ② `answer_run` 을 분해 없이 돌려놓고 *"temporal_trend 는 검색부터 안 된다"* 고 판정했다

둘 다 **파이프라인이 객체가 아니라 `if` 나열이라서** 생겼다. 그리고 그 배선이
`eval_run`·`answer_run`·`fail_diag` **세 파일에 복사**돼 있어, 단계를 하나 넣으려면 세 곳을 고쳐야 한다.

## 순서 규약 (D-033)

    후보를 **바꾸는** 층 → 리랭커 **앞**    hard 필터
    순위를 **바꾸는** 층 → 리랭커 **뒤**    soft 필터 · 분해 · 중복제거 · MMR

어기면 **조용히 무효**가 된다. 그래서 스펙이 순서를 고르게 하지 않고 **이 파일이 정한다.**
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import PrivateAttr

from rag.schema.document import StrictModel


class PipelineSpec(StrictModel):
    """한 구성. **이 객체가 곧 런의 정체**다 — 결과에 통째로 실린다."""

    # ── 질의 층 (4-a) ───────────────────────────────────────────────────
    # Runtime binding from a resolved recipe, not a user-configurable axis.
    _filter_config_digest: str | None = PrivateAttr(default=None)
    validate_request: bool = True
    check_injection: bool = True
    rewrite: bool = False
    filter_mode: Literal["off", "hard", "soft"] = "off"
    decompose: bool = False
    filter_config: str = "corpus/query_filters.yaml"
    # soft 필터가 주는 순위 벌점 칸수. hard 모드에서는 안 쓴다
    soft_penalty: int = 50
    # 분해에서 축 값 하나당 몇 개를 받을 것인가. 0 = 자동(top_k // 값개수, 최소 2)
    per_value_k: int = 0

    # ── 색인 층 ─────────────────────────────────────────────────────────
    # 🔴 **임베딩 모델과 청킹은 `label()` 에 실려야 한다** (`[리뷰 후속 2026-09-15]`).
    # `regress` 가 구성 비교를 `label()` 로 하는데 여기에 임베더가 없어서,
    # **모델을 바꿔도 같은 label 이 나와 "같은 구성" 으로 회귀 판정을 해버렸다.**
    # 서로 다른 색인을 같은 기준선에 대고 재는 것은 판정이 아니라 사고다.
    embed_model: str = "bge-m3"
    table_chunker: Literal["block", "record", "both"] = "block"
    # 🔴 **이것도 색인 축이다** — `record` 의 행 청크에서 헤더를 반복하느냐가 **입력 텍스트를
    # 바꾼다.** `label()` 에 실리지 않으면 `regress` 가 다른 색인을 같은 구성으로 보고
    # **서로 다른 색인을 같은 기준선에 대고 재는** D-052 의 사고가 재발한다.
    # 기본 `on` = 기존 동작 (D-050 이 잰 그 구성)
    repeat_header: Literal["on", "off"] = "on"

    # ── 검색 층 ─────────────────────────────────────────────────────────
    # 🔴 **`sparse_vec` 과 `bm25` 는 둘 다 "글자로 찾는다" 지만 다른 부품이다** —
    # BM25 는 우리가 정한 토큰 규약 + 말뭉치 통계, `sparse_vec` 은 **모델이 학습한 가중치**.
    # `hybrid` = dense+BM25 · `hybrid_sparse` = dense+learned sparse.
    # ▲ `hybrid_sparse` 는 **flag 어댑터로 만든 색인**을 요구한다(sparse artifact 가 있어야 한다)
    retriever: Literal["dense", "bm25", "hybrid", "sparse_vec", "hybrid_sparse"] = "dense"
    candidate_k: int = 100
    reranker: str = "none"
    # ── 후보 풀 크기 — 🔴 **전엔 부품 생성자 기본값에 숨어 있었다** (P-071 · 2026-09-29) ────────────
    # 값은 앞 코퍼스 골든셋에서 나온 것이지만 실행을 바꾸는 값이라 여기 **명시**한다 — 배선은 항상 이 값을
    # 부품에 넘기고 생성자 기본값에 의존하지 않는다. 그래서 부품 코드가 바뀌어도 recipe 해시가 같으면 실행이 같다.
    # ▲ `decomposed.fetch` 는 이미 `candidate_k` 로 명시돼 있어 여기 없다(생성자 기본 300 은 이 경로에 없다)
    rrf_k: int = 60              # hybrid RRF 의 k (`hybrid.py`)
    dedup_overfetch: int = 2     # dedup 이 지우고 top_k 를 채우려고 몇 배를 받나 (`deduped.py`)
    filter_overfetch: int = 20   # 축 필터가 걸러낸 뒤 top_k 가 남게 몇 배를 받나 (`filtered.py`)
    lane_overfetch: int = 20     # lane 필터 — 같은 종류의 정책값이지만 **다른 필터**라 따로 튠한다 (`lane_filtered.py`)

    # ── lane 층 ─────────────────────────────────────────────────────────
    # 🔴 **질의와 무관한 유일한 필터다** — `filter_mode` 는 질의에서 뽑은 축을 걸지만
    # 이건 *색인의 성질*을 건다 (`[trace 실측 2026-09-16]` figure 색인 49.1% · gold 6.9%).
    # `exclude` 는 후보를 없애므로 리랭커 **앞**, `soft` 는 순위만 바꾸므로 **뒤** (D-033)
    lane_filter: Literal["off", "soft", "exclude"] = "off"
    # 깎을 lane. 쉼표로 여럿. **코퍼스마다 다시 재서 정한다** — 이 코퍼스 기본은 figure
    lane_filter_lanes: str = "figure"

    # ── 후처리 ──────────────────────────────────────────────────────────
    dedup: Literal["off", "exact"] = "exact"
    mmr: bool = False
    mmr_lambda: float = 0.7
    mmr_sim: Literal["content", "meta"] = "content"

    # ── 생성 층 (8) ─────────────────────────────────────────────────────
    generate: bool = False
    generator_model: str = "databricks-llama-4-maverick"
    top_k: int = 10
    context_k: int = 5
    max_context_chars: int = 12000

    # ── 질의에 무엇이 필요한가 ──────────────────────────────────────────
    # 🔴 **여기가 정본이다.** 예전에는 `runner` 가 `if sp.retriever == "bm25"` 로 판단했는데,
    # 검색기가 늘 때마다 그 조건문을 같이 고쳐야 하고 **빠뜨리면 조용히 틀린다**
    # (질의 임베딩을 안 만들고 dense 검색에 빈 벡터를 넘기는 식).
    def needs_dense_query(self) -> bool:
        """질의 dense 벡터가 필요한가. **`bm25`·`sparse_vec` 단독은 필요 없다.**"""
        return self.retriever in ("dense", "hybrid", "hybrid_sparse")

    def needs_sparse_query(self) -> bool:
        """질의 sparse weights 가 필요한가. **BM25 는 아니다** — 자기가 토큰화한다."""
        return self.retriever in ("sparse_vec", "hybrid_sparse")

    def label(self) -> str:
        """사람이 읽는 한 줄. 런 이름·파일명에 쓴다."""
        parts = [self.retriever]
        # 색인 축은 **기본값이 아닐 때만** 붙인다 — 기존 런 이름과 호환을 지킨다
        if self.embed_model != "bge-m3":
            parts.insert(0, self.embed_model.replace(":", ""))
        if self.table_chunker != "block":
            parts.insert(0, f"t{self.table_chunker[:3]}")
        # 기본값이 아닐 때만 붙인다 — 기존 런 이름과 호환을 지킨다
        if self.repeat_header != "on":
            parts.insert(0, "nohdr")
        if self.rewrite:
            parts.append("rw")
        if self.filter_mode != "off":
            parts.append(f"f{self.filter_mode[0]}")
        if self.reranker != "none":
            parts.append("rr")
        # 🔴 **label 에 실려야 한다** — `regress` 가 구성 비교를 `label()` 로 한다.
        # 빠지면 lane 을 깎은 런과 안 깎은 런이 **같은 구성**으로 회귀 판정된다 (D-052 의 재발 경로)
        if self.lane_filter != "off":
            parts.append(f"ln{self.lane_filter[0]}")
        if self.decompose:
            parts.append("dc")
        if self.dedup != "off":
            parts.append("dd")
        if self.mmr:
            parts.append(f"mmr{self.mmr_sim[0]}")
        if self.generate:
            parts.append("gen")
        return "+".join(parts)

    # ── 순서 규약 ───────────────────────────────────────────────────────
    def stage_order(self) -> list[str]:
        """**이 함수가 D-033 의 코드판이다.** 스펙은 무엇을 켤지만 정하고 순서는 못 정한다.

        🔴 `soft` 필터·분해·MMR·중복제거는 **전부 리랭커 뒤**다 —
        리랭커가 후보를 다시 채점해 순위를 처음부터 세우므로, 앞에 두면 그 효과가 사라진다.
        """
        out = []
        if self.validate_request:
            out.append("guard:request")
        if self.check_injection:
            out.append("guard:injection_query")
        # P0-8 capability gate — 항상 돈다(규칙 0 이면 RETRIEVE). rewrite·검색 앞 (P-067)
        out.append("query:plan")
        if self.rewrite:
            out.append("query:rewrite")
        out.append("query:resolve_filters")
        out.append(f"retrieve:{self.retriever}")
        if self.lane_filter == "exclude":
            # 🔴 **리랭커 앞이다.** 뒤에 두면 리랭커가 낸 top_k 에서 figure 를 빼는 것이라
            # 자리가 비기만 하고 표가 올라오지 않는다 — 가설이 측정되지 않는다
            out.append("retrieve:lane_exclude")
        if self.filter_mode == "hard":
            # 🔴 **검색 *뒤*다.** `[리뷰 후속 2026-09-15]` 전에는 여기가 검색 앞으로
            # 선언돼 있었는데 **구현은 `FilteredRetriever(검색기)`** — 검색기를 감싸서
            # **검색 결과를 걸러낸다.** 진짜 pre-filter(색인에서 후보를 줄이는 것)가 아니다.
            # ▲ 그래서 `overfetch`(기본 20배)가 부족하면 **정답이 걸러지기 전에 사라진다.**
            # D-033 의 요점(hard 는 리랭커 **앞**)은 그대로 지켜진다
            out.append("retrieve:filter_hard")
        if self.reranker != "none":
            out.append(f"rerank:{self.reranker}")
        # ── 여기부터 전부 리랭커 뒤 ──────────────────────────────────
        if self.lane_filter == "soft":
            out.append("post:lane_soft")
        if self.filter_mode == "soft":
            out.append("post:filter_soft")
        if self.dedup != "off":
            out.append(f"post:dedup_{self.dedup}")
        if self.decompose:
            out.append("post:decompose")
        if self.mmr:
            out.append("post:mmr")
        if self.generate:
            out.append("guard:injection_context")
            # 🔴 **§11 반출 관문.** `[09-21 실측]` 실행에는 있었는데 **선언에 없었다** —
            # `runner.py` 가 `injection_context` 와 `generate` 사이에서 무조건 돌리고
            # `BLOCK` 이면 생성을 건너뛴다. 선언에 없으면 *선언만 읽는 검사*가 이 관문을
            # 못 본다. 이 프로젝트에서 **선언 ≠ 실행**은 그 자체로 결함이다
            # (`test_pipeline_order.py` 머리말: 계약 테스트 138건이 같은 종류를 못 잡았다).
            # ▲ **조건이 없다** — 관문은 끌 수 없다. 끌 수 있으면 관문이 아니다
            out.append("guard:egress")
            out.append("generate")
            out.append("guard:grounding")
            out.append("guard:citation")     # F3-b — 인용 하나하나가 그 근거를 가리키나
            out.append("guard:completeness")  # F5 — 물은 만큼 답했나 (검색 탓/생성 탓 구분)
        return out

    def assert_order_valid(self) -> None:
        """순서가 규약을 지키는지 **실행 전에** 터뜨린다.

        지금은 `stage_order()` 가 순서를 만드니 항상 통과한다 —
        **그게 요점이다.** 나중에 누가 순서를 손으로 넘기려 하면 여기서 막힌다.
        """
        order = self.stage_order()
        rr = next((i for i, s in enumerate(order) if s.startswith("rerank:")), None)
        if rr is None:
            return
        for i, s in enumerate(order):
            if s.startswith("post:") and i < rr:
                raise ValueError(
                    f"순서 위반 (D-033): '{s}' 가 리랭커보다 앞에 있다. "
                    f"순위를 바꾸는 층은 리랭커 뒤여야 한다 — 앞에 두면 리랭커가 "
                    f"후보를 다시 채점해 **조용히 무효**가 된다 (실측: 통과 23 vs 29)")
            if s == "retrieve:lane_exclude" and i > rr:
                raise ValueError(
                    "순서 위반 (D-033): lane_exclude 가 리랭커 뒤에 있다. "
                    "후보를 없애는 층은 리랭커 앞이어야 한다 — 뒤에 두면 자리가 비기만 하고 "
                    "**그 자리를 다른 lane 이 채우지 않는다**")
            if s == "retrieve:filter_hard" and i > rr:
                raise ValueError(
                    f"순서 위반 (D-033): hard 필터가 리랭커 뒤에 있다. "
                    f"후보를 없애는 층은 앞이어야 리랭커가 버려질 후보를 채점하지 않는다")

    def as_dict(self) -> dict[str, Any]:
        return {**self.model_dump(), "_label": self.label(), "_order": self.stage_order()}
