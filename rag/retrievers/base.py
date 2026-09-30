"""검색 부품의 계약. **이미 만들어진 artifact 를 검색한다 — 임베딩은 안 만든다.**

책임을 가르는 이유:

    Embedder   질의 텍스트 → 벡터      (prefix 정책이 여기 있다)
    Retriever  벡터 + 문서벡터 → 순위

섞으면 **질의에 prefix 를 붙이는 규칙이 두 곳**에 생기고, 한쪽만 고치면
색인과 질의가 어긋난 채로 조용히 나빠진다 (D-023).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

from rag.chunkers.base import ExecutionClass
from rag.schema.embedding import EmbeddingResult
from rag.schema.retrieval import RetrievalResult


class IncompatibleArtifact(RuntimeError):
    """질의 벡터와 문서 artifact 가 **같은 공간이 아니다.**

    🔴 **차원이 같아도 공간이 다를 수 있다** — bge-m3 와 KURE 는 둘 다 1024 차원인데
    벡터 공간이 다르다. 그대로 내적하면 **그럴듯한 숫자가 나오고 결과는 쓰레기다.**
    조용히 통과시키면 아무도 모른다.
    """


class RetrieverBase(ABC):
    retriever_id: str
    version: str = "1"
    execution_class: ExecutionClass = ExecutionClass.DETERMINISTIC

    #: 이 검색기가 다루는 표현. dense·sparse·colbert 는 **검색 구조가 통째로 다르다**
    representation: str = "dense"

    @abstractmethod
    def search(self, query_vector: list[float], top_k: int,
               config: dict[str, Any]) -> RetrievalResult:
        """질의 벡터로 Top-K 를 찾는다."""

    # ── 호환성 관문 ─────────────────────────────────────────────────────
    @staticmethod
    def check_compatible(doc_meta: list[EmbeddingResult],
                         query_meta: dict[str, Any], *,
                         not_applicable: tuple[str, ...] = ()) -> dict[str, Any]:
        """문서 artifact 와 질의가 **같은 공간인가.** 아니면 터뜨린다.

        검사하는 것 — 하나라도 어긋나면 점수가 의미를 잃는다:

        | 무엇 | 왜 |
        |---|---|
        | `model_digest` | 태그가 같아도 양자화가 다르면 다른 벡터다 (D-006) |
        | `dimension` | 🔴 **Matryoshka 절단이 섞이면 차원만 같고 공간이 다르다** |
        | `input_source`·`document_prefix` | 입력이 다르면 다른 벡터다 (D-023) |
        | `embedder_id` | 같은 모델이라도 런타임이 다르면 얻는 게 다르다 (실측) |

        반환값은 **진단 기록**이다 — 결과가 이상할 때 층을 가르는 재료.

        `not_applicable` — 그 질의 표현에 **뜻이 없는** 항목(learned sparse 질의의 `dimension`).
        "모른다"(`unchecked`)와 섞지 않고 따로 남긴다. 🔴 값을 지어내 통과시키지 않는다 (F01).
        """
        if not doc_meta:
            raise IncompatibleArtifact("문서 artifact 가 비었다")
        first = doc_meta[0]

        # 문서 artifact 내부부터 일관돼야 한다
        for field in ("model_digest", "precision", "dimension", "input_source",
                      "document_prefix", "embedder_id"):
            vals = {getattr(m, field) for m in doc_meta}
            if len(vals) > 1:
                raise IncompatibleArtifact(
                    f"문서 artifact 안에서 '{field}' 가 섞여 있다 — {sorted(map(str, vals))[:4]}")

        checks = {
            "model_digest": (first.model_digest, query_meta.get("model_digest")),
            "precision": (first.precision, query_meta.get("precision")),
            "dimension": (first.dimension, query_meta.get("dimension")),
            "embedder_id": (first.embedder_id, query_meta.get("embedder_id")),
        }
        weak: list[str] = []
        for name, (doc_v, q_v) in checks.items():
            if name in not_applicable:
                continue
            if doc_v is None or q_v is None:
                # 🔴 **조용히 통과시키지 않는다.** 모르면 "못 막았다" 를 진단에 남긴다 —
                # digest 가 None 이면 같은 이름 다른 양자화를 구분할 수 없다
                weak.append(name)
                continue
            if doc_v != q_v:
                raise IncompatibleArtifact(
                    f"질의와 문서가 다른 공간이다 — {name}: 문서 {doc_v!r} ≠ 질의 {q_v!r}. "
                    f"🔴 차원이 같아도 공간이 다르면 점수는 그럴듯하고 결과는 쓰레기다")

        return {
            # 🔴 **"검사했다" 를 값으로 남긴다** `[실측 2026-09-17]` — 이게 없으면
            # 관문을 안 부른 결과와 부르고 통과한 결과가 **구분되지 않는다.**
            # 실증: 다른 모델로 만든 질의 벡터로 `search()` 를 불러도 예외도 경고도 없이
            # 점수가 멀쩡하게 나왔고 `diagnostics` 는 `{}` 였다
            "compatibility_checked": True,
            "compatibility_unchecked": weak,   # 비어 있어야 정상이다
            "compatibility_not_applicable": list(not_applicable),
            "doc_model_id": first.model_id,
            "doc_model_digest": first.model_digest,
            "doc_precision": first.precision,
            "doc_embedder_id": first.embedder_id,
            "doc_dimension": first.dimension,
            "doc_input_source": first.input_source,
            "doc_document_prefix": first.document_prefix,
            "doc_normalized": first.normalized,
            "doc_count": len(doc_meta),
            **{f"query_{k}": v for k, v in query_meta.items()},
        }

    def _diag(self, config: dict[str, Any],
              children: "Sequence[RetrievalResult]" = (), **params: Any) -> dict[str, Any]:
        """결과에 실릴 진단. **두 가지를 반드시 남긴다.**

        ① 🔴 **호환성을 검사했나** — `check_compatible` 은 `search()` 안에서 자동으로
        불리지 않는다(질의 메타를 호출부만 안다). 그래서 **안 불렀다는 사실**을 남긴다.
        없으면 *"검사하고 통과"* 와 *"검사 안 함"* 이 같은 `{}` 로 보인다 `[실측 2026-09-17]`.

        ② 🔴 **이 부품의 튜닝값** — `soft_penalty=50` · `candidate_k=100` 은
        **앞 코퍼스의 골든셋에서 나온 값**이다("gold 15/17 이 top-70 안"). 생성자 기본값이라
        배선이 안 넘기면 **조용히 상속되고, 런 기록에 무엇을 썼는지 안 남는다.**
        ▲ `hybrid`·`mmr` 은 `metric` 문자열에 넣고 `filtered` 는 안 넣고 있었다 —
        **부품마다 규칙이 다르면 런끼리 비교가 안 된다.** 여기로 모은다.
        """
        d = dict(config.get("diagnostics") or {})

        # ③ 🔴 **내부 검색기의 판정을 버리지 않는다** `[실측 2026-09-17]`.
        # 래퍼가 `config` 만 보고 진단을 새로 만들면, 내부가 관문을 **돌려서 통과한**
        # 결과도 겉에서는 "안 쟀다" 로 보인다 — 침묵보다 나쁘다. **거짓 음성**이다.
        # ▲ 이걸 처음 잡은 테스트가 **잘못된 이유로 통과했었다** — 래퍼가 자기 기본값
        # `False` 를 넣은 것을 "판정이 있다" 로 읽었다. 통과가 곧 재고 있다는 뜻이 아니다
        checked = bool(d.get("compatibility_checked"))
        unchecked = list(d.get("compatibility_unchecked") or [])
        for c in children:
            cd = c.diagnostics or {}
            checked = checked or bool(cd.get("compatibility_checked"))
            unchecked += [u for u in (cd.get("compatibility_unchecked") or [])
                          if u not in unchecked]
            for k, v in (cd.get("retriever_params") or {}).items():
                d.setdefault("retriever_params", {}).setdefault(k, v)
            for k, v in cd.items():
                if k not in ("compatibility_checked", "compatibility_unchecked",
                             "retriever_params"):
                    d.setdefault(k, v)

        d["compatibility_checked"] = checked
        if unchecked or checked:
            d["compatibility_unchecked"] = unchecked
        if params:
            d.setdefault("retriever_params", {})[self.retriever_id] = params
        return d

    def _auto_check(self, doc_meta, config: dict[str, Any]) -> dict[str, Any]:
        """질의 메타(`config["query_meta"]`)가 있으면 **관문을 여기서 돌린다.**

        호출부가 넘기면 자동으로 막히고, 안 넘기면 `_diag` 가 *"안 쟀다"* 를 남긴다.
        🔴 **관문을 강제하지 않는 이유** — 질의 메타 없이 검색하는 경로(회귀·장난감)가
        있고, 그걸 막으면 사람들이 가짜 메타를 넘기기 시작한다. **침묵만 없앤다.**
        """
        qm = config.get("query_meta")
        if not qm:
            return dict(config.get("diagnostics") or {})
        merged = dict(config.get("diagnostics") or {})
        merged.update(self.check_compatible(doc_meta, qm))
        return merged

    @staticmethod
    def resolve_metric(declared: str | None, doc_normalized: bool | None) -> str:
        """어떤 거리로 재나. **"dense 는 항상 정규화" 를 가정하지 않는다.**

        정규화돼 있으면 `dot ≡ cosine` 이라 **싼 쪽(dot)** 을 쓴다.
        아니면 cosine 을 실제로 계산해야 한다 — 안 그러면 긴 벡터가 무조건 이긴다.
        """
        want = (declared or "cosine").lower()
        if want == "cosine" and doc_normalized:
            return "dot"          # 같은 값인데 연산이 싸다
        return want
