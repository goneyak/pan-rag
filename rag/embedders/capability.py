"""런타임·모델이 **무엇을 할 수 있나**. 제약 그래프를 코드로 옮긴 것.

**왜 문서가 아니라 코드인가** — `embedding-survey.md` 에 제약 그래프를 그려두면
사람은 읽지만 Spec 은 안 읽는다. `Ollama + colbert` 같은 불가능 조합을 선언해도
**런타임에 가서야 터진다.** dry-run 이 미리 막아야 한다.

**두 층을 가른다**:

    RuntimeCapability   어떤 표현을 **낼 수 있나** (라이브러리가 정한다)
    ModelPolicy         이 모델이 **어떻게 불려야 하나** (모델이 정한다)

섞으면 "Ollama 에서 E5 를 쓸 때 prefix 를 붙이나" 같은 질문에 답할 수 없다.
"""

from __future__ import annotations

from enum import Enum

from rag.schema.document import StrictModel
from pydantic import Field


class Representation(str, Enum):
    """무엇을 내나. **셋은 서로 다른 물건이다** (`embedding-survey.md` C축)."""

    DENSE = "dense"          # 텍스트 하나 → 벡터 하나
    SPARSE = "sparse"        # 어휘 공간의 희소 가중치 {token: weight}
    COLBERT = "colbert"      # 토큰마다 벡터 — late interaction


# 🔴 **같은 모델명이 같은 벡터를 뜻하지 않는다.**
#
#     Ollama  qwen3-embedding:0.6b   639MB → Q8 급 양자화(GGUF)
#     Databricks  qwen3-embedding-0-6b   원본 정밀도(서버리스 GPU)
#
# 모델 카드 자체가 경고한다 — *low-bit cosine drift cascades through vector similarity*.
# 그래서 `EmbeddingResult` 가 **digest 와 precision 을 둘 다** 들고,
# 캐시 키와 검색 호환성 관문이 그 둘을 본다.
#
# **실무적 함의**: 양자화판으로 모델을 고르고 원본판으로 운영하면 **재측정이 필요하다.**
# `declared_max_input_tokens` vs `runtime_effective` 와 같은 성격이다 —
# **선언은 같은데 실체가 다르다.**


class PolicyStatus(str, Enum):
    """이 정책을 **어떻게 알았나.** 🔴 확인한 것과 읽은 것을 섞지 않는다.

    정책은 장식이 아니라 **dry-run 이 믿고 차단하는 근거**다. 검증 안 된 것이
    검증된 척하면 **틀린 prefix 정책으로 색인하고도 아무도 모른다.**
    """

    MEASURED = "measured"        # 우리가 직접 쟀다 — 지금은 bge-m3 하나뿐
    DOCUMENTED = "documented"    # 모델 카드·공식 문서 기반. **우리 코퍼스에서 안 재봤다**
    UNVERIFIED = "unverified"    # 추정. **기본값이다**


class Hosting(str, Enum):
    """어디서 도나. 🔴 **`api` 는 원문이 밖으로 나간다** (D-016)."""

    LOCAL = "local"              # 이 맥에서 돈다
    API = "api"                  # 외부 서비스 — **고객사 문서에는 별도 승인이 필요하다**


class Modality(str, Enum):
    """무엇을 입력으로 받나. **`visual` 은 우리 파이프라인 앞단을 통째로 우회한다.**"""

    TEXT = "text"                # Chunk.content → 벡터
    VISUAL = "visual"            # **페이지 이미지** → 벡터. 파싱·청킹을 안 거친다


class RuntimeCapability(StrictModel):
    """런타임 하나가 낼 수 있는 것. **라이브러리가 정하지 모델이 정하지 않는다.**

    실측(2026-09-14): bge-m3 는 셋을 다 내는 모델인데 **Ollama 경로로는 dense 만 나온다.**
    같은 모델이라도 런타임이 다르면 얻는 게 다르다 — 그래서 이 두 층을 갈랐다.
    """

    runtime_id: str
    representations: tuple[Representation, ...]
    supports_batch: bool = True
    #: 차원을 잘라 쓸 수 있나 — **Matryoshka 학습 모델에서만 합법이다**
    supports_dimension_truncation: bool = False
    #: 의존성이 없으면 여기 이유가 남는다. **조용히 빠지지 않는다**
    unavailable_reason: str | None = None


class ModelPolicy(StrictModel):
    """모델 하나를 **어떻게 불러야 하나.** 모델이 정하는 것이지 전역 규칙이 아니다.

    🔴 **prefix 는 모델마다 반대다** — bge-m3 는 붙이면 안 되고(실측: cosine 0.79),
    E5·Arctic 계열은 **붙여야 한다.** 전역 기본값을 두면 모델을 바꾸는 순간
    **조용히 틀린 기본값**이 된다 (D-023 되돌릴 조건).
    """

    model_key: str                       # "bge-m3" · "multilingual-e5-large" ...
    dimension: int | None = None         # None = 런타임에 물어본다
    #: 🔴 **붙여야 하는 모델은 빈 문자열이 틀린 값이다**
    document_prefix: str = ""
    query_prefix: str = ""
    prefix_required: bool = False        # True 인데 빈 값이면 dry-run 이 경고한다
    languages: tuple[str, ...] = ("multi",)   # "en" · "ko" · "multi"
    native_representations: tuple[Representation, ...] = (Representation.DENSE,)
    #: 모델 자체의 최대 입력. **런타임 실측값과 다를 수 있다** (D-021: 선언 8192 vs 실제 2048)
    declared_max_input_tokens: int | None = None
    matryoshka_dims: tuple[int, ...] = ()     # 비어 있으면 **차원을 자르면 안 된다**

    # ── 이 정책을 얼마나 믿을 수 있나 · 어디서 도나 · 무엇을 받나 ──────────
    policy_status: PolicyStatus = PolicyStatus.UNVERIFIED
    # 🔴 **기본이 `unverified` 다.** 등재만 하고 실측을 안 했으면 그렇다고 나와야 한다
    hosting: Hosting = Hosting.LOCAL
    modality: Modality = Modality.TEXT
    notes: str = ""


# ── 카탈로그 ────────────────────────────────────────────────────────────
# **여기 없는 모델도 쓸 수 있다** — 그때는 정책 미상으로 경고하고 기본값으로 간다.
# 목록을 "지원 모델 화이트리스트" 로 만들지 않는다 (쓰려면 코드를 고쳐야 하는 구조는 나쁘다).
#
# 🔴 **`policy_status` 를 먼저 본다.** 지금 `measured` 는 **bge-m3 하나뿐**이고
# 나머지는 전부 모델 카드 기반이다. 정책이 dry-run 의 차단 근거이므로
# 검증 안 된 것이 검증된 척하면 **틀린 prefix 로 색인하고도 아무도 모른다.**
_M, _D = PolicyStatus.MEASURED, PolicyStatus.DOCUMENTED

MODEL_POLICIES: dict[str, ModelPolicy] = {
    # ── 실측한 것 ────────────────────────────────────────────────────────
    "bge-m3": ModelPolicy(
        model_key="bge-m3", dimension=1024, languages=("multi", "ko", "en"),
        native_representations=(Representation.DENSE, Representation.SPARSE,
                                Representation.COLBERT),
        declared_max_input_tokens=8192, policy_status=_M,
        notes="실측 2026-09-14: prefix 붙이면 cosine 0.79 · Ollama 런타임 한도 "
              "2048(선언 8192) · norm 1.0 · Ollama 경로는 dense 만"),

    # ── 한국어 (로컬) ────────────────────────────────────────────────────
    "kure-v1": ModelPolicy(
        model_key="kure-v1", dimension=1024, languages=("ko",),
        declared_max_input_tokens=8192, policy_status=_D,
        notes="bge-m3 한국어 파인튜닝 — 차원·길이가 같아 인덱스 구조가 안 바뀐다. "
              "Ollama 공식 목록에는 없다"),
    "bge-m3-ko": ModelPolicy(
        model_key="bge-m3-ko", dimension=1024, languages=("ko",),
        declared_max_input_tokens=8192, policy_status=_D,
        notes="bge-m3 한국어 추가학습"),
    "snowflake-arctic-embed-l-v2.0-ko": ModelPolicy(
        model_key="snowflake-arctic-embed-l-v2.0-ko", dimension=1024, languages=("ko",),
        query_prefix="query: ", prefix_required=True,
        declared_max_input_tokens=8192, policy_status=_D,
        notes="▲ 선언은 8192 지만 **실학습 길이가 ~1,300 토큰** — 긴 청크 주의"),
    "koe5": ModelPolicy(
        model_key="koe5", dimension=1024, languages=("ko",),
        document_prefix="passage: ", query_prefix="query: ", prefix_required=True,
        declared_max_input_tokens=512, policy_status=_D,
        notes="E5-large 한국어 파인튜닝 — **컨텍스트 512** 라 짧은 청크 비교군"),

    # ── 다국어 (로컬) ────────────────────────────────────────────────────
    "qwen3-embedding-0.6b": ModelPolicy(
        model_key="qwen3-embedding-0.6b", dimension=1024, languages=("multi", "ko"),
        matryoshka_dims=(32, 64, 128, 256, 512, 768, 1024),
        declared_max_input_tokens=32768, policy_status=_M,
        notes="**실측 2026-09-14**(Ollama `qwen3-embedding:0.6b` · Q8_0 · 595.78M): "
              "런타임 한도 **4,096**(선언 32,768 의 1/8) · 자/토큰 **1.58**(bge-m3 는 1.79) · "
              "norm 1.0 · dim 1024. ▲ **bge-m3 와 다른 lane 을 선호한다** — "
              "같은 질문에서 qwen3 는 figure 를, bge-m3 는 prose·table 을 상위에 올렸다"
              "(정답 여부는 골든셋이 정한다). "
              "instruction-aware · MRL(32~1024) · Ollama 로 바로 받을 수 있어 비교 비용이 낮다. "
              "🔴 **Databricks 경로는 닫혀 있다**(2026-09-14 확인) — "
              "Unity Catalog `system.ai` 에 v1 READY 로 **보이지만** pay-per-token endpoint 는 404 이고, "
              "PT API 로 띄우려 하면 `Model ... is not currently enabled for this workspace`. "
              "**모델이 보이는 것과 쓸 수 있는 것이 다르다** — 여는 건 워크스페이스 관리자만 가능. "
              "🔴 **런타임마다 실체가 다르다** — Ollama 0.6b 는 639MB(Q8 급 양자화)이고 "
              "Databricks `databricks-qwen3-embedding-0-6b` 는 원본 정밀도다. "
              "▲ 2026-09-14 우리 워크스페이스(AWS·asia)에는 **그 endpoint 가 없다**(HTTP 404 "
              "ENDPOINT_NOT_FOUND) — 문서에는 지원 모델로 있으므로 리전·preview 활성화 문제로 **추정**"),
    "gte-multilingual-base": ModelPolicy(
        model_key="gte-multilingual-base", dimension=768, languages=("multi", "ko"),
        native_representations=(Representation.DENSE, Representation.SPARSE),
        declared_max_input_tokens=8192, policy_status=_D,
        notes="304M · dense+sparse 를 내는 bge-m3 의 대조군"),
    "multilingual-e5-large": ModelPolicy(
        model_key="multilingual-e5-large", dimension=1024, languages=("multi", "ko"),
        document_prefix="passage: ", query_prefix="query: ", prefix_required=True,
        declared_max_input_tokens=512, policy_status=_D,
        notes="🔴 prefix 필수. 한쪽만 붙이면 검색이 조용히 나빠진다"),
    "snowflake-arctic-embed-l-v2.0": ModelPolicy(
        model_key="snowflake-arctic-embed-l-v2.0", dimension=1024, languages=("multi", "ko"),
        query_prefix="query: ", prefix_required=True, policy_status=_D,
        notes="query 쪽 prefix 권장(공식)"),
    "jina-embeddings-v3": ModelPolicy(
        model_key="jina-embeddings-v3", dimension=1024, languages=("multi",),
        matryoshka_dims=(32, 64, 128, 256, 512, 768, 1024), policy_status=_D,
        notes="task adapter 로 query/passage 를 가른다 · Matryoshka 공식 지원"),
    "bge-large-en-v1.5": ModelPolicy(
        model_key="bge-large-en-v1.5", dimension=1024, languages=("en",),
        query_prefix="Represent this sentence for searching relevant passages: ",
        prefix_required=True, declared_max_input_tokens=512, policy_status=_D,
        notes="🔴 **영어 전용** — 한국어에 쓰지 않는다"),

    # ── 상용 API — 🔴 **원문이 밖으로 나간다** (D-016) ────────────────────
    "voyage-4-large": ModelPolicy(
        model_key="voyage-4-large", dimension=1024, languages=("multi", "ko"),
        matryoshka_dims=(256, 512, 1024, 2048),
        declared_max_input_tokens=32000, policy_status=_D, hosting=Hosting.API,
        notes="4-series 는 호환 임베딩 공간"),
    "voyage-context-4": ModelPolicy(
        model_key="voyage-context-4", dimension=1024, languages=("multi", "ko"),
        matryoshka_dims=(256, 512, 1024, 2048),
        declared_max_input_tokens=120000, policy_status=_D, hosting=Hosting.API,
        notes="🔴 **contextualized chunk embedding** — 청크를 독립이 아니라 주변 맥락과 "
              "함께 임베딩한다. 우리 enrich.py 가 하는 일을 모델이 한다 → 별도 실험축"),
    "embed-v4.0": ModelPolicy(
        model_key="embed-v4.0", dimension=1536, languages=("multi", "ko"),
        matryoshka_dims=(256, 512, 1024, 1536),
        declared_max_input_tokens=128000, policy_status=_D, hosting=Hosting.API,
        notes="Cohere · 텍스트/이미지 혼합 PDF 를 같은 공간에"),
    "gemini-embedding-2": ModelPolicy(
        model_key="gemini-embedding-2", dimension=3072, languages=("multi", "ko"),
        matryoshka_dims=(128, 256, 512, 768, 1536, 3072),
        declared_max_input_tokens=8192, policy_status=_D, hosting=Hosting.API,
        notes="Google · text/image/video/audio/PDF 통합 공간"),
    "text-embedding-3-large": ModelPolicy(
        model_key="text-embedding-3-large", dimension=3072, languages=("multi",),
        declared_max_input_tokens=8192, policy_status=_D, hosting=Hosting.API,
        notes="OpenAI · 차원 축소 지원"),
    "mistral-embed": ModelPolicy(
        model_key="mistral-embed", dimension=1024, languages=("multi",),
        policy_status=_D, hosting=Hosting.API, notes="Mistral · dim256/128 변종 있음"),
    "titan-embed-text-v2": ModelPolicy(
        model_key="titan-embed-text-v2", dimension=1024, languages=("en",),
        matryoshka_dims=(256, 512, 1024),
        declared_max_input_tokens=8192, policy_status=_D, hosting=Hosting.API,
        notes="AWS · ▲ 영어 최적화 명시"),

    # ── 시각 문서 — 🔴 **파이프라인 앞단을 통째로 우회한다** ──────────────
    # 입력이 `Chunk.content` 가 아니라 **페이지 이미지**다. B(모델) 교체가 아니라
    # A(런타임) + G(입력 원천)가 같이 바뀐다 — 같은 축에 놓으면 안 된다
    "jina-embeddings-v4": ModelPolicy(
        model_key="jina-embeddings-v4", dimension=2048, languages=("multi", "ko"),
        native_representations=(Representation.DENSE, Representation.COLBERT),
        matryoshka_dims=(128, 256, 512, 1024, 2048),
        declared_max_input_tokens=32768, policy_status=_D, modality=Modality.VISUAL,
        notes="텍스트로도 쓸 수 있지만 **멀티모달이 본체**다 · multi-vector · task adapter"),
    "colqwen2": ModelPolicy(
        model_key="colqwen2", dimension=128, languages=("multi", "ko"),
        native_representations=(Representation.COLBERT,),
        policy_status=_D, modality=Modality.VISUAL,
        notes="🔴 **PDF 페이지를 이미지 그대로 multi-vector 색인** — 파싱을 안 거친다. "
              "D-015(A 는 구조를, C 는 글자를 잃는다)의 세 번째 답"),
    "colpali": ModelPolicy(
        model_key="colpali", dimension=128, languages=("multi",),
        native_representations=(Representation.COLBERT,),
        policy_status=_D, modality=Modality.VISUAL,
        notes="ColQwen2 와 같은 계열 — 페이지 이미지 검색"),
    "voyage-multimodal-3.5": ModelPolicy(
        model_key="voyage-multimodal-3.5", dimension=1024, languages=("multi", "ko"),
        policy_status=_D, hosting=Hosting.API, modality=Modality.VISUAL,
        notes="문서 스크린샷 검색"),
}


def policy_for(model: str) -> ModelPolicy | None:
    """모델 이름에서 정책을 찾는다. 태그(`:latest`)·경로(`BAAI/`)를 벗겨 맞춘다.

    **못 찾으면 None** — 그것도 사실이다. 임의로 기본 정책을 씌우면
    prefix 필수 모델을 빈 값으로 돌리고도 아무도 모른다.
    """
    key = model.split("/")[-1].split(":")[0].lower()
    return MODEL_POLICIES.get(key)
