"""관문 — **막거나, 못 막으면 그 사실을 남긴다.**

    A2 `check_request`    질의 검증 — 검색을 태우기 전에 거른다
    A4·E6 `check_injection` 프롬프트 인젝션 — **질의보다 근거가 위험하다**
    F3·F4 `check_grounding` 답이 근거에 서 있나 — **그럴듯한 오답이 가장 비싸다**
    F5 `check_completeness` **물은 만큼 답했나** — 그리고 못 답한 것이 검색 탓인지
          생성 탓인지 **가른다**. `All@k` 는 검색만 잰다
    §11 `check_egress`     🔴 **근거가 밖으로 나가도 되나** — 다른 관문과 재는 것이 다르다.
          답이 맞나가 아니라 **무엇이 우리 손을 떠나나**를 본다. 되돌릴 수 없어서
          **기본이 BLOCK 이다** (선언이 없으면 막는다)
    F3-b `check_citations`  인용 **하나하나**가 맞나 — `grounding` 의 인용 검사는 집합 교집합이라
          느슨하다. 이쪽은 `[n]` 이 책임지는 구간의 숫자를 **그 근거에서만** 찾는다

🔴 **`egress` 를 뺀 나머지는 기본이 `WARN` 이다.** 차단은 비대칭이라(정상 요청도 죽는다)
확신이 있을 때만 한다. **`egress` 만 반대다** — 반출은 되돌릴 수 없으므로
*"모르면 통과"* 가 아니라 *"모르면 차단"* 이다 (전역 §4).
그리고 모든 관문이 `not_checked` 를 낸다 — **검사를 붙였다는 사실이 안전의 증거가 되면
그때부터 더 위험하다**(전역 §5 "예방과 감사를 구분한다").
"""

from rag.guards.base import Finding, GuardResult, Verdict          # noqa: F401
from rag.guards.citation import check_citations                     # noqa: F401
from rag.guards.completeness import check_completeness              # noqa: F401
from rag.guards.egress import DESTINATION_GENERATION, check_egress  # noqa: F401
from rag.guards.grounding import check_grounding                   # noqa: F401
from rag.guards.injection import check_injection                   # noqa: F401
from rag.guards.request import check_request                       # noqa: F401
