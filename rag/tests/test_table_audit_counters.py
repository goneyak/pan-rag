"""표 감사 카운터 — **가짜 손실을 만들지 않는다** (C-5 · C-7).

🔴 **왜 필요한가** `[09-22 실측]` — 둘 다 *"손실이 없는데 손실로 찍는"* 결함이었다.
감사가 거짓 양성을 내면 **진짜 손실이 그 안에 묻힌다.**

▲ 이 테스트는 `runners/tables.py` 의 **판정 규칙**만 본다. 러너 전체를 돌리지 않는다 —
그 파일은 최상위에서 코퍼스를 읽는다(import 가 곧 실행이다 · C1).
"""
from __future__ import annotations

import re

# 러너와 같은 정규식을 여기 둔다 — 러너를 import 하면 코퍼스를 읽는다
TAG_TD = re.compile(r"<t[hd][\s>]", re.I)
TAG_TH = re.compile(r"<th[\s>]", re.I)

HTML = ('<table><thead><tr><th>구분</th><th class="x">값</th></tr></thead>'
        '<tbody><tr><td>A</td><td colspan="2">1</td></tr></tbody></table>')


def test_thead_를_셀로_세지_않는다():
    """🔴 C-5 — `<t[hd][^>]*>` 는 `<thead>` 에 걸려 원본 셀을 **+1** 로 셌다.

    그 탓에 `<thead>` 가 있는 표마다 손실이 없는데 *"셀 22→21"* 로 찍혔다(6쪽 5/10 표).
    """
    assert len(TAG_TD.findall(HTML)) == 4        # th 2 + td 2
    assert len(TAG_TH.findall(HTML)) == 2        # <thead> 는 th 가 아니다
    assert not TAG_TH.findall("<thead>")


def test_속성이_붙은_셀은_여전히_센다():
    """경계를 좁히다 진짜 셀을 놓치면 안 된다 — `<td colspan=2>` · `<th class=x>`."""
    assert len(TAG_TD.findall('<td colspan="2">')) == 1
    assert len(TAG_TD.findall("<th class='x'>")) == 1
    assert len(TAG_TD.findall("<td>")) == 1


def _num_loss(src: int, out: int) -> bool:
    """러너의 판정과 같은 규칙. **증가는 손실이 아니다** (C-7)."""
    return out < src


def test_숫자가_늘어난_것은_손실이_아니다():
    """🔴 C-7 — 전엔 `!=` 라 증가도 손실이었다.

    `<th rowspan="2">'24년 Total</th>` 이 아래 행으로 복제되면 숫자가 는다.
    38쪽 48개 표에서 잡힌 4건이 **전부 증가**였고 실제 감소는 **0** 이었다.
    """
    assert not _num_loss(80, 82)     # rowspan 전파로 복원
    assert not _num_loss(80, 80)
    assert _num_loss(80, 79)         # 줄어든 것만 손실이다


# ── P0-6 ③ — 셀 숫자 손실과 caption 을 **갈라** 센다 ──────────────────────────────────────
from rag.chunkers.table_text import cell_numbers, caption_status, serialize

KARI_LIKE = ('<table><caption>1단계(\'10.3~\'15.7) 개발 단계</caption>'
             '<colgroup><col style="width:33.3%"/></colgroup>'
             '<tr><th>구분</th><th>2022</th></tr><tr><td>A</td><td>1,500</td></tr></table>')
BR_LIKE = '<table><tr><th>3,320<br>2,325<br>24</th><td>x</td></tr></table>'


def test_셀_숫자는_caption_과_속성_숫자를_세지_않는다():
    """`[2026-09-29 실측]` kari 31→22 · 43→37 은 전부 `<caption>` 의 날짜였다 — 분모에 caption 이 들어
    "숫자 손실" 로 찍혔다. 셀 본문의 숫자만 센다."""
    assert cell_numbers(KARI_LIKE) == ["2022", "1,500"]


def test_caption_상태_세_갈래():
    assert caption_status(KARI_LIKE, serialize(KARI_LIKE)) == "kept"         # ⑥b 뒤 — 첫 줄에 실린다
    assert caption_status(KARI_LIKE, "구분 | 2022\nA | 1,500") == "dropped"    # ⑥b 전 직렬화 모양
    assert caption_status("<table><tr><td>1</td></tr></table>", "1") == "none"


def test_br_접합은_셀_숫자_집합_차이로_잡힌다():
    """`3,320<br>2,325<br>24` → `3,3202,32524` 는 개수가 줄지만 값이 **붙은** 것이다.
    원문 셀 숫자 집합과 직렬화 숫자 집합의 차이로 드러나야 한다."""
    import re
    NUM = re.compile(r"\d[\d,.]*")
    src = set(cell_numbers(BR_LIKE))
    assert src == {"3,320", "2,325", "24"}
    # 접합된 직렬화(⑥a 이전 동작)는 집합 차이로 드러난다
    assert src - set(NUM.findall("3,3202,32524 | x")) == src
    # ⑥a 뒤 실제 직렬화는 전부 보존한다
    assert src - set(NUM.findall(serialize(BR_LIKE))) == set()
