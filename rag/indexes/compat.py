"""artifact 와 **재생성된 청크**가 같은 구성에서 나왔는지 확인한다.

🔴 **왜 필요한가** `[09-21 실측]` — `eval_run.load_index()` 는 벡터를 artifact 에서 읽고
청크는 `chunk_probe.probe()` 로 **다시 만든다.** 청크 구성은 `RAGKIT_TABLE_CHUNKER`·
`RAGKIT_REPEAT_HEADER` 가 정하고 artifact 이름은 `RAGKIT_INDEX_RUN` 이 정하는데,
**둘은 서로를 모른다.** 어긋나면 `chunk_id` 가 안 맞아 조인이 비고,
그 결과가 **에러가 아니라 "검색 실패"로 위장한다** — 하루치 실험 해석이 통째로 오염된다.

여기서 막는 것은 딱 하나다.

    artifact 가 가진 chunk_id  ⊆  재생성된 chunk_id

▲ **부분 불일치도 실패시킨다.** `0/100` 뿐 아니라 `99/100` 도 세우지 않으면
같은 결함이 축소판으로 남아 **점수는 멀쩡해 보인다**.

▲ **이 모듈이 하지 않는 것** — 구성 추론·`provenance` 확장·색인 이름 규칙 손질.
그건 별건 B·C 다. 여기는 *"잘못된 조합이 검색 실패로 위장하지 못하게"* 만 한다.

▲ **환경변수 이름은 여기 없다.** `rag/` 는 라이브러리 층이라 축의 이름을 몰라야 한다
(`test_identity_axes` 가 지킨다). *어느 손잡이를 맞춰야 하나* 는 CLI 층이 `hint` 로 준다.
"""
from __future__ import annotations

from collections.abc import Iterable


class IndexCompatibilityError(RuntimeError):
    """artifact 의 청크와 재생성된 청크가 어긋났다. **구성 불일치**다."""


def check_chunk_compatibility(
    artifact_ids: Iterable[str],
    generated_ids: Iterable[str],
    *,
    index_run: str,
    edition: str,
    sample: int = 5,
    hint: str = "",
) -> None:
    """artifact 의 chunk_id 가 전부 재생성 청크에 있는지 본다. 없으면 **선다**.

    Args:
        artifact_ids: `embedding_results.jsonl` 이 선언한 chunk_id.
        generated_ids: 지금 구성으로 다시 조립한 청크의 chunk_id.
        index_run: 읽고 있는 artifact 접두어. 메시지에 싣는다.
        edition: 판본(레인) 이름. 메시지에 싣는다.
        sample: 메시지에 보일 누락 id 개수.
        hint: **무엇을 맞춰야 하나.** 축 이름은 CLI 층이 안다 — 여기서 짓지 않는다.

    Raises:
        IndexCompatibilityError: artifact id 중 하나라도 재생성분에 없을 때.
    """
    art = set(artifact_ids)
    gen = set(generated_ids)
    missing = art - gen
    if not missing:
        return

    shown = sorted(missing)[:sample]
    more = f" … 외 {len(missing) - len(shown)}건" if len(missing) > len(shown) else ""
    raise IndexCompatibilityError(
        f"색인 구성 불일치 — artifact 의 청크를 지금 구성으로 재현하지 못했다.\n"
        f"  index run        {index_run} · 판본 {edition}\n"
        f"  artifact 청크    {len(art)}\n"
        f"  재생성 청크      {len(gen)}\n"
        f"  맞춘 것          {len(art) - len(missing)}/{len(art)}\n"
        f"  못 맞춘 id       {shown}{more}\n"
        + (f"  → {hint}\n" if hint else "")
        + f"  ▲ 이걸 막지 않으면 조인이 비어 **검색 실패로 위장**한다")


def check_chunk_content(
    artifact_rows: Iterable[dict],
    generated: dict,
    *,
    index_run: str,
    edition: str,
    sample: int = 5,
    hint: str = "",
) -> None:
    """artifact 가 **임베딩한 문자열** = 지금 재생성한 청크가 만드는 문자열인지 본다 (P0-2 2b).

    🔴 **chunk_id 가 맞아도 본문은 다를 수 있다** `[실측 2026-09-28]` — R4(`both`·헤더 on)
    artifact 에 `repeat_header=off` 로 재생성하면 **id 100/100 일치 · 본문 34/100 일치**였다.
    `check_chunk_compatibility` 는 이걸 통과시키고, 그러면 **on 의 벡터에 off 의 본문**이 붙어
    채점(`match_evidence`)이 다른 텍스트를 본다. 에러가 아니라 점수로 위장한다.

    대조는 `input_hash` 로 한다 — 임베더가 **실제로 모델에 보낸 문자열**의 해시다
    (`document_prefix` + 원천 텍스트). provenance 에 청커 축이 없는 옛 artifact 도 이걸로 잡힌다.

    Args:
        artifact_rows: `embedding_results.jsonl` 의 행(dict). `chunk_id`·`input_hash`·
            `input_source`·`document_prefix` 를 읽는다.
        generated: chunk_id → 재생성된 `Chunk`.

    Raises:
        IndexCompatibilityError: 본문이 하나라도 다르거나, **대조할 수 없는** 행이 있을 때.
            모르는 `input_source` 는 통과가 아니라 실패다 — 못 잰 것을 맞다고 하지 않는다.
    """
    from rag.schema.embedding import input_hash

    rows = list(artifact_rows)
    bad: list[str] = []
    unverifiable: list[str] = []
    for r in rows:
        c = generated.get(r["chunk_id"])
        if c is None:
            continue                     # id 누락은 check_chunk_compatibility 의 몫이다
        src = r.get("input_source", "content")
        if src == "content":
            text = c.content
        elif src == "content_raw" and c.content_raw is not None:
            text = c.content_raw
        else:
            unverifiable.append(f"{r['chunk_id']}({src})")
            continue
        if input_hash(f"{r.get('document_prefix') or ''}{text}") != r["input_hash"]:
            bad.append(r["chunk_id"])

    if unverifiable:
        raise IndexCompatibilityError(
            f"색인 본문을 대조할 수 없다 — {index_run} · {edition}: "
            f"{unverifiable[:sample]} (총 {len(unverifiable)}건). "
            f"원천 텍스트를 재생성 청크에서 만들 수 없는 input_source 다")
    if not bad:
        return
    shown = sorted(bad)[:sample]
    more = f" … 외 {len(bad) - len(shown)}건" if len(bad) > len(shown) else ""
    raise IndexCompatibilityError(
        f"색인 본문 불일치 — chunk_id 는 맞는데 **임베딩한 문자열이 다르다.**\n"
        f"  index run        {index_run} · 판본 {edition}\n"
        f"  본문 일치        {len(rows) - len(bad)}/{len(rows)}\n"
        f"  다른 id          {shown}{more}\n"
        + (f"  → {hint}\n" if hint else "")
        + f"  ▲ 이걸 막지 않으면 **다른 본문으로 채점**하고 점수는 멀쩡해 보인다")


def check_no_duplicate_chunk_ids(
    seen_ids: Iterable[str],
    new_ids: Iterable[str],
    *,
    index_run: str,
    edition: str,
    sample: int = 5,
) -> None:
    """이미 적재한 청크와 지금 판본의 청크가 **같은 id 를 쓰면 선다** (P0-4a L2).

    🔴 **왜 필요한가** `[2026-09-29 실측]` — `corpus/parsed/` 에 같은 `document_id` 의 레인이
    둘 있다(databricks 파싱본과 사람이 정정한 `-r2`). `chunk_id` 는 `{document_id}::e{n}` 이라
    두 레인이 **똑같은 id** 를 낸다. `load_index()` 가 `by_id[c.chunk_id] = c` 로 이어붙이면
    뒤 레인이 앞 레인을 **에러 없이 덮어쓴다** — 벡터는 둘 다 남고 청크는 하나만 남아
    조인이 반쯤 빈다. 지금은 R4 색인이 r2 하나라 안 터지지만, 두 레인을 한 런에 색인하는
    순간 터질 자리다.

    ▲ **이건 fusion 이 아니다.** 두 벌은 따로 색인하고 따로 잰다(RUNBOOK §2). 한 런에서 합칠
    규칙은 P0-4b 가 근거를 잰 뒤 정한다 — 그 전까지는 여기서 멈추는 게 맞다.
    """
    seen = set(seen_ids)
    dup = sorted(i for i in new_ids if i in seen)
    if not dup:
        return
    shown = dup[:sample]
    more = f" … 외 {len(dup) - len(shown)}건" if len(dup) > len(shown) else ""
    raise IndexCompatibilityError(
        f"같은 chunk_id 가 두 판본(레인)에서 나왔다 — 뒤 레인이 앞 레인을 덮어쓰게 된다.\n"
        f"  index run        {index_run} · 판본 {edition}\n"
        f"  겹친 청크        {len(dup)}\n"
        f"  예               {shown}{more}\n"
        f"  → 같은 document_id 의 레인 둘을 한 런에 넣었다. 두 벌은 **따로 색인·따로 평가**한다"
        f" (RUNBOOK §2). 한 런에서 합치는 규칙은 P0-4b 다\n"
        f"  ▲ 이걸 막지 않으면 청크 절반이 사라진 채 **점수는 멀쩡해 보인다**")

