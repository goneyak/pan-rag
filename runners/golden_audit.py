#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────
# 이 파일은 **사본**이다. 정본은
#   personal/study-rag/test2/scripts/15_golden_audit.py
# 고칠 일이 생기면 정본을 고치고 여기로 다시 복사한다 — 여기서 고치면 갈라진다.
# 사본을 두는 이유: 이 프로젝트만 떼어내도 돌아야 한다.
# 들여온 날: 2026-09-15 (rag-kit v7 세션)
# ─────────────────────────────────────────────────────────────────────────
"""2단계 계측기 — 골든셋을 **감사**한다. 코퍼스·프로젝트에 독립이다.

    python 14_golden_audit.py --golden eval/golden/v2/queries.draft.jsonl \
        --lane databricks=data/parsed/databricks \
        --lane pypdf=data/parsed/pypdf \
        --lane qwen-vl=data/parsed/qwen-vl \
        --target-types '{"fact":8,"table":6}' --out audit.json

이 스크립트는 문항을 만들지도 고치지도 않는다. **구멍만 짚고 판정한다.**

일곱 가지를 잰다. 앞의 셋이 이 스크립트의 존재 이유다.

  1 스키마 정합성   기록과 채점기가 다른 자리를 찾는다
  2 span 실존       gold_span 이 코퍼스에 정말 있나
  3 **파서 독립성**  한 파서에서만 사는 span 은 **계측기가 그 파서에 종속됐다는 뜻**이다
  4 어휘 누출       질문이 정답 문장을 베꼈나 — 베끼면 검색이 아니라 문자열 매칭을 잰다
  5 출처 편중       한 문서가 절반을 넘으면 그 문서의 특성이 결론이 된다
  6 유형 배분       목표 대비. 목표를 안 주면 분포만 찍는다
  7 필수 유형       `답 없음` 과 `거짓 전제` 가 없으면 **기권을 영영 못 잰다**

⚠️ 3번을 왜 넣나 — 청크 ID 로 라벨하면 청킹을 바꾸는 순간 평가셋이 죽는다. 같은 이유로
**파서 산출 문자열로 라벨하면 파서를 바꾸는 순간 죽는다.** 파서 교체는 흔한 처방이므로
계측기가 자기 처방에 죽는다. 레인을 둘 이상 주면 그 종속을 수치로 보여준다.

판정 — BLOCK 이 하나라도 있으면 이 골든셋으로 측정하지 않는다.
"""
from __future__ import annotations
import argparse, collections, json, pathlib, re, statistics as st, sys, unicodedata

# ── span 매칭 규약 v2 — 파서 이식성을 위한 5단 정규화 ────────────────────
# ① 마크업 제거(구조화 파서는 표를 HTML 로 준다) ② NFKC ③ 대시 이형 접기
# ④ 가운뎃점 이형 접기 ⑤ 공백 제거.
# ⑤만 하던 v1 은 HTML 표 레인에서 span 을 대량으로 침묵 실패시켰다.
def norm(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s or "")
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[―—–‐-]", "-", s)
    s = re.sub(r"[·∙•‧]", "·", s)
    return re.sub(r"\s+", "", s)


# 답이 없어야 정상인 유형 — 이름은 프로젝트마다 다르므로 넓게 잡는다
NO_ANSWER = {"no_answer", "null", "unanswerable", "abstain"}
FALSE_PREMISE = {"false_premise", "false-premise", "counterfactual"}

# 질문에서 빼는 말 — 내용어가 아니라 말투다. 누출률을 부풀린다
STOP = {"알려줘", "보여줘", "뭐야", "얼마", "각각", "어떻게", "그대로", "순서대로",
        "기준으로", "있어", "나온", "건데", "인가요", "무엇", "어디", "언제", "이거",
        "그거", "관련", "대해", "대한", "정도", "때문", "라고", "하는", "되는"}


def load_jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def lane_load(d: pathlib.Path) -> list[dict]:
    """레인의 element 를 그대로 — 근거가 어느 구조에 놓였는지 되찾는 데 쓴다."""
    out = []
    for f in (sorted(d.glob("*.jsonl")) if d.is_dir() else [d]):
        for l in f.read_text().splitlines():
            if l.strip():
                out.append(json.loads(l))
    return out


def lane_blob(d: pathlib.Path) -> str:
    """한 파서 레인의 전 텍스트를 정규화해 한 덩어리로. span 부분일치 검사용."""
    files = sorted(d.glob("*.jsonl")) if d.is_dir() else [d]
    out = []
    for f in files:
        for l in f.read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            out.append(norm(r.get("text") or r.get("content") or ""))
    return "".join(out)


def leak_ratio(q: str, spans: list[str]) -> float:
    """질문의 내용어 중 정답 span 에 그대로 있는 비율(%).

    한계 — 형태소 분석을 안 한다. 한국어 어미·조사가 붙은 채로 세므로
    **실제보다 낮게** 나온다. 절대값이 아니라 문항 간 비교와 추세로 쓴다."""
    blob = norm(" ".join(spans))
    toks = [t for t in re.findall(r"[가-힣]{2,}|[A-Za-z]{3,}|\d[\d,.]*", q) if t not in STOP]
    if not toks:
        return 0.0
    return sum(1 for t in toks if norm(t) in blob) / len(toks) * 100


def main() -> int:
    ap = argparse.ArgumentParser(description="골든셋 감사 — 구멍을 짚고 판정한다")
    ap.add_argument("--golden", required=True, type=pathlib.Path)
    ap.add_argument("--lane", action="append", default=[], metavar="이름=경로",
                    help="파서 레인. 둘 이상 주면 파서 독립성을 잰다. 반복 지정")
    ap.add_argument("--parser-exempt-types", default="",
                    help="파서 독립성·span 실존에서 뺄 문항 유형(쉼표). "
                         "차트 근거처럼 한 레인만 뽑을 수 있는 층이 대상이다. "
                         "면제분은 판정에서 빠지되 개수와 유형을 출력에 남긴다 — "
                         "모집단을 안 적으면 전수 검사로 읽힌다")
    ap.add_argument("--targets", type=pathlib.Path,
                    help="목표·제약 정본(targets.json). **주면 아래 임계값을 여기서 읽는다** — "
                         "인자로 안 줘서 검사가 조용히 건너뛰던 자리다")
    ap.add_argument("--target-types", type=str,
                    help='유형별 목표 수 JSON(직접 지정). --targets 가 있으면 그쪽이 이긴다')
    ap.add_argument("--max-doc-share", type=float, default=50.0,
                    help="한 문서가 차지해도 되는 최대 비율(%%). 넘으면 WARN")
    ap.add_argument("--max-leak", type=float, default=15.0,
                    help="어휘 누출 중앙값 상한(%%). 넘으면 WARN")
    ap.add_argument("--out", type=pathlib.Path)
    a = ap.parse_args()

    items = load_jsonl(a.golden)
    if not items:
        sys.exit("✗ 평가셋이 비었다")

    # 목표 파일이 있으면 임계값을 거기서 읽는다 — 지시문(11_golden_brief)과 같은 정본이다
    T = json.loads(a.targets.read_text()) if a.targets and a.targets.exists() else {}
    C = {k: (v.get("value") if isinstance(v, dict) else v)
         for k, v in (T.get("constraints") or {}).items() if not k.startswith("_")}
    if T:
        a.max_leak = C.get("max_leak_median_pct", a.max_leak)
        a.max_doc_share = C.get("max_doc_share_pct", a.max_doc_share)
        if not a.target_types:
            a.target_types = json.dumps(T.get("axis_a_type", {}).get("targets") or {})
    lanes: dict[str, str] = {}
    lane_units: dict[str, list] = {}
    for spec in a.lane:
        if "=" not in spec:
            sys.exit(f"✗ --lane 형식은 이름=경로 다: {spec}")
        name, path = spec.split("=", 1)
        p = pathlib.Path(path)
        if not p.exists():
            sys.exit(f"✗ 레인 경로 없음: {p}")
        lanes[name] = lane_blob(p)
        lane_units[name] = lane_load(p)

    V: list[tuple[str, str, str]] = []          # (판정, 검사, 사유)
    R: dict = {"golden": str(a.golden), "n": len(items), "lanes": list(lanes)}
    print(f"■ 골든셋 감사  {a.golden}  {len(items)}문항"
          + (f" · 레인 {', '.join(lanes)}" if lanes else " · 레인 없음(span 검사 생략)"))

    # ── 1 스키마 정합성 ──────────────────────────────────────────────────
    print("\n[1] 스키마 정합성")
    miss_q = [i for i, it in enumerate(items) if not it.get("q")]
    no_type = [it.get("id", n) for n, it in enumerate(items) if not it.get("type")]
    # 답이 있어야 하는데 gold 가 없는 문항 — 채점 분모에서 조용히 빠진다
    orphan = [it.get("id", n) for n, it in enumerate(items)
              if not it.get("gold_docs") and it.get("type") not in NO_ANSWER | FALSE_PREMISE]
    # answerable 을 쓰면서 gold_docs 와 어긋난 문항 — 기록과 채점기가 다른 자리
    mism = [it.get("id", n) for n, it in enumerate(items)
            if "answerable" in it and bool(it["answerable"]) != bool(it.get("gold_docs"))]
    dup = [k for k, v in collections.Counter(
        it.get("id") for it in items if it.get("id")).items() if v > 1]
    for label, bad, level in (("q 누락", miss_q, "BLOCK"), ("id 중복", dup, "BLOCK"),
                              ("type 누락", no_type, "WARN"),
                              ("gold 없는 일반 문항", orphan, "BLOCK"),
                              ("answerable ↔ gold_docs 불일치", mism, "BLOCK")):
        if bad:
            V.append((level, "스키마", f"{label} {len(bad)}건 {bad[:6]}"))
            print(f"  {level:5} {label} {len(bad)}건  {bad[:6]}")
    if not (miss_q or dup or no_type or orphan or mism):
        print("  PASS  필수 필드 · id 유일 · gold 유무 정합")
    R["schema"] = {"orphan": orphan, "answerable_mismatch": mism, "dup_id": dup}

    # ── 2·3 span 실존과 파서 독립성 ──────────────────────────────────────
    exempt_types = {t.strip() for t in a.parser_exempt_types.split(",") if t.strip()}
    spans_all = [(it.get("id", n), s, it.get("type"))
                 for n, it in enumerate(items) for s in (it.get("gold_spans") or [])]
    spans = [(i, s) for i, s, t in spans_all if t not in exempt_types]
    exempt = [(i, s, t) for i, s, t in spans_all if t in exempt_types]
    R["n_spans"] = len(spans)
    if lanes and spans:
        print(f"\n[2] span 실존  ({len(spans)}개)")
        if exempt:
            et = sorted({t for _, _, t in exempt})
            print(f"        면제 {len(exempt)}개 · 유형 {', '.join(et)}"
                  f" · 문항 {sorted({i for i, _, _ in exempt})}")
            print("        → 차트 근거는 한 레인만 뽑는다. 파서 종속이 아니라 층 자체가 없는 것이다")
            R["parser_exempt"] = {"n": len(exempt), "types": et}
        alive: dict[str, set] = {}
        for name, blob in lanes.items():
            ok = {(i, s) for i, s in spans if norm(s) in blob}
            alive[name] = ok
            rate = len(ok) / len(spans) * 100
            lv = "PASS" if rate == 100 else ("WARN" if rate >= 90 else "BLOCK")
            if lv != "PASS":
                V.append((lv, "span 실존", f"{name} {len(ok)}/{len(spans)}"))
            print(f"  {lv:5} {name:14} {len(ok):>3}/{len(spans)}  {rate:5.1f}%")
            missing = [i for i, s in spans if (i, s) not in ok]
            if missing:
                print(f"        미검출 문항 {sorted(set(missing))[:8]}")
        R["span_alive"] = {k: len(v) for k, v in alive.items()}

        if len(lanes) >= 2:
            print(f"\n[3] 파서 독립성  — 레인 {len(lanes)}개 교차")
            universal = set.intersection(*alive.values())
            only_one = {n: len(v - set.union(*(alive[o] for o in alive if o != n)))
                        for n, v in alive.items()}
            u = len(universal) / len(spans) * 100
            lv = "PASS" if u >= 90 else ("WARN" if u >= 70 else "BLOCK")
            V.append((lv, "파서 독립성",
                      f"전 레인 공통 span {len(universal)}/{len(spans)} ({u:.0f}%)"))
            print(f"  {lv:5} 전 레인 공통 {len(universal)}/{len(spans)}  {u:5.1f}%")
            for n, c in sorted(only_one.items(), key=lambda kv: -kv[1]):
                if c:
                    print(f"        {n} 에서만 사는 span {c}개")
            print("        → 한 레인에만 사는 span 은 **그 파서 산출을 정답으로 굳힌 것**이다.")
            print("          파서를 바꾸면 그 문항이 죽는다. 원본 문장으로 다시 잡는다")
            R["parser_independence"] = {"universal": len(universal), "only_one": only_one}
    elif spans:
        print("\n[2·3] 레인이 없어 span 실존·파서 독립성을 못 잰다 — --lane 을 준다")
        V.append(("WARN", "span", "레인 미지정 — 미측정"))

    # ── 4 어휘 누출 ──────────────────────────────────────────────────────
    print("\n[4] 어휘 누출  — 질문이 정답 문장을 베꼈나")
    ls = [(it.get("id", n), leak_ratio(it["q"], it.get("gold_spans") or []))
          for n, it in enumerate(items) if it.get("gold_spans")]
    if ls:
        med = st.median([x for _, x in ls])
        lv = "PASS" if med <= a.max_leak else "WARN"
        V.append((lv, "어휘 누출", f"중앙값 {med:.1f}% (상한 {a.max_leak:.0f}%)"))
        print(f"  {lv:5} 중앙값 {med:5.1f}%  · 최대 {max(x for _, x in ls):5.1f}%"
              f"  · 0% {sum(1 for _, x in ls if x == 0)}건")
        for i, x in sorted(ls, key=lambda t: -t[1])[:4]:
            print(f"        높은 쪽  {i} {x:.0f}%")
        print("        → 형태소 분석을 안 하므로 **실제보다 낮게** 나온다. 추세로 쓴다")
        R["leak_median"] = round(med, 1)

    # ── 5 출처 편중 ──────────────────────────────────────────────────────
    print("\n[5] 출처 편중")
    dc = collections.Counter(d for it in items for d in (it.get("gold_docs") or []))
    tot = sum(dc.values()) or 1
    if dc:
        top, topn = dc.most_common(1)[0]
        share = topn / tot * 100
        lv = "PASS" if share <= a.max_doc_share else "WARN"
        V.append((lv, "출처 편중", f"{top} {share:.0f}% (상한 {a.max_doc_share:.0f}%)"))
        print(f"  {lv:5} 최대 {top} {share:.1f}%")
        for d, n in dc.most_common():
            print(f"        {d:12} {n:>3}회  {n/tot*100:5.1f}%")
        R["doc_share"] = {d: n for d, n in dc.items()}

    # ── 6 유형 배분 ──────────────────────────────────────────────────────
    print("\n[6] 유형 배분")
    tc = collections.Counter(it.get("type") or "(없음)" for it in items)
    tgt = json.loads(a.target_types) if a.target_types else None
    for t, n in tc.most_common():
        mark = ""
        if tgt and t in tgt:
            d = n - tgt[t]
            mark = "  목표 일치" if d == 0 else f"  목표 {tgt[t]} ({d:+d})"
            if d != 0:
                V.append(("WARN", "유형 배분", f"{t} {n} vs 목표 {tgt[t]}"))
        print(f"        {t:16} {n:>3}{mark}")
    if tgt:
        for t in tgt:
            if t not in tc:
                V.append(("WARN", "유형 배분", f"{t} 0건 (목표 {tgt[t]})"))
                print(f"        {t:16}   0  목표 {tgt[t]} (없음)")
    R["types"] = dict(tc)

    # ── 7 필수 유형 ──────────────────────────────────────────────────────
    print("\n[7] 필수 유형  — 없으면 기권을 영영 못 잰다")
    types = set(tc)
    req = set(C.get("required_types") or [])
    for label, group in (("답 없음", NO_ANSWER | ({"no_answer"} & req)),
                         ("거짓 전제", FALSE_PREMISE | ({"false_premise"} & req))):
        n = sum(tc[t] for t in types & group)
        lv = "PASS" if n else "BLOCK"
        if not n:
            V.append((lv, "필수 유형", f"{label} 0건"))
        print(f"  {lv:5} {label} {n}건")

    # ── 8 축 B · 근거 구조 분포 ──────────────────────────────────────────
    B = T.get("axis_b_evidence") or {}
    if B.get("target_share_pct"):
        print("\n[8] 근거 구조 분포  — 코퍼스를 대표하는가")
        # ⚠️ span_loc 에만 기대면 그 필드가 없는 옛 판본이 통째로 안 잡힌다.
        #    실제로 v1(문자열 span 51개)이 0 으로 세어져 축 B 수치가 v2 만 잰 값이 됐다.
        #    없으면 **코퍼스에서 직접 찾아** 그 조각의 유형을 쓴다.
        units = lane_units.get(next(iter(lane_units), None)) if lane_units else None
        ev, unresolved = collections.Counter(), 0
        for it in items:
            for an in (it.get("gold_anchors") or []):
                ev[an.get("hit_type", "table")] += 1
            locs = it.get("span_loc") or []
            for n, sp in enumerate(it.get("gold_spans") or []):
                if n < len(locs) and len(locs[n].split()) > 2:
                    ev[locs[n].split()[2]] += 1
                elif units:
                    t = next((u.get("type", "?") for u in units if norm(sp) in norm(u.get("text") or "")), None)
                    if t: ev[t] += 1
                    else: unresolved += 1
                else:
                    unresolved += 1
        tot = sum(ev.values()) or 1
        tol = B.get("tolerance_pct", 10)
        R["evidence_share"] = {k: round(v / tot * 100, 1) for k, v in ev.items()}
        for k, want in B["target_share_pct"].items():
            got = ev.get(k, 0) / tot * 100
            d = got - want
            lv = "PASS" if abs(d) <= tol else "WARN"
            if lv != "PASS":
                V.append((lv, "근거 구조", f"{k} {got:.0f}% (목표 {want}% ±{tol})"))
            print(f"  {lv:5} {k:14} {got:5.1f}%  목표 {want}% ±{tol}  ({d:+.0f}p)"
                  f"  · 코퍼스 {B.get('corpus_share_pct',{}).get(k,'—')}%")
        if unresolved:
            print(f"  ▲     구조를 못 정한 근거 {unresolved}건 — 이 코퍼스에서 안 잡힌다(분모에서 뺐다)")
        print("    → 근거가 한 구조에만 몰리면 그 구조의 특성이 곧 결론이 된다")

    # ── 9 앵커 규약 ──────────────────────────────────────────────────────
    if C.get("anchor_row_unique") or C.get("anchor_no_brackets"):
        print("\n[9] 앵커 규약")
        # 값 개수가 아니라 **행이 유일한가**를 본다. 기록은 12_golden_build 가 남긴다
        thin = [(it.get("id"), an["label"], "충돌")
                for it in items for an in (it.get("gold_anchors") or [])
                if an.get("row_unique") is False]
        unk = [(it.get("id"), an["label"])
               for it in items for an in (it.get("gold_anchors") or [])
               if "row_unique" in an and an.get("row_unique") is None]
        brk = [(it.get("id"), an["label"], v)
               for it in items for an in (it.get("gold_anchors") or [])
               for v in (an.get("values") or []) if re.search(r"[\[\](){}]", v)]
        for label, bad, why in (("행 충돌", thin, "그 행에만 걸리지 않는다 — 다른 행 값으로도 통과한다"),
                                ("값에 괄호", brk, "파서 표기다 — 이식성이 86% → 50% 로 떨어진다")):
            lv = "PASS" if not bad else "WARN"
            if bad:
                V.append((lv, "앵커 규약", f"{label} {len(bad)}건"))
            print(f"  {lv:5} {label:14} {len(bad)}건" + (f"  {bad[:3]}" if bad else ""))
            if bad:
                print(f"        → {why}")
        if unk:
            print(f"  ○     행 유일성 미검사   {len(unk)}건 — 평문 레인에서 조립됐다(표 구조 없음)")
            print(f"        → 통과가 아니라 **안 잰 것**이다. 구조화 레인으로 다시 조립해 확인한다")

    # ── 판정 ─────────────────────────────────────────────────────────────
    blocks = [v for v in V if v[0] == "BLOCK"]
    warns = [v for v in V if v[0] == "WARN"]
    print("\n" + "─" * 62)
    verdict = "BLOCK" if blocks else ("WARN" if warns else "PASS")
    print(f"■ 판정  {verdict}   (BLOCK {len(blocks)} · WARN {len(warns)})")
    for lv, k, why in blocks + warns:
        print(f"  {lv:5} [{k}] {why}")
    if blocks:
        print("\n  → BLOCK 이 있다. **이 골든셋으로 측정하지 않는다.** 먼저 고친다")
    elif warns:
        print("\n  → 측정은 가능하다. 다만 WARN 을 결론에 조건으로 적는다")
    R["verdict"] = verdict
    R["findings"] = [{"level": l, "check": k, "why": w} for l, k, w in V]

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(R, ensure_ascii=False, indent=1))
        print(f"\n→ {a.out}")
    return 2 if blocks else 0


if __name__ == "__main__":
    sys.exit(main())
