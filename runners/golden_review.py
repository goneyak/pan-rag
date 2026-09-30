#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────
# 이 파일은 **사본**이다. 정본은
#   infra/harness/ai/skills/tool-rag/scripts/golden_review.py
# 고칠 일이 생기면 정본을 고치고 여기로 다시 복사한다 — 여기서 고치면 갈라진다.
# 사본을 두는 이유: 이 프로젝트만 떼어내도 돌아야 한다.
# 들여온 날: 2026-09-15 (rag-kit v7 세션)
#
# 🔴 **갈라졌다 — 2026-09-21. 배포본만 고치기로 한 결정이다(사용자).**
#   정본(infra/harness/ai/skills/tool-rag/scripts)은 아직 안 고쳤다.
#   **재복사하면 아래 수정이 되돌아간다.**
#   갈라진 곳: 원본이 **쪽마다 별도 이미지 파일**인 코퍼스를 받는다(스캔본·슬라이드 내보내기).
#   앞 판은 `.pdf` 가 아니면 건너뛰어 **대조할 원본이 없는 대조 화면**이 됐다.
#   재복사 전에 이 블록을 읽고 정본에 먼저 반영한다.
# ─────────────────────────────────────────────────────────────────────────
"""층 6 — 골든셋을 **사람이 원본과 대조**하는 화면을 만든다.

    ./run.sh golden-review   # (pdf extra) \
        python golden_review.py --golden runs/cases_rag.jsonl \
        --docs data/docs.jsonl --raw data/raw --out review.html

왜 필요한가 — 골든셋을 만든 쪽이 검증까지 하면 계측기가 아니라 거울이 된다.
정답의 출처가 시스템 자신이면 회귀 검사이지 정확도 검사가 아니다(SKILL.md 층 6).
그래서 **파싱을 안 거친 원본**을 사람 눈앞에 놓는 것이 이 단계의 전부다.

설계 두 가지가 실제 시간을 가른다.

  ① **페이지 우선으로 접는다.** 문항 순서로 돌면 같은 페이지를 여러 번 다시 연다.
     문항이 걸린 고유 페이지 수만큼만 훑으면 끝난다.
  ② **확인이 두 종류다.** 섞으면 둘 다 놓친다.
       A. 조각 대조 — 파싱 텍스트가 원본과 같은가   → 파서 오독을 잡는다
       B. 정답 대조 — 초안 answer 가 맞는가          → 열·호 오독을 잡는다

근거를 무엇으로 보여주나 — 재료가 정한다. 없는 모드는 조용히 건너뛴다.

  | 원본        | 위치 정보        | 화면에 뜨는 것        |
  |-------------|------------------|-----------------------|
  | PDF         | `span_loc` 있음  | 그 페이지 렌더 이미지 |
  | 텍스트·MD   | —                | span 주변 원문 발췌   |
  | 없음/미상   | —                | span 텍스트만         |

`egress-guard` 훅은 `source/`·`observed/`·`corpus/` **읽기**를 막지만 **스크립트 실행은
예외**다. 이 스크립트가 원본을 직접 읽어도 걸리지 않는다 — 컨텍스트에 안 올리기 때문이다.

입력 스키마는 층 6 규약을 따르되 없는 필드는 전부 선택이다.
  필수  q · gold_docs · gold_spans
  선택  id · type · difficulty · answer · targets · judge_criteria · source · span_loc

`span_loc` 은 `gold_spans` 와 길이가 같은 배열이고 한 칸이 `"<doc_id> p.<번호> <유형>"`.
있으면 페이지 우선으로 접고, 없으면 문서 단위로 접는다.
"""
from __future__ import annotations
import argparse, base64, collections, html, json, pathlib, re, sys

# ── 판정 항목의 저장 키 접두 — 골든셋 파일명으로 갈라 다른 평가셋과 안 섞이게 한다
def store_key(golden: pathlib.Path) -> str:
    return "golden-review:" + re.sub(r"[^a-z0-9]+", "-", golden.stem.lower())


def load_jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def parse_loc(loc: str) -> tuple[str, int | None, str]:
    """'2026-02 p.11 table' → ('2026-02', 11, 'table'). 페이지가 없으면 None."""
    parts = loc.split()
    doc = parts[0]
    pg = None
    etype = ""
    for t in parts[1:]:
        if t.startswith("p.") and t[2:].isdigit():
            pg = int(t[2:])
        else:
            etype = t
    return doc, pg, etype


# ── 근거 화면 ①  PDF 페이지 렌더 ──────────────────────────────────────────
def _shown(entry) -> str:
    """화면에 적을 원본 표기. 쪽별 이미지면 파일 수로 줄인다."""
    if isinstance(entry, dict):
        return f"원본 쪽 이미지 {len(entry)}개"
    return str(entry or "원본 파일 미지정")


def render_pdf_pages(raw_dir: pathlib.Path, doc_files: dict, wanted: set,
                     out_dir: pathlib.Path, scale: float) -> dict:
    """(doc, page) 집합을 이미지로. pypdfium2 가 없으면 빈 dict 를 돌려주고 계속 간다."""
    try:
        import pypdfium2 as pdfium
    except ImportError:
        print("  ⚠ pypdfium2 없음 — 페이지 이미지를 건너뛴다 "
              "(uv sync --extra pdf 로 켠다)", file=sys.stderr)
        return {}
    out_dir.mkdir(parents=True, exist_ok=True)
    made = {}
    for doc, pg in sorted(wanted):
        entry = doc_files.get(doc, doc)

        # 🔴 **원본이 쪽마다 별도 이미지 파일인 코퍼스** `[2026-09-21]` —
        # 스캔본·슬라이드 내보내기가 그렇다. `docs.jsonl` 이
        # `{"doc_id": …, "pages": {"6": "…_s06.jpg"}}` 로 쪽→파일을 준다.
        # 앞 판은 `.pdf` 가 아니면 건너뛰어 **대조할 원본이 없는 대조 화면**이 됐다 —
        # 사람이 원본과 대조하라고 만든 화면인데 원본이 안 뜨면 존재 이유가 없다.
        if isinstance(entry, dict):
            name = entry.get(str(pg)) or entry.get(pg)
            if not name:
                continue
            src = raw_dir / name
            if not src.exists():
                continue
            dst = out_dir / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', doc)}_p{pg:03d}.jpg"
            if not dst.exists():
                # 이미 쪽 이미지라 **렌더링이 필요 없다.** 그대로 쓴다 —
                # 다시 인코딩하면 가뜩이나 낮은 해상도가 더 나빠진다
                dst.write_bytes(src.read_bytes())
            made[(doc, pg)] = dst
            continue

        f = raw_dir / entry
        if not f.exists() or f.suffix.lower() != ".pdf":
            continue                                  # PDF 도 이미지도 아니면 이 모드가 아니다
        dst = out_dir / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', doc)}_p{pg:03d}.jpg"
        if not dst.exists():                          # 이미 뜬 건 다시 안 뜬다 — 재실행이 싸다
            pd = pdfium.PdfDocument(f)
            if pg <= len(pd):
                pd[pg - 1].render(scale=scale).to_pil().convert("RGB") \
                    .save(dst, "JPEG", quality=82, optimize=True)
            pd.close()
        if dst.exists():
            made[(doc, pg)] = dst
    return made


# ── 근거 화면 ②  텍스트 원본에서 span 주변 발췌 ───────────────────────────
def text_excerpt(raw_dir: pathlib.Path, doc_files: dict, doc: str,
                 span: str, pad: int = 260) -> str:
    """PDF 가 아닌 원본에서 span 이 있는 자리를 앞뒤로 잘라 온다. 못 찾으면 빈 문자열."""
    f = raw_dir / doc_files.get(doc, doc)
    if not f.exists() or f.suffix.lower() in (".pdf",):
        return ""
    try:
        t = f.read_text(errors="replace")
    except Exception:
        return ""
    # 공백만 눌러서 찾는다 — 원문의 줄바꿈 때문에 놓치는 걸 막는다
    flat = re.sub(r"\s+", " ", t)
    i = flat.find(re.sub(r"\s+", " ", span)[:80])
    if i < 0:
        return ""
    return ("… " if i > pad else "") + flat[max(0, i - pad): i + len(span) + pad] + " …"


CSS = """
:root{--bg:#fbfaf8;--fg:#1c1a17;--dim:#6b6459;--ln:#e3ded5;--cd:#fff;
--ok:#1a7f5a;--fix:#b06a00;--no:#b3261e;--ac:#8a6d3b}
@media(prefers-color-scheme:dark){:root:not([data-theme=light]){DARKVARS}}
:root[data-theme=dark]{DARKVARS}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.65 -apple-system,BlinkMacSystemFont,"Pretendard","Apple SD Gothic Neo",sans-serif}
.wrap{max-width:1440px;margin:0 auto;padding:26px 20px 80px}
h1{font-size:21px;margin:0 0 4px}
.lead{color:var(--dim);margin:0 0 18px;font-size:14px}
.bar{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--ln);
padding:10px 0;margin-bottom:22px;z-index:9}
.pr{height:5px;background:var(--ln);border-radius:3px;overflow:hidden;margin-bottom:8px}
.pr i{display:block;height:100%;background:var(--ok);width:0;transition:width .2s}
.st{font-size:13px;color:var(--dim);display:flex;gap:14px;flex-wrap:wrap;align-items:center}
.st b{color:var(--fg)}
.tg{margin-left:auto;font:inherit;font-size:12px;padding:3px 10px;border:1px solid var(--ln);
background:transparent;color:var(--dim);border-radius:6px;cursor:pointer}
.tg:hover{border-color:var(--ac);color:var(--fg)}
nav{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px}
nav a{font-size:12px;padding:3px 8px;border:1px solid var(--ln);border-radius:5px;
color:var(--dim);text-decoration:none}
nav a:hover{border-color:var(--ac);color:var(--fg)}
.gp{margin:0 0 38px;border:1px solid var(--ln);border-radius:10px;background:var(--cd)}
.gh{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;
padding:15px 18px;border-bottom:1px solid var(--ln)}
.gh h2{font-size:17px;margin:0}.pn{color:var(--ac)}
.fn{margin:3px 0 0;font-size:12px;color:var(--dim);word-break:break-all}
.cnt{font-size:12px;color:var(--dim);white-space:nowrap}
.two{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr)}
@media(max-width:1100px){.two{grid-template-columns:1fr}}
.shot{border-right:1px solid var(--ln);padding:14px;background:var(--bg)}
@media(max-width:1100px){.shot{border-right:0;border-bottom:1px solid var(--ln)}}
.zw{position:sticky;top:96px;max-height:calc(100vh - 124px);overflow:auto;
border:1px solid var(--ln);border-radius:7px;background:#fff}
.zw img{display:block;width:100%;height:auto;cursor:zoom-in}
.zw.zm img{width:220%;max-width:none;cursor:zoom-out}
.zh{margin:7px 0 0;font-size:11.5px;color:var(--dim);text-align:center}
.chk{min-width:0}
.sec{padding:12px 18px 6px;font-size:12px;font-weight:600;border-top:1px solid var(--ln);
background:color-mix(in srgb,var(--ln) 22%,transparent)}
.sec em{font-style:normal;font-weight:400;color:var(--dim);margin-left:6px}
.bk{padding:13px 18px;border-top:1px solid var(--ln)}
.bh{display:flex;align-items:center;gap:7px;margin-bottom:7px;flex-wrap:wrap}
.tag{font-size:11px;padding:1px 7px;border-radius:4px;border:1px solid var(--ln);color:var(--dim)}
.tag.ty{background:var(--ln)}
.qid{font-size:14px}
.use{font-size:11px;color:var(--dim);margin-left:auto}
pre.sp,pre.ex{margin:0;padding:11px 13px;background:var(--bg);border:1px solid var(--ln);
border-radius:7px;font:12.5px/1.6 ui-monospace,SFMono-Regular,Menlo,monospace;
white-space:pre-wrap;word-break:break-all;overflow-x:auto}
pre.ex{color:var(--dim);margin-top:7px}
pre.ex b{color:var(--fg);background:color-mix(in srgb,var(--ac) 26%,transparent)}
.q{margin:0 0 9px;font-size:15.5px;font-weight:600}
.an{display:flex;gap:9px;padding:9px 12px;background:var(--bg);border:1px solid var(--ln);
border-radius:7px;margin-bottom:8px}
.an span{font-size:11px;color:var(--dim);white-space:nowrap;padding-top:2px}
.an b{font-weight:600;font-size:14px}
details{font-size:13px;color:var(--dim)}
summary{cursor:pointer;font-size:12px;padding:2px 0}
details p{margin:6px 0}
.lc{font-family:ui-monospace,Menlo,monospace;font-size:11.5px}
.jd{display:flex;gap:6px;margin-top:10px;align-items:center;flex-wrap:wrap}
.jd button{font:inherit;font-size:12.5px;padding:4px 12px;border:1px solid var(--ln);
background:transparent;color:var(--dim);border-radius:6px;cursor:pointer}
.jd button:hover{border-color:var(--ac)}
.jd button.on[data-v=ok]{background:var(--ok);border-color:var(--ok);color:#fff}
.jd button.on[data-v=fix]{background:var(--fix);border-color:var(--fix);color:#fff}
.jd button.on[data-v=no]{background:var(--no);border-color:var(--no);color:#fff}
.jd input{flex:1;min-width:190px;font:inherit;font-size:13px;padding:4px 9px;
border:1px solid var(--ln);border-radius:6px;background:var(--bg);color:var(--fg)}
.done{opacity:.5}
.out{margin-top:28px;border:1px solid var(--ln);border-radius:10px;background:var(--cd);padding:18px}
.out h3{margin:0 0 6px;font-size:15px}
.warn{margin:10px 0;padding:10px 13px;border-radius:7px;border:1px solid var(--no);
color:var(--no);font-size:13.5px;display:none}
textarea{width:100%;height:150px;font:12px/1.5 ui-monospace,Menlo,monospace;
border:1px solid var(--ln);border-radius:7px;background:var(--bg);color:var(--fg);padding:10px}
""".replace("DARKVARS",
"--bg:#14130f;--fg:#eae5dc;--dim:#9a9287;--ln:#2c2925;--cd:#1b1a16;"
"--ok:#4fbf90;--fix:#d99b2b;--no:#e5675c;--ac:#c9a86a")

JS = """
var TK=KEY+':theme';
try{var t0=localStorage.getItem(TK); if(t0) document.documentElement.dataset.theme=t0;}catch(e){}
document.getElementById('tt').onclick=function(){
  var r=document.documentElement, cur=r.dataset.theme;
  if(!cur) cur = matchMedia('(prefers-color-scheme:dark)').matches ? 'dark':'light';
  var nx = cur==='dark' ? 'light':'dark';
  r.dataset.theme=nx; try{localStorage.setItem(TK,nx)}catch(e){}
};
var S={}; try{S=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){S={}}
var ROWS=[].slice.call(document.querySelectorAll('.jd'));
function save(){try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}}
function paint(){
  var o=0,f=0,n=0,d=0;
  ROWS.forEach(function(r){
    var id=r.dataset.id, v=(S[id]||{}).v, m=(S[id]||{}).m||'';
    r.querySelectorAll('button').forEach(function(b){b.classList.toggle('on',b.dataset.v===v)});
    r.querySelector('input').value=m;
    r.closest('.bk').classList.toggle('done',v==='ok');
    if(v){d++; if(v==='ok')o++; else if(v==='fix')f++; else n++;}
  });
  document.getElementById('sd').textContent=d;
  document.getElementById('so').textContent=o;
  document.getElementById('sf').textContent=f;
  document.getElementById('sn').textContent=n;
  document.getElementById('pi').style.width=(ROWS.length?d/ROWS.length*100:0)+'%';
  document.getElementById('wn').style.display=n>=REVERT?'block':'none';
  document.getElementById('tx').value=JSON.stringify(S,null,1);
}
ROWS.forEach(function(r){
  var id=r.dataset.id;
  r.querySelectorAll('button').forEach(function(b){
    b.onclick=function(){S[id]=S[id]||{}; S[id].v = S[id].v===b.dataset.v?null:b.dataset.v;
      save(); paint();};
  });
  r.querySelector('input').oninput=function(){S[id]=S[id]||{}; S[id].m=this.value; save(); paint();};
});
document.querySelectorAll('.zw').forEach(function(w){w.onclick=function(){w.classList.toggle('zm')}});
paint();
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="골든셋 원본 대조 화면 생성")
    ap.add_argument("--golden", required=True, type=pathlib.Path, help="평가셋 jsonl")
    ap.add_argument("--docs", type=pathlib.Path,
                    help="doc_id → file_name 매핑 jsonl. 없으면 gold_docs 를 파일명으로 본다")
    ap.add_argument("--raw", type=pathlib.Path, help="원본 파일 폴더")
    ap.add_argument("--pages", type=pathlib.Path, help="렌더 이미지를 둘 곳 (기본 --raw 옆 pages/)")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("golden-review.html"))
    ap.add_argument("--scale", type=float, default=2.4, help="PDF 렌더 배율. 표 소수점이 읽혀야 한다")
    ap.add_argument("--revert-at", type=int, default=3,
                    help="'틀림' 이 몇 건이면 되돌릴 조건 경고를 띄우나")
    a = ap.parse_args()

    items = load_jsonl(a.golden)
    if not items:
        sys.exit("✗ 평가셋이 비었다")
    doc_files = {}
    if a.docs and a.docs.exists():
        for r in load_jsonl(a.docs):
            # `pages` 가 있으면 **쪽→파일** 매핑이다 (쪽마다 별도 이미지인 코퍼스).
            # 없으면 앞 판대로 단일 파일(PDF)
            key = r.get("doc_id") or r.get("id")
            doc_files[key] = r.get("pages") or r.get("file_name") or r.get("path")

    # ── 접기 단위 결정 — span_loc 이 있으면 (문서, 페이지), 없으면 (문서, None)
    # 위치 정보가 있나 — **길이 비교로 판정하지 않는다.** 앵커가 섞이면 길이가 안 맞고,
    # 그러면 위치가 있는데 없다고 판정해 페이지 접기와 원본 이미지가 통째로 빠진다.
    has_loc = any(i.get("span_loc") or i.get("gold_anchors") for i in items)
    groups: dict = collections.defaultdict(lambda: {"spans": {}, "anchors": {}, "items": []})

    def where(it) -> list[tuple]:
        """그 문항의 근거가 놓인 (문서, 페이지) 전부 — 인용과 앵커를 **둘 다** 센다.
        앵커만 있는 문항이 페이지 없이 접히면 원본 이미지가 안 붙는다."""
        w = [parse_loc(l)[:2] for l in (it.get("span_loc") or [])]
        w += [(x["doc"], x["page"]) for x in (it.get("gold_anchors") or [])]
        return w

    for it in items:
        qid = it.get("id") or it["q"][:14]
        spans, locs = it.get("gold_spans") or [], it.get("span_loc") or []
        for n, sp in enumerate(spans):
            if has_loc and n < len(locs):
                doc, pg, etype = parse_loc(locs[n])
            else:
                doc, pg, etype = ((it.get("gold_docs") or ["(문서 미상)"])[0], None, "")
            g = groups[(doc, pg)]
            g["spans"].setdefault(sp, {"etype": etype, "qids": [], "doc": doc})
            g["spans"][sp]["qids"].append(qid)
        # 앵커 — 표 근거는 문자열이 아니라 좌표다. 같은 좌표는 하나로 묶는다
        for anc in (it.get("gold_anchors") or []):      # `a` 는 argparse 네임스페이스다 — 가리면 안 된다
            key = (anc["doc"], anc["page"], anc["label"], tuple(anc.get("values") or []))
            g = groups[(anc["doc"], anc["page"])]
            g["anchors"].setdefault(key, {"a": anc, "qids": []})
            g["anchors"][key]["qids"].append(qid)
    for it in items:
        w = where(it)
        home = collections.Counter(w).most_common(1)[0][0] if w else \
               ((it.get("gold_docs") or ["(문서 미상)"])[0], None)
        groups[home]["items"].append(it)

    order = sorted(groups, key=lambda k: (k[0], k[1] if k[1] is not None else -1))

    # ── 근거 화면 재료 준비
    imgs = {}
    if a.raw and a.raw.exists():
        want = {(d, p) for d, p in order if p is not None}
        if want:
            imgs = render_pdf_pages(a.raw, doc_files, want,
                                   a.pages or a.raw.parent / "pages", a.scale)

    e = html.escape
    body, navs = [], []
    for doc, pg in order:
        g = groups[(doc, pg)]
        gid = re.sub(r"[^A-Za-z0-9]+", "-", f"{doc}-{pg}")
        label = f"{doc} p.{pg}" if pg is not None else doc
        navs.append(f'<a href="#g-{gid}">{e(label)}</a>')

        # 근거 — PDF 이미지 우선, 없으면 텍스트 발췌, 그것도 없으면 안내
        shot = ""
        if (doc, pg) in imgs:
            b64 = base64.b64encode(imgs[(doc, pg)].read_bytes()).decode()
            shot = (f'<div class="zw"><img loading="lazy" src="data:image/jpeg;base64,{b64}" '
                    f'alt="{e(label)} 원본"></div>'
                    f'<p class="zh">클릭하면 확대 · 다시 누르면 원래대로</p>')
        else:
            exs = []
            if a.raw:
                for sp in list(g["spans"])[:4]:
                    x = text_excerpt(a.raw, doc_files, doc, sp)
                    if x:
                        exs.append(f'<pre class="ex">{e(x)}</pre>')
            shot = ("".join(exs) if exs else
                    '<p class="zh">원본 화면 없음 — PDF 면 <code>--raw</code> 와 '
                    'pypdfium2 를, 텍스트면 <code>--raw</code> 를 준다</p>')

        body.append(
            f'<section class="gp" id="g-{gid}"><div class="gh"><div>'
            f'<h2>{e(doc)}{f" <span class=\'pn\'>p.{pg}</span>" if pg is not None else ""}</h2>'
            f'<p class="fn">{e(_shown(doc_files.get(doc)))}'
            f'{f" · <b>PDF 물리 페이지 {pg}</b>" if pg is not None else ""}</p></div>'
            f'<div class="cnt">{len(g["spans"])} 인용 · {len(g["anchors"])} 앵커 · {len(g["items"])} 문항</div></div>'
            f'<div class="two"><div class="shot">{shot}</div><div class="chk">')

        body.append('<div class="sec">A · 이 조각이 원본과 같은가'
                    '<em>다르면 파서 오독이다 — 숫자 · 소수점 · 쉼표 · 순서만 본다</em></div>')
        for n, (sp, meta) in enumerate(g["spans"].items()):
            body.append(
                '<div class="bk"><div class="bh">'
                + (f'<span class="tag">{e(meta["etype"])}</span>' if meta["etype"] else "")
                + f'<span class="use">{e(" ".join(dict.fromkeys(meta["qids"])))}</span></div>'
                  f'<pre class="sp">{e(sp)}</pre>'
                  f'<div class="jd" data-id="A:{gid}:{n}">'
                  '<button data-v="ok">일치</button><button data-v="fix">다름</button>'
                  '<input placeholder="다르면 원본이 뭐라고 돼 있는지"></div></div>')

        if g["anchors"]:
            body.append('<div class="sec">A-2 · 이 값들이 그 줄의 값인가'
                        '<em>앵커 — 표 근거는 문자열이 아니라 좌표로 잡는다. '
                        '첫 값이 정답이고 나머지는 그 줄을 특정하는 값이다</em></div>')
            for n, (key, meta) in enumerate(g["anchors"].items()):
                an = meta["a"]
                vals = " · ".join(f'<b>{e(v)}</b>' if i == 0 else e(v)
                                  for i, v in enumerate(an.get("values") or []))
                body.append(
                    '<div class="bk"><div class="bh">'
                    f'<span class="tag">{e(an.get("hit_type","앵커"))}</span>'
                    f'<span class="use">{e(" ".join(dict.fromkeys(meta["qids"])))}</span></div>'
                    f'<pre class="sp">{e(an["label"])}   →   {vals}</pre>'
                    f'<div class="jd" data-id="AN:{gid}:{n}">'
                    '<button data-v="ok">일치</button><button data-v="fix">다름</button>'
                    '<input placeholder="다르면 원본의 그 줄 값이 무엇인지"></div></div>')

        body.append('<div class="sec">B · 이 정답이 맞는가'
                    '<em>값 → 열 → 호 순서로 본다</em></div>')
        for it in g["items"]:
            qid = it.get("id") or it["q"][:14]
            det = []
            if it.get("judge_criteria"): det.append(f'<p>{e(it["judge_criteria"])}</p>')
            if it.get("targets"):        det.append(f'<p>{e(it["targets"])}</p>')
            if it.get("source"):         det.append(f'<p class="lc">{e(it["source"])}</p>')
            if it.get("span_loc"):       det.append(f'<p class="lc">{e(" / ".join(it["span_loc"]))}</p>')
            body.append(
                f'<div class="bk"><div class="bh"><b class="qid">{e(str(qid))}</b>'
                f'{f"<span class=\'tag ty\'>{e(it["type"])}</span>" if it.get("type") else ""}'
                f'{f"<span class=\'tag\'>{e(str(it["difficulty"]))}</span>" if it.get("difficulty") else ""}'
                f'<span class="use">{e(" · ".join(it.get("gold_docs") or []))}</span></div>'
                f'<p class="q">{e(it["q"])}</p>'
                + (f'<div class="an"><span>초안 정답</span><b>{e(str(it["answer"]))}</b></div>'
                   if it.get("answer") not in (None, "") else
                   '<div class="an"><span>초안 정답</span><b>— (답 없음 문항)</b></div>')
                + (f'<details><summary>판정 기준 · 근거 위치</summary>{"".join(det)}</details>' if det else "")
                + f'<div class="jd" data-id="B:{qid}">'
                  f'<button data-v="ok">맞음</button><button data-v="fix">고칠 것</button>'
                  f'<button data-v="no">틀림</button>'
                  f'<input placeholder="고칠 내용 · 틀린 이유"></div></div>')
        body.append("</div></div></section>")

    n_span = sum(len(groups[k]["spans"]) for k in order)
    n_anch = sum(len(groups[k]["anchors"]) for k in order)
    key = store_key(a.golden)
    doc = (
        '<!doctype html><html lang="ko"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{e(a.golden.stem)} 원본 대조</title><style>{CSS}</style></head><body><div class="wrap">'
        f'<h1>{e(a.golden.stem)} — 원본 대조</h1>'
        f'<p class="lead">문항 {len(items)}개가 <b>{len(order)}곳</b>에 걸려 있다. '
        '한 곳씩 훑으면 끝난다. 판정은 브라우저에 자동 저장된다.</p>'
        '<div class="bar"><div class="pr"><i id="pi"></i></div><div class="st">'
        f'<span>진행 <b id="sd">0</b>/<b>{n_span + n_anch + len(items)}</b></span>'
        '<span>일치 <b id="so">0</b></span><span>수정 <b id="sf">0</b></span>'
        '<span>불일치 <b id="sn">0</b></span>'
        '<button class="tg" id="tt">배경 전환</button></div>'
        f'<nav>{"".join(navs)}</nav></div>'
        + "".join(body)
        + '<div class="out"><h3>결과 회수</h3>'
          '<p class="lead">아래 JSON 을 복사해 넘기면 다음 단계로 간다.</p>'
          f'<div class="warn" id="wn"><b>되돌릴 조건 발동</b> — 불일치가 {a.revert_at}건 이상이다. '
          '고치고 넘어가지 말고 <b>재료 발췌부터</b> 다시 본다.</div>'
          '<textarea id="tx" readonly></textarea></div></div>'
        f'<script>var KEY={json.dumps(key)}, REVERT={a.revert_at};{JS}</script></body></html>')

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(doc)
    print(f"→ {a.out}  {a.out.stat().st_size/1e6:.1f} MB")
    print(f"   접기 단위 {len(order)}곳 · 판정 {n_span + n_anch + len(items)}개 "
          f"(인용 {n_span} + 앵커 {n_anch} + 문항 {len(items)}) · 원본 이미지 {len(imgs)}장")
    if not imgs and any(p is not None for _, p in order):
        print("   ⚠ 페이지 정보는 있는데 이미지가 0장이다 — --raw 경로와 pypdfium2 를 확인한다")
    return 0


if __name__ == "__main__":
    sys.exit(main())
