"""부품판 한 장 — **어디가 끼울 수 있고 어디가 붙어 있나.**

`run.sh check` 는 *"이 Spec 으로 무엇이 도나"* 를 본다. 이 파일은 그 앞의 질문을 본다:
**종류마다 구현이 몇 개고, Spec 이름만 바꿔서 교체되나, 아니면 코드를 고쳐야 하나.**

🔴 **판정 근거는 `registry` 뿐이다.** `load_builtins()` 가 도달하는 종류만 Spec 으로 갈린다.
도달 못 하는 것은 `wiring.py` 가 손으로 조립한다 — 구현이 있어도 **교체하려면 코드를 고친다.**

Spec 도 무거운 의존성도 필요 없다. 판만 본다.
"""
from __future__ import annotations

import re

from _boot import ROOT                                            # noqa: F401,E402

from rag import registry  # noqa: E402
from rag.stages import STAGES  # noqa: E402



def declared(kind: str) -> list[tuple[str, str]]:
    """소스에 `@registry.register("<kind>", ...)` 로 **선언된** 구현과 그것이 사는 모듈.

    🔴 **폴더의 파일 수를 세지 않는다** — 한 폴더에 여러 종류가 살고, 틀(`base`)과
    부품이 섞여 있다. 세면 `enricher` 가 `chunkers/` 전체를 세서 **거짓 수를 낸다.**
    선언을 세는 것만이 "그 종류의 구현이 몇 개인가" 에 정확히 답한다.
    """
    pat = f'@registry.register("{kind}"'
    out = []
    for f in (ROOT / "rag").rglob("*.py"):
        if "__pycache__" in f.parts:
            continue
        for line in f.read_text().splitlines():
            if pat in line:
                mod = ".".join(f.relative_to(ROOT).with_suffix("").parts)
                out.append((line.split('"')[3], mod))
    return sorted(out)


def load_path(mod: str) -> str | None:
    """이 모듈이 `load_builtins()` 의 사정권에 있나. **없으면 Spec 으로 못 간다.**"""
    return next((b for b in registry._BUILTIN_MODULES if mod.startswith(b)), None)


# ── 의존성이 "없다" 와 "이 명령 환경에만 없다" 를 가른다 ────────────────────
# 🔴 **이 상태판은 일부러 가벼운 환경에서 돈다** — `run.sh` 의 `parts` 줄은
# `pydantic`·`pyyaml` 만 깐다. 그래서 `pypdf`·`bs4`·`databricks-sdk` 가 늘 없고,
# 그걸 그대로 "적재 실패" 로 찍으면 **사용자에게 없는 구멍을 보고한다.**
# 실제로는 그 부품을 쓰는 명령이 **자기 환경에 깐다** — `run.sh` 가 명령마다 extras 를 선언한다(`pyproject.toml`).
# ⇒ 선언을 읽어서 *"내 환경에만 없다"* 와 *"아무도 안 깐다"* 를 가른다.
#
# 🔴 **이걸 안 가른 탓에 실제로 두 번 오진했다** `[2026-09-28]` —
# *"PDF 파서 없음"* · *"PDF 를 들고 오면 §2 에서 막힌다"*. 둘 다 거짓이었다.
# `./run.sh parse` 는 extras `databricks,html,pdf` 를 갖는다.

#: import 이름 ≠ 배포 이름인 것. `pyproject.toml` 은 **배포 이름**을 쓴다.
#: 🔴 **모르는 것은 넣지 않는다** — 못 찾으면 "아무도 안 깐다" 쪽으로 보수적으로 떨어진다.
#: 거짓 안심이 거짓 경고보다 나쁘다
_DIST = {"bs4": "beautifulsoup4", "databricks": "databricks-sdk",
         "PIL": "pillow", "sklearn": "scikit-learn", "yaml": "pyyaml",
         "fitz": "pymupdf"}


def declared_deps() -> dict[str, list[str]]:
    """어느 명령이 어느 배포 패키지를 깔아 두나 — **`pyproject.toml` 의 묶음 × `run.sh` 의 `py "<extras>"`** (2026-09-29).

    전엔 `run.sh` 각 명령의 `--with` 를 읽었다. 지금은 의존성 정본이 `pyproject.toml`(+`uv.lock`) 이고
    `run.sh` 는 명령마다 어느 extra 를 켜는지만 적는다. 코어 의존성은 모든 명령이 깐다.
    ▲ 목록을 여기 **복사해 두지 않는다** — 두 파일을 읽어서 조립한다. 두 곳이 되면 곧 갈라진다.
    """
    import tomllib
    proj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    def _name(req: str) -> str:
        return re.split(r"[><=!~\[; ]", req)[0]
    core = [_name(r) for r in proj["project"].get("dependencies", [])]
    extras = {k: [_name(r) for r in v] for k, v in proj["project"].get("optional-dependencies", {}).items()}
    groups = {k: [_name(r) for r in v] for k, v in proj.get("dependency-groups", {}).items()}

    out: dict[str, list[str]] = {}
    cur: str | None = None
    for line in (ROOT / "run.sh").read_text().splitlines():
        m = re.match(r"\s*([a-z0-9|_-]+)\)\s", line)
        if m:
            cur = m.group(1).split("|")[0]
        if cur:
            for ex in re.findall(r'\bpy\s+"([a-z,]*)"', line):
                for d in core + groups.get("dev", []):        # 코어(+기본 dev 그룹)는 모든 명령이 깐다
                    out.setdefault(d, []).append(cur)
                for e in filter(None, ex.split(",")):
                    for d in extras.get(e, []):
                        out.setdefault(d, []).append(cur)
        if ";;" in line:
            cur = None
    return {k: sorted(set(v)) for k, v in out.items()}


def missing_dist(why: str) -> str | None:
    """`No module named 'X'` 에서 **배포 이름**을 뽑는다. 다른 사유면 `None`.

    🔴 `None` 은 *"의존성 문제가 아니다"* 다 — 문법 오류·순환 import 같은 진짜 결함이
    여기 섞이면 **"설치하면 된다" 로 덮인다.**
    """
    m = re.search(r"No module named '([^']+)'", why)
    if not m:
        return None
    imp = m.group(1).split(".")[0]
    return _DIST.get(imp, imp)


def split_failures(unavailable: dict[str, str]) -> tuple[set[str], set[str]]:
    """적재 실패를 **(이 환경에만 없다, 아무도 안 깐다)** 로 가른다."""
    deps = declared_deps()
    env_only, unmet = set(), set()
    for mod, why in unavailable.items():
        dist = missing_dist(why)
        (env_only if dist and dist in deps else unmet).add(mod)
    return env_only, unmet


def blocking_keys(mod: str, failed: set[str]) -> list[str]:
    """이 선언 모듈을 막고 있는 **적재 실패 키**들. 없으면 빈 리스트.

    🔴 등호만 쓰면 안 걸린다 `[2026-09-28 실측]` — 선언은 `rag.structure.pdf.outline` 에
    있고 실패 키는 패키지 `rag.structure.pdf` 다. **패키지가 죽으면 그 아래가 같이 죽는다.**

    ▲ **반대 방향은 세지 않는다** — 선언 모듈 *아래* 하위가 실패한 경우
    (`mod=rag.profilers.pdf`, 실패 `rag.profilers.pdf.core`)는 선언 자체가 올라와
    **등록은 됐을 수 있다.** 모르는 것을 막힌 것으로 세지 않는다
    """
    return [f for f in failed if mod == f or mod.startswith(f + ".")]


def dep_split(kind: str, failed: set, env_only: set) -> tuple[int, int]:
    """이 종류에서 **의존성 때문에 안 보이는 구현 수** → (이 환경만, 진짜 미선언).

    🔴 **이름으로 교집합을 내지 않는다** `[2026-09-28 실측]` — 막힌 선언
    (`rag.structure.pdf.outline`)과 실패 키(`rag.structure.pdf`)는 **이름이 다르다.**
    `blocked & env_only` 로 세면 늘 0 이 되어 **전부 "미선언" 으로 오판한다.**
    ⇒ *"그 선언을 막은 키가 env_only 인가"* 를 묻는다
    """
    if kind not in registry._KINDS:
        return 0, 0
    n_env = n_unmet = 0
    for m in {m for _, m in declared(kind)}:
        keys = blocking_keys(m, failed)
        if not keys:
            continue
        if all(f in env_only for f in keys):
            n_env += 1
        else:
            n_unmet += 1
    return n_env, n_unmet


def kind_state(kind: str, live: dict, failed_mods: set,
               env_only: set | None = None) -> tuple[str, list[str], str]:
    """한 종류의 상태.

    🔴 **네 상태를 뭉개지 않는다** — `✗`(선언 0) · `▲`(설치 안 됨) · `◐`(배선 밖) · `●`(가동).
    특히 **`▲` 를 `✗` 로 읽으면 "구현이 없다" 는 거짓 진단이 된다.**
    """
    if kind not in registry._KINDS:
        return "✗", [], "registry 에 슬롯 자체가 없다"
    decl = declared(kind)
    names = [n for n, _ in decl]
    on = live.get(kind, [])
    if not decl:
        return "✗", names, "선언된 부품이 없다"
    if on:
        return "●", on, ""
    # 🔴 선언 모듈을 **그대로** 맞춘다 — `load_path()` 로 베이스로 줄이면 안 걸린다 (`dep_split` 주석)
    if any(blocking_keys(m, failed_mods) for _, m in decl):
        # 🔴 `▲` 한 글자에 두 사실이 붙어 있었다 — *"설치하면 된다"* 와
        # *"이 상태판에만 안 보인다"*. 후자는 **사용자가 할 일이 없다**
        if dep_split(kind, failed_mods, env_only or set())[1] == 0:
            return "▲", names, "이 상태판 환경에만 없다 — 그 명령이 자기 환경에 깐다"
        return "▲", names, "의존성이 어디에도 선언되지 않았다 — 설치가 필요하다"
    return "◐", names, "load_builtins() 밖 — `wiring.py` 가 조립한다"


def main() -> int:
    unavailable = registry.load_builtins()
    live = registry.available()
    failed = set(unavailable)
    # 🔴 **이 환경에만 없는 것**과 **아무도 안 까는 것**은 다른 사실이다 (`split_failures`)
    env_only, unmet = split_failures(unavailable)

    print("RUNBOOK 단계별 상태 — **순서 정본은 `RUNBOOK.md`, 현황은 이 명령이 만든다**\n")
    print("  ● 게이트 통과   ◐ 일부   ○ 부품 없음   ? **안 쟀다 — 통과가 아니다**\n")

    blocked: list[str] = []          # ○ 부품 자체가 없다
    installable: list[str] = []      # ▲ 설치·배선만 하면 통과한다
    for st in STAGES:
        # ── 부품 — 코드가 확실히 아는 것
        chips = []
        for k in st["kinds"]:
            mark, names, _why = kind_state(k, live, failed, env_only)
            on = len(live.get(k, []))
            n_decl = len(declared(k)) if k in registry._KINDS else 0
            # 선언과 가동을 **같이 보여준다** — 하나만 보면 "설치 안 됨" 이 안 보인다
            # 🔴 `on/n_decl` 만 보이면 **왜 모자란지**가 안 보인다. 앞 판은 `profiler 1/2` 만
            # 찍었고, 모자란 1개가 *"구현 없음"* 인지 *"이 상태판에만 안 보임"* 인지 구분이 안 됐다.
            # 실제로 그것 때문에 오진했다 `[2026-09-28]` ⇒ **사유를 칸에 같이 적는다**
            n_env, n_unmet = dep_split(k, failed, env_only)
            chip = f"{mark} {k} {on}/{n_decl}" if on != n_decl else f"{mark} {k} {on}"
            if n_env:
                chip += f" (+{n_env} 명령환경)"
            if n_unmet:
                chip += f" (🔴{n_unmet} 미선언)"
            chips.append(chip)

        # ── 게이트 — auto 는 판정하고, measure 는 **안 쟀으면 ? 다**
        auto_ok = auto_no = auto_installable = 0
        unmeasured = []
        for g in st["gates"]:
            if g["how"] == "auto":
                marks = [kind_state(k, live, failed, env_only)[0] for k in (g.get("needs") or [])]
                if marks and all(m == "●" for m in marks):
                    auto_ok += 1
                elif marks and all(m in ("●", "▲", "◐") for m in marks):
                    # 🔴 **부품은 있다.** `▲` 는 설치하면, `◐` 는 배선하면 된다.
                    # `✗`(선언 0) 와 뭉개면 "구현이 없다" 는 거짓 진단이 된다
                    auto_installable += 1
                else:
                    auto_no += 1
            else:
                unmeasured.append(g)

        if auto_no == 0 and auto_installable == 0 and not unmeasured and st["gates"]:
            mark = "●"
        elif auto_no and not (auto_ok or auto_installable):
            mark = "○"
        elif auto_no or auto_installable:
            mark = "◐"
        else:
            mark = "?"          # 잴 것만 남았다 — **통과가 아니다**

        head = f"§{st['n']:<2} {st['title']}"
        print(f"  {mark} {head:<28} {' · '.join(chips) if chips else '(부품 없음)'}")
        for g in st["gates"]:
            if g["how"] == "auto":
                marks = [kind_state(k, live, failed, env_only)[0] for k in (g.get("needs") or [])]
                if marks and all(m == "●" for m in marks):
                    continue
                have = marks and all(m in ("●", "▲", "◐") for m in marks)
                # ▲ 가 **이 환경에만 없다**는 뜻이면 사용자가 할 일이 없다 — "설치하면" 은 거짓이다
                if have and "▲" in marks:
                    env = all(dep_split(k, failed, env_only)[1] == 0
                              for k in (g.get("needs") or [])
                              if k in registry._KINDS)
                    why = ("이 상태판에만 안 보인다 — 그 명령 환경에선 돈다"
                           if env else "설치하면 통과한다")
                elif have:
                    why = "배선하면 통과한다"
                else:
                    why = ""
                print(f"        {'▲' if have else '○'} {g['what']}"
                      + (f"   ← {why}" if why else ""))
                if g.get("note"):
                    print(f"            {g['note']}")
                # 🔴 **"설치하면 통과"와 "부품 없음"은 다른 사실이다.**
                # 한 바구니에 담으면 하단 요약이 전자를 후자로 부른다 (실측 2026-09-18)
                (installable if have else blocked).append(f"§{st['n']} {g['what']}")
            else:
                print(f"        ? {g['what']}")
                if g.get("cmd"):
                    print(f"            잰다: {g['cmd']}")
                if g.get("note"):
                    print(f"            ▲ {g['note']}")

    # 🔴 **한 통에 담지 않는다.** 앞 판은 넷을 다 "적재 실패" 로 찍었고, 그중 넷 다
    # `run.sh` 가 그 명령에 깔아주는 것이었다 — **사용자가 할 일이 없는데 있다고 보고했다**
    deps = declared_deps()
    if env_only:
        print("\n▲ **이 상태판 환경에만 없다 — 결함이 아니다.** 그 부품을 쓰는 명령이 자기 환경에 깐다")
        for mod in sorted(env_only):
            dist = missing_dist(unavailable[mod]) or "?"
            # ▲ 17개까지 나온다 — 다 적으면 **읽히지 않아 안 읽는다.** 셋까지만 적고 수를 밝힌다
            got = deps.get(dist, [])
            cmds = " · ".join(f"./run.sh {c}" for c in got[:3])
            if len(got) > 3:
                cmds += f" 외 {len(got) - 3}개"
            print(f"    · {mod} ← {dist} ← {cmds}")
        print("    ⇒ 여기 있는 것을 **구멍으로 세지 않는다.** 설치할 것도 없다")
    if unmet:
        print("\n🔴 **적재 실패 — 어느 명령도 의존성을 선언하지 않았다.** 미구현과 다른 사실이다")
        for mod in sorted(unmet):
            print(f"    · {mod}: {unavailable[mod]}")
    print("\n🔴 `?` 는 **안 쟀다**는 뜻이다. 통과로 읽지 않는다.")
    if blocked:
        print(f"🔴 부품이 없어 막힌 게이트 {len(blocked)}건 — 가장 앞: {blocked[0]}")
    if installable:
        print(f"▲ 설치·배선만 하면 통과하는 게이트 {len(installable)}건 "
              f"— 가장 앞: {installable[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
