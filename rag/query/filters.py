"""질의에서 축 값을 뽑는다. **정규식은 설정이 갖고 뽑는 방식만 여기 있다.**

세 가지를 한다. 전부 **문서 종류와 무관하다** — 코퍼스가 정하는 건 축 이름과 어휘뿐이다.

  1. **직접 추출**   설정의 정규식 → 값. 예: `25년 11월` → `2025-11`
  2. **범위 확장**   `A부터 B까지` → 그 사이 값 전부. `ordered_values` 가 있어야 성립한다
  3. **상대 참조**   `직전 호` → 기준값에서 −1칸. 역시 `ordered_values` 가 필요하다

🔴 **빈 계획이 정상이다.** 단서가 없으면 필터를 안 건다 — 그게 안전한 기본값이다
(`[실측]` 이 코퍼스 38문항 중 15건). 억지로 추측해서 걸면 정답이 후보에서 사라진다.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from rag.query.base import FilterPlan, ResolvedFilter

# 🔴 **`yaml` 을 최상단에서 import 하지 않는다.** 여기서 하면 `rag.retrievers` 를
# 불러오는 것만으로 pyyaml 이 필요해지고, 설정 파일을 안 쓰는 경로가 같이 죽는다.
# HANDOFF 함정에 이미 있던 것이다 — `rag.evaluation` 이 같은 이유로 죽었다.
# `load()` 안에서만 import 한다 — 설정을 읽을 때만 필요하다.


class AxisSpec:
    """설정 한 축. **framework 는 이 값들의 의미를 모른다** — 순서와 어휘는 코퍼스 것이다."""

    def __init__(self, raw: dict[str, Any]) -> None:
        self.name: str = raw["name"]
        self.field: str = raw.get("field", raw["name"])
        self.mode: str = raw.get("mode", "hard")
        if self.mode not in ("hard", "soft"):
            raise ValueError(f"{self.name}: mode 는 hard|soft 다 — {self.mode}")
        self.extract = raw.get("extract", []) or []
        self.range_markers: list[str] = raw.get("range_markers", []) or []
        # 🔴 "전부" 로 넓히는 신호어. **정답을 잃을 수 없는 방향**이라 특정 값을 찍는
        # 규칙과 성격이 다르다 — 그래서 별도 축으로 둔다
        self.all_markers: list[str] = raw.get("all_values_markers", []) or []
        self.relative: dict[str, int] = raw.get("relative", {}) or {}
        self.ordered: list[str] = raw.get("ordered_values", []) or []
        # 🔴 순서 없이 범위·상대참조를 선언하면 **조용히 안 돈다.** 즉시 터뜨린다
        if (self.range_markers or self.relative or self.all_markers) and not self.ordered:
            raise ValueError(
                f"{self.name}: range_markers/relative/all_values_markers 를 쓰려면 "
                f"ordered_values 가 필요하다")


class FilterResolver:
    """설정을 읽어 질의 → `FilterPlan`."""

    def __init__(self, axes: list[AxisSpec]) -> None:
        self.axes = axes

    @classmethod
    def load(cls, path: str | Path, *, expected_digest: str | None = None) -> "FilterResolver":
        import yaml          # 지연 import — 위 주석 참조
        from rag.query.policy import read_policy
        raw = yaml.safe_load(read_policy(path, expected_digest)) or {}
        return cls([AxisSpec(a) for a in raw.get("axes", [])])

    # ── 규칙 1 ──────────────────────────────────────────────────────────
    @staticmethod
    def _direct(ax: AxisSpec, query: str) -> tuple[list[str], list[str]]:
        """정규식으로 뽑는다. **나온 순서를 지킨다** — 범위 확장이 양 끝을 알아야 한다."""
        vals: list[str] = []
        by: list[str] = []
        for rule in ax.extract:
            for m in re.finditer(rule["regex"], query):
                g = {k: (int(v) if v and v.isdigit() else v)
                     for k, v in m.groupdict().items()}
                v = rule["to"].format(**g)
                if v not in vals:
                    vals.append(v)
                    nm = rule.get("name", "extract")
                    if nm not in by:
                        by.append(nm)
        return vals, by

    # ── 규칙 2 ──────────────────────────────────────────────────────────
    @staticmethod
    def _expand_range(ax: AxisSpec, query: str, vals: list[str]) -> tuple[list[str], bool]:
        """범위 표시어가 있고 값이 2개 이상이면 **사이를 채운다.**

        `[실측]` Q39 *"25년 8월부터 26년 5월까지"* 가 양 끝만 잡혀 중간 두 호를 놓쳤다.
        ▲ **알려진 값에만 적용한다** — 코퍼스에 없는 판본을 만들어내지 않는다.
        """
        if not any(mk in query for mk in ax.range_markers):
            return vals, False
        known = [v for v in vals if v in ax.ordered]
        if len(known) < 2:
            return vals, False
        idx = sorted(ax.ordered.index(v) for v in known)
        span = ax.ordered[idx[0]:idx[-1] + 1]
        added = [v for v in span if v not in vals]
        return vals + added, bool(added)

    # ── 규칙 3 ──────────────────────────────────────────────────────────
    @staticmethod
    def _relative(ax: AxisSpec, query: str, vals: list[str]) -> tuple[list[str], list[str]]:
        """`직전 호` 같은 표현을 **기준값에서 몇 칸** 으로 푼다.

        기준값은 직접 추출된 값이다 — 기준이 없으면 풀 수 없고, 그때는 안 건다.
        """
        hits = [(k, off) for k, off in ax.relative.items() if k in query]
        if not hits or not vals:
            return vals, []
        base = [v for v in vals if v in ax.ordered]
        if not base:
            return vals, []
        out = list(vals)
        by: list[str] = []
        for word, off in hits:
            for b in base:
                j = ax.ordered.index(b) + off
                if 0 <= j < len(ax.ordered) and ax.ordered[j] not in out:
                    out.append(ax.ordered[j])
                    by.append(f"relative:{word}")
        return out, by

    # ── 규칙 4 ──────────────────────────────────────────────────────────
    @staticmethod
    def _all_values(ax: AxisSpec, query: str, vals: list[str]) -> tuple[list[str], list[str]]:
        """"호를 거치며" 류 → **알려진 값 전부.**

        `[실측]` V37 *"26년 브렌트유 전제가 호를 거치며 움직였어?"* 는 판본 단서가 0개라
        범위 확장이 안 걸렸다(확장은 알려진 값 2개 이상을 요구한다).
        🔴 **넓히는 방향이라 정답을 잃을 수 없다** — 특정 값을 찍는 규칙과 비대칭이다.
        """
        hit = [m for m in ax.all_markers if m in query]
        if not hit:
            return vals, []
        # 🔴 **명시 범위가 있으면 전체로 덮지 않는다** (`[실측 2026-09-15]` Q39).
        #
        # 이 규칙은 원래 **판본 단서가 0개일 때** 쓰려고 만든 것이다(V37).
        # 그런데 Q39 *"…호를 거치며… 25년 8월부터 26년 5월까지"* 는 양 끝을 **말했는데도**
        # 여기서 5판본 전체로 덮여, `_expand_range` 가 낼 4판본이 사라졌다.
        #
        # ▲ 넓히는 것이 안전한 건 **필터에만** 참이다 (D-038).
        # **분해는 값이 늘면 자리를 더 쪼갠다** — top_k 10 을 5통으로 나누면 판본당 2칸이고,
        # 정답이 없는 판본(2026-08)이 그중 2칸을 먹는다. **정답 자리가 줄어든다.**
        # 직접 추출된 값이 2개 이상이면 범위 확장이 그 일을 하므로 여기서 물러난다
        if len([v for v in vals if v in ax.ordered]) >= 2:
            return vals, [f"all_values:skipped(명시 범위 {len(vals)}개)"]
        added = [v for v in ax.ordered if v not in vals]
        if not added:
            return vals, []
        return vals + added, [f"all_values:{hit[0]}"]

    # ── 조립 ────────────────────────────────────────────────────────────
    def resolve(self, query: str) -> FilterPlan:
        out: list[ResolvedFilter] = []
        for ax in self.axes:
            vals, by = self._direct(ax, query)
            vals, all_by = self._all_values(ax, query, vals)
            by += all_by
            if not vals:
                continue                       # 단서 없음 → 이 축은 안 건다. 정상이다
            vals, ranged = self._expand_range(ax, query, vals)
            if ranged:
                by.append("range_expand")
            vals, rel_by = self._relative(ax, query, vals)
            by += rel_by

            # 🔴 **버린 것을 남긴다.** 이게 없으면 판본 오선택 오답의 원인을 못 짚는다(G-15)
            rejected = [v for v in ax.ordered if v not in vals] if ax.ordered else []
            # 코퍼스에 없는 값을 뽑았으면 **그 사실을 남긴다** — 조용히 버리지 않는다
            unknown = [v for v in vals if ax.ordered and v not in ax.ordered]
            out.append(ResolvedFilter(
                axis=ax.name, field=ax.field, mode=ax.mode,
                values=sorted(vals), resolved_by=by, rejected=rejected,
                note=(f"코퍼스에 없는 값 {unknown} — 필터가 전부 걸러낼 수 있다"
                      if unknown else None)))
        return FilterPlan(query=query, filters=out)
