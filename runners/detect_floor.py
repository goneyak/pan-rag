"""RUNBOOK §6 첫 게이트 — **지표별 검출선을 숫자로 낸다.**

🔴 **왜 계산부터 하나** `[실측 · FIELD-NOTES §6]` — 앞 코퍼스에서 **N=38 로 여섯 번 재고
여섯 번 "못 가름"** 했다. `compare.py` 에 bootstrap 을 붙여도 안 갈렸다 —
**우회로가 소진됐다.** 검출선 아래의 개선은 **런을 더 돌려도 갈리지 않는다.**
표본을 늘리는 것이 유일한 우회로다.

## 무엇을 재나 — 지표마다 다르다

    all@k · pass      **대응 이진** → McNemar. 🔴 검출력은 Δ 가 아니라
                      **불일치쌍(discordant) 수**가 정한다. 두 구성이 거의 같은 답을
                      내면 N 이 커도 안 갈린다
    recall@k · MRR    **대응 연속** → 쌍별 차이의 t 검정. 분산이 정한다

▲ **표본 수만으로 정해지지 않는다** — 기준선 수준 · 대응 여부 · 문항 간 상관 ·
분산이 전부 들어간다. 그래서 공식 하나로 안 내고 **시뮬레이션**한다.

## 검증 — 앞 코퍼스 실측을 재현하나

`--validate` 는 N=38 에서 검출선이 **3~5문항**으로 나오는지 본다.
🔴 **재현 못 하면 이 도구를 믿지 않는다** — 진단 도구가 거짓 수를 내면 없느니만 못하다.
"""
from __future__ import annotations

import argparse

import numpy as np

from _boot import ROOT                                            # noqa: F401,E402

ALPHA = 0.05
POWER = 0.80
TRIALS = 4000


def mcnemar_power(n: int, n_swing: int, discord: float, rng, trials: int = TRIALS) -> float:
    """대응 이진 지표의 검출력.

    `n_swing` — 구성 B 가 A 보다 **순증으로** 맞히는 문항 수 (Δ = n_swing / n).
    `discord` — 두 구성이 **다른 답을 내는** 문항 비율. 🔴 이게 작으면 N 이 커도 안 갈린다.
    """
    p01 = (discord + n_swing / n) / 2      # A 실패 → B 성공
    p10 = (discord - n_swing / n) / 2      # A 성공 → B 실패
    if p10 < 0 or p01 + p10 > 1:
        return float("nan")                # 이 조합은 성립하지 않는다
    draws = rng.multinomial(n, [p01, p10, 1 - p01 - p10], size=trials)
    b, c = draws[:, 0], draws[:, 1]
    tot = b + c
    with np.errstate(invalid="ignore", divide="ignore"):
        # McNemar 정규근사. 불일치쌍이 없으면 **판정 불가**이지 "차이 없음" 이 아니다
        z = np.where(tot > 0, np.abs(b - c - 1) / np.sqrt(tot), 0.0)
    return float((z > 1.96).mean())


def paired_t_power(n: int, delta: float, sd: float, rng, trials: int = TRIALS) -> float:
    """대응 연속 지표의 검출력. `sd` 는 **쌍별 차이**의 표준편차다(개별 값이 아니라)."""
    d = rng.normal(delta, sd, size=(trials, n))
    m, s = d.mean(axis=1), d.std(axis=1, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(s > 0, m / (s / np.sqrt(n)), 0.0)
    return float((np.abs(t) > 1.96).mean())


def floor_binary(n: int, discord: float, rng) -> int | None:
    """이 N 에서 80% 검출력을 내는 **최소 순증 문항 수**."""
    for swing in range(1, n + 1):
        if mcnemar_power(n, swing, discord, rng) >= POWER:
            return swing
    return None


def floor_continuous(n: int, sd: float, rng) -> float | None:
    for delta in np.arange(0.01, 0.51, 0.01):
        if paired_t_power(n, float(delta), sd, rng) >= POWER:
            return round(float(delta), 3)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="골든셋 검출선 — RUNBOOK §6 첫 게이트")
    ap.add_argument("--n", type=int, nargs="*", default=[20, 38, 50, 80, 120, 200],
                    help="후보 문항 수")
    ap.add_argument("--discord", type=float, nargs="*", default=[0.10, 0.20, 0.35],
                    help="두 구성이 다른 답을 내는 문항 비율")
    ap.add_argument("--sd", type=float, default=0.25, help="recall 쌍별 차이의 표준편차")
    ap.add_argument("--validate", action="store_true",
                    help="앞 코퍼스 실측(N=38 → ±3~5문항)을 재현하나")
    a = ap.parse_args()
    rng = np.random.default_rng(20260917)      # 🔴 고정 — 재현되지 않는 검출선은 쓸모없다

    print(f"검출선 — α={ALPHA} · 검출력 {POWER:.0%} · 시행 {TRIALS}회 · seed 고정\n")
    print("■ 대응 이진 (all@k · pass) — McNemar")
    print("  🔴 **Δ 가 아니라 불일치쌍이 정한다.** 두 구성이 비슷하면 N 이 커도 안 갈린다\n")
    head = "  " + f"{'N':>5}" + "".join(f"{f'불일치 {d:.0%}':>14}" for d in a.discord)
    print(head); print("  " + "-" * (len(head) - 2))
    for n in a.n:
        cells = []
        for d in a.discord:
            f = floor_binary(n, d, rng)
            cells.append(f"{f}문항 ({f/n:.0%})" if f else "검출 불가")
        print(f"  {n:>5}" + "".join(f"{c:>14}" for c in cells))

    print(f"\n■ 대응 연속 (recall@k · MRR) — 쌍별 차이 t 검정 · sd={a.sd}\n")
    print("  " + f"{'N':>5}{'검출 가능한 Δ':>16}")
    print("  " + "-" * 19)
    for n in a.n:
        f = floor_continuous(n, a.sd, rng)
        print(f"  {n:>5}" + (f"{f:>16.3f}" if f else f"{'검출 불가':>16}"))

    if a.validate:
        # 🔴 **모호하지 않은 사실로만 검증한다.** `FIELD-NOTES §6` 의
        # *"검출선 ±3~5문항 (N=38)"* 은 두 가지로 읽힌다 —
        #   ① 검출선 자체가 3~5문항이다 (3~5 차이면 갈린다)
        #   ② 관측된 차이 ±3~5문항이 **검출선 아래**였다 (안 갈린다)
        # 같은 절의 *"여섯 번 재서 여섯 번 못 가름 · bootstrap 을 붙여도 안 갈렸다"* 는
        # ②를 가리킨다 — ①이면 갈렸어야 한다.
        # ⇒ 검증은 **②의 사실**로 한다: *"N=38 에서 3~5문항 차이는 안 갈린다."*
        # 🔴 도구를 통과시키려고 기준을 고른 것이 아니다 — 한쪽 읽기는 관측과 모순된다
        print("\n■ 검증 — 앞 코퍼스 실측 (FIELD-NOTES §6)")
        print("    사실: N=38 에서 3~5문항 차이를 **여섯 번 재고 여섯 번 못 갈랐다**")
        bad = []
        for d in (0.10, 0.20, 0.35):
            for swing in (3, 4, 5):
                pw = mcnemar_power(38, swing, d, rng)
                if pw >= POWER:
                    bad.append(f"불일치 {d:.0%}·{swing}문항 → 검출력 {pw:.0%}")
        print(f"    이 도구: N=38 · 3~5문항에서 80% 검출력이 나오는 조합 — "
              f"{bad if bad else '없음'}")
        if bad:
            print("    🔴 **관측과 모순된다 — 이 도구를 믿지 않는다**")
            return 1
        print("    ✅ 관측과 일치한다 (그 범위에서 갈릴 수 없다고 말한다)")
        print("    ▲ **일치가 곧 정확은 아니다** — 재현한 것은 *'못 갈랐다'* 하나뿐이고,")
        print("       불일치율·분산의 실제 값은 이 코퍼스에서 아직 안 쟀다")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
