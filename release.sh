#!/usr/bin/env bash
# 배포본을 만든다 — **검사를 통과해야 나간다.**
#
# 🔴 **왜 스크립트인가** — 작업 중에는 산물이 쌓이고(runs · index · corpus) 코드에
# 코퍼스 사실이 스며든다. 그걸 손으로 거르면 언젠가 놓친다. 실제로 이 kit 을 처음
# 추릴 때 **테스트 픽스처·docstring·주석·상수에서 13건**이 나왔다 — 본문은 깨끗했는데도.
#
# 경계는 **git 이 갖는다** — `git archive` 는 HEAD 의 추적 파일을 담는다. `.gitignore` 는 이미 추적된 파일을 빼지 않는다.
# 이 스크립트는 그 위에 **나가면 안 되는 것이 추적되고 있지 않은지**를 본다.
#
#   ./release.sh            검사만 (기본)
#   ./release.sh --go       검사 + dist/pan-rag-<날짜>.zip
set -uo pipefail
cd "$(dirname "$0")"
FAIL=0
say() { printf '%s\n' "$*"; }
bad() { printf '  🔴 %s\n' "$*"; FAIL=1; }
ok()  { printf '  ✅ %s\n' "$*"; }

# ── 반출 패턴 ──────────────────────────────────────────────────────
# 🔴 **패턴은 `.egress-patterns` 에 있다. 이 스크립트에 박지 않는다** —
# 패턴이 곧 코퍼스를 지목하므로, 도구에 박으면 **도구가 배포되면서 패턴도 나간다.**
# `[실측 2026-09-16]` 실제로 그렇게 새어나갔다. 검사는 통과했는데 zip 에는 있었다.
PATFILE=".egress-patterns"

say "── 1. 테스트 ──"
# 🔴 **`./run.sh test` 를 부른다. 명령을 여기 복제하지 않는다** `[실측 2026-09-17]` —
# 의존성 목록이 두 곳에 있었고, `run.sh` 에만 numpy 를 넣었더니 **게이트만 조용히 깨졌다.**
# 정본이 둘이면 곧 셋이 된다
if ./run.sh test -q >/tmp/pr_test.$$ 2>&1; then
  ok "$(tail -1 /tmp/pr_test.$$)"
else
  bad "테스트 실패"; tail -5 /tmp/pr_test.$$ | sed 's/^/     /'
fi
rm -f /tmp/pr_test.$$

say "── 2. 반출 검사 (추적 파일만) ──"
# 🔴 **없으면 통과시키지 않는다.** 빈 패턴으로 조용히 통과하는 것이 가장 나쁘다
if [ ! -f "$PATFILE" ]; then
  bad "$PATFILE 이 없다 — 패턴 없이 통과시키지 않는다. corpus.example/egress-patterns.example 을 복사한다"
fi
# ▲ `mapfile` 은 bash 4.0+ 다. macOS 기본이 3.2 라 **while read** 로 읽는다
PATTERNS=()
if [ -f "$PATFILE" ]; then
  while IFS= read -r line; do
    case "$line" in ''|'#'*) continue ;; esac
    PATTERNS+=("$line")
  done < "$PATFILE"
fi
if [ "${#PATTERNS[@]}" -eq 0 ]; then bad "$PATFILE 에 패턴이 없다 — 검사가 무의미하다"; fi
HITS=0
while IFS= read -r f; do
  case "$f" in *.md|*.py|*.sh|*.yaml|*.yml|*.json) ;; *) continue ;; esac
  for pat in "${PATTERNS[@]}"; do
    if grep -Fn "$pat" "$f" >/dev/null 2>&1; then
      grep -Fn "$pat" "$f" | head -2 | sed "s|^|     $f:|"
      HITS=$((HITS+1))
    fi
  done
done < <(git ls-files)
if [ "$HITS" -eq 0 ]; then ok "코퍼스 원문·실명 없음"; else bad "$HITS 건 — 배포 전에 지운다"; fi

say "── 3. 작업 산물이 추적되고 있나 ──"
LEAK=$(git ls-files | grep -E '^(runs|index|corpus)/' | grep -v '\.gitkeep$' || true)
if [ -z "$LEAK" ]; then ok "runs · index · corpus 는 추적되지 않는다"
else bad "추적됨:"; printf '     %s\n' $LEAK; fi

say "── 4. 커밋 안 된 변경 ──"
if [ -z "$(git status --porcelain)" ]; then ok "없음"
elif [ "${1:-}" = "--go" ]; then
     # 🔴 **--go 에서는 실패다** (리뷰 R03 · 2026-09-30) — 테스트는 작업본에서 돌고 zip 은 HEAD 에서 만든다.
     # 미커밋이 있으면 **검사한 것과 배포되는 것이 다르다.** 경고만 하던 때 실제로 그렇게 될 수 있었다
     bad "미커밋이 있다 — 커밋한 뒤 --go 한다 (검사한 것 = 배포되는 것)"
     git status --short | head -5 | sed 's/^/     /'
else printf '  ▲ %s\n' "미커밋이 있다 — 배포본은 HEAD 에서 만든다. --go 는 이 상태에서 거부된다"
     git status --short | head -5 | sed 's/^/     /'; fi

say ""
if [ "$FAIL" -ne 0 ]; then say "🔴 **검사 실패 — 배포하지 않는다.**"; exit 2; fi
say "✅ 검사 통과"
if [ "${1:-}" != "--go" ]; then
  say "▲ 검사만 했다. 만들려면 \`--go\`"; exit 0
fi
mkdir -p dist
OUT="dist/pan-rag-$(git log -1 --format=%cd --date=format:%Y%m%d).zip"
git archive --format=zip --prefix=pan-rag/ -o "$OUT" HEAD

# ── 🔴 **만든 물건을 직접 연다.** 검사 통과 ≠ 배포본이 깨끗함 ────────────
# `[실측 2026-09-16]` 두 번 이 차이에 걸렸다:
#   ① `release.sh` 가 자기 PATTERNS 를 건너뛰어서, 통과했는데 zip 에는 있었다
#   ② 패턴을 파일로 뺀 뒤엔 `corpus.example/…example` 이 **예시라면서 실제 값**을 담고 있었다
# ⇒ **추적 파일 검사만으로는 부족하다.** 산출물을 풀어서 다시 본다
VDIR=$(mktemp -d)
unzip -q "$OUT" -d "$VDIR"
VHIT=0
for pat in "${PATTERNS[@]}"; do
  if grep -rl "$pat" "$VDIR" >/dev/null 2>&1; then
    printf '  🔴 배포본에 남아 있다: %s → %s\n' "$pat" \
      "$(grep -rl "$pat" "$VDIR" | head -1 | sed "s|$VDIR/||")"
    VHIT=$((VHIT+1))
  fi
done
rm -rf "$VDIR"
if [ "$VHIT" -ne 0 ]; then
  rm -f "$OUT"
  say ""
  say "🔴 **배포본을 지웠다 — $VHIT 건이 실물에 남아 있었다.**"
  exit 3
fi
ok "배포본 실물 재검사 — 코퍼스 원문·실명 없음"
say "→ $OUT  ($(du -h "$OUT" | cut -f1))"
say "   🔴 **HEAD 에서 만들었다** — 커밋 안 된 변경은 안 들어간다"
