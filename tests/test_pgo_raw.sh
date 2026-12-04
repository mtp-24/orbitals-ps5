#!/bin/sh
# runtime/pgo_ps5.c's raw profile, checked on the Mac against llvm-profdata of the clang that builds the title (llvm@22):
# a small program counted only in the functions -fprofile-list names, its counters written, merged and shown
set -e
L=${LLVM_BIN:-/opt/homebrew/opt/llvm@22/bin}
T=$(mktemp -d)
cat > "$T/t.c" <<'C'
int pgo_host_write(const char*);
__attribute__((noinline)) int hot(int x){ return x*3+(x&1); }
__attribute__((noinline)) int cold(int x){ return x+1; }
int main(int c, char** v){ int s=0; for(int i=0;i<1000;i++) s+=hot(i+c); if(c>5) s+=cold(c); return pgo_host_write(v[1])|(s&0); }
C
printf 'fun:hot\nfun:cold\nfun:main\n' > "$T/list.txt"
"$L/clang" -O1 -fprofile-instr-generate -fprofile-list="$T/list.txt" -DPGO_HOST_TEST "$T/t.c" "$(dirname "$0")/../runtime/pgo_ps5.c" -o "$T/t"
"$T/t" "$T/t.profraw"
"$L/llvm-profdata" merge -o "$T/t.profdata" "$T/t.profraw"
"$L/llvm-profdata" show --all-functions --counts "$T/t.profdata" > "$T/show.txt"
grep -A3 "^  hot:" "$T/show.txt" | grep -q "Block counts: \[1000\]\|Function count: 1000" || { cat "$T/show.txt"; echo "FAIL: hot"; exit 1; }
grep -A3 "^  cold:" "$T/show.txt" | grep -q "Function count: 0" || { cat "$T/show.txt"; echo "FAIL: cold"; exit 1; }
echo "pgo raw format: ok ($(grep -c '^  [a-z]*:' "$T/show.txt") functions)"
