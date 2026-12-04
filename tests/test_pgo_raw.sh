#!/bin/sh
# runtime/pgo_ps5.c's raw profile, checked on the Mac against llvm-profdata of the clang that builds the title (llvm@22):
# a small program counted only in the functions -fprofile-list names, its counters written, merged and shown
set -e
L=${LLVM_BIN:-/opt/homebrew/opt/llvm@22/bin}
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
cat > "$T/t.c" <<'C'
int pgo_host_write(const char*);
static inline __attribute__((always_inline)) int hot_b(int x){ return x&1? x*3 : x+2; }   /* a lifted function's shape: F_x around F_x_b */
__attribute__((noinline)) int hot(int x){ return hot_b(x); }
__attribute__((noinline)) int cold(int x){ return x+1; }
int main(int c, char** v){ int s=0; for(int i=0;i<1000;i++) s+=hot(i+c); if(c>5) s+=cold(c); return pgo_host_write(v[1])|(s&0); }
C
printf '[clang]\nfun:hot\nfun:hot_b\nfun:cold\nfun:cold_b\nfun:main\n' > "$T/list.txt"   # as order_file.py --pgo-list writes it
"$L/clang" -O1 -fprofile-instr-generate -fprofile-list="$T/list.txt" -DPGO_HOST_TEST "$T/t.c" "$(dirname "$0")/../runtime/pgo_ps5.c" -o "$T/t"
"$T/t" "$T/t.profraw"
"$L/llvm-profdata" merge -o "$T/t.profdata" "$T/t.profraw"
"$L/llvm-profdata" show --all-functions --counts "$T/t.profdata" > "$T/show.txt"
grep -A3 "^  hot:" "$T/show.txt" | grep -q "Block counts: \[1000\]\|Function count: 1000" || { cat "$T/show.txt"; echo "FAIL: hot"; exit 1; }
grep -A4 "^  t.c:hot_b:" "$T/show.txt" | grep -q "Block counts: \[500\]" || { cat "$T/show.txt"; echo "FAIL: hot_b (the body's branch)"; exit 1; }
grep -A3 "^  cold:" "$T/show.txt" | grep -q "Function count: 0" || { cat "$T/show.txt"; echo "FAIL: cold"; exit 1; }
echo "pgo raw format: ok ($(grep -c '^  [a-z.:_]*:$' "$T/show.txt") functions)"
