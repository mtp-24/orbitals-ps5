/* The one-walk split pick (runtime/nvn/hle_split.h split_pick) against the two walks it replaces (tests/split_pick_ref.h, the code as it was):
   on random record streams (lists, calls, jumps, target binds with repeats and unbinds, render conditions, reports, signals, waits, draws) both
   must give the same cut, list, total and draws before it. Build it a second time with -DSPLIT_CANDS=4 so the fall-back to two walks is covered too.
   Build and run: cc -std=gnu11 -O1 -Iruntime/nvn -Iruntime/nvn/gfx tests/test_split_pick.c -o /tmp/t && /tmp/t */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nvn_obj.h"
enum { SPLIT_MIN = 24 };
static int g_one = 1;
int vkc_int(const char *name, int def) { (void)name; (void)def; return g_one; }
#include "hle_split.h"
#include "split_pick_ref.h"

static uint64_t rs = 88172645463325252ull;
static uint32_t rnd(uint32_t n) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs % n); }
static tex_t texs[4]; static int g_rare;   // g_rare: signals, waits and reports rarer (more rounds with a cut)
typedef struct { uint8_t *b; size_t n, cap; } buf;
static uint8_t *put(buf *x, uint32_t op, const void *pay, uint32_t plen) {
    uint32_t size = (8 + plen + 7) & ~7u; if (x->n + size > x->cap) { fprintf(stderr, "buffer full %zu %u %zu\n", x->n, size, x->cap); exit(2); }
    uint8_t *p = x->b + x->n; op_hdr h = {op, size}; memcpy(p, &h, 8); memset(p + 8, 0, size - 8); if (pay && plen) memcpy(p + 8, pay, plen); x->n += size; return p;
}
static void *g_alloc[4096]; static int g_nalloc;   // this round's buffers
static buf mk(void) { buf x = {calloc(1, 1 << 18), 0, 1 << 18}; if (g_nalloc == 4096) { fprintf(stderr, "too many buffers\n"); exit(2); } g_alloc[g_nalloc++] = x.b; return x; }
static void records(buf *x, int depth, int count, int dense);
static void sub(buf *x, int depth, int dense) {   // a called list
    buf y = mk(); records(&y, depth + 1, 1 + rnd(30), dense); put(&y, OP_END, NULL, 0);
    uint64_t t = (uint64_t)(uintptr_t)y.b; put(x, OP_CALL, &t, 8);
}
static void records(buf *x, int depth, int count, int dense) {
    for (int i = 0; i < count; i++) {
        uint32_t r = rnd(100);
        if (r < 40) put(x, rnd(4) == 0 ? OP_DISPATCH : rnd(3) ? OP_DRAW : OP_DRAW_IDX, NULL, 16);
        else if (r < 58) { p_set_rt s; memset(&s, 0, sizeof s);
            if (rnd(5)) { s.n = 1 + (int)rnd(2); for (int k = 0; k < s.n; k++) s.color[k] = &texs[rnd(dense ? 4 : 2)]; s.depth = rnd(2) ? &texs[rnd(4)] : NULL; }
            put(x, OP_SET_RT, &s, sizeof s); }
        else if (r < 63 && (!g_rare || rnd(4) == 0)) { p_render_cond c = {g_rare && rnd(4) ? 2 : (int32_t)rnd(4), 0, 0};   /* mode 2 ends a condition */ put(x, OP_RENDER_COND, &c, sizeof c); }
        else if (r < 66 && (!g_rare || rnd(4) == 0)) put(x, OP_REPORT_COUNTER, NULL, 16);
        else if (r < 68 && (!g_rare || rnd(40) == 0)) put(x, OP_SIGNAL_EVENT, NULL, 16);
        else if (r < 69 && rnd(g_rare ? 50 : 4) == 0) put(x, OP_WAIT_EVENT, NULL, 16);
        else if (r < 73 && depth < 3) sub(x, depth, dense);
        else if (r < 75 && depth < 3) {   // a jump to the rest of this list in another buffer
            buf y = mk(); uint64_t t = (uint64_t)(uintptr_t)y.b; put(x, OP_JUMP, &t, 8); *x = y; }
        else put(x, OP_BIND_UBO, NULL, 24);
    }
}
int main(void) {
    int bad = 0, cuts = 0, rounds = 200000;
    for (int it = 0; it < rounds; it++) {
        g_rare = (it & 2) != 0; int dense = it & 1, n = 1 + (int)rnd(3); uint64_t h[3] = {0};
        for (int i = 0; i < n; i++) { if (rnd(8) == 0) continue; buf x = mk(); h[i] = (uint64_t)(uintptr_t)x.b; records(&x, 0, 20 + rnd(200), dense); put(&x, OP_END, NULL, 0); }
        int l1 = -1, l2 = -1; uint32_t t1 = 0, t2 = 0, b1 = 0, b2 = 0;
        const void *c1 = split_pick(h, n, &l1, &t1, &b1), *c2 = ref_split_pick(h, n, &l2, &t2, &b2);
        if (c1 != c2 || t1 != t2 || (c1 && (l1 != l2 || b1 != b2))) {
            if (bad++ < 10) printf("round %d: one walk %p list %d total %u before %u; two walks %p list %d total %u before %u\n", it, c1, l1, t1, b1, c2, l2, t2, b2); }
        cuts += c2 != NULL;
        while (g_nalloc) free(g_alloc[--g_nalloc]);
    }
    printf("%d rounds, %d with a cut: %s\n", rounds, cuts, bad ? "MISMATCH" : "same picks");
    return bad != 0;
}
