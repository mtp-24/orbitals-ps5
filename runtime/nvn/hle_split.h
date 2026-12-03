// The cut of a submission between the two translation workers (NXRT_VK_SPLIT=1): included by hle_nvn.c after SPLIT_MIN, and by
// tests/test_split_pick.c, which checks the one-walk pick against the two walks on random record streams
#pragma once
// What a cut must not separate, as the walk meets it (any depth): a render condition in force (worker 1 starts with none: vkr_sub_begin), and GPU
// events: each copy predicts the values its own signals leave (vk_replay.c g_evp), so a submission with any wait is not split, and no cut comes before
// a signal (worker 0's copy, which translates what follows, would not know it). Draw and dispatch counts weigh the halves
// Also: a render condition after the cut reading a counter reported before it (the report lands at completion; serial replay knows it is pending,
// rc_note, worker 1 does not). Records are counted (rec) to place them; final_cond is the last condition of the whole submission (the first pass).
// Occlusion counting needs no rule: both copies add to one sum on the completion thread (vk_replay.c g_vis_acc), and the state walk sets vis_on
// A cut candidate of the one-pass walk (split_pick): what the second walk's test needs of it, kept until the walk's end gives final_cond and final_signal
typedef struct { const uint8_t *p; uint64_t rec, first_report; uint32_t draws; int list; } split_cand;
typedef struct { int cond, waits; uint64_t rec, first_report, last_cond, final_cond, last_signal, final_signal; const tex_t *bind[9]; int nbind;
                 split_cand *cand; int ncand, maxcand, overflow; } split_state;   // cand: collect the candidates instead of picking (split_pick)
// A bind of the same targets as the depth-0 bind before it (Unreal's unbind and rebind around each light): the serial replay keeps that pass open
// (rt_same, rt_unbind_keep), so a cut there would end a pass that goes on
static int split_same_bind(split_state *ss, const p_set_rt *r) {
    if (r->n <= 0 && !r->depth) return -1;   // an unbind: not a candidate, the bind before it stays the one to compare with
    const tex_t *k[9] = {0}; int n = r->n > 8 ? 8 : r->n; for (int i = 0; i < n; i++) k[i] = r->color[i]; k[8] = r->depth;
    int same = ss->nbind == n && !memcmp(ss->bind, k, sizeof k);
    memcpy(ss->bind, k, sizeof k); ss->nbind = n; return same;
}
static int split_count(const uint8_t *p, int depth, uint64_t *budget, uint32_t *draws, const uint8_t **cut, uint32_t *cut_at, int *cut_list, int list, uint32_t half, split_state *ss) {
    for (;;) {
        op_hdr h; memcpy(&h, p, sizeof h);
        if (!(*budget)--) return -1;
        if (h.op >= OP_COUNT_ || h.size < 8 || (h.size & 7) || (h.op != OP_END && h.size > (64u << 20))) return -1;
        const uint8_t *a = p + 8;
        ss->rec++;
        switch (h.op) {
        case OP_END: return 0;
        case OP_JUMP: { const uint8_t *t; memcpy(&t, a, 8); if (!t) return -1; p = t; continue; }
        case OP_CALL: { uint64_t t; memcpy(&t, a, 8); if (depth >= 8 || !t) return -1; if (split_count((const uint8_t *)(uintptr_t)t, depth + 1, budget, draws, cut, cut_at, cut_list, list, half, ss)) return -1; break; }
        case OP_SET_RT:   // a cut candidate: a bind of targets (an unbind is merged with the rebind after it, rt_unbind_keep: a cut there would split that pass), with
                          // nothing in force across it; the one nearest half the draws (the total is known only at the end: a second pass picks)
            if (split_same_bind(ss, (const p_set_rt *)a) == 0 && !depth && *draws && !ss->cond) {
                if (ss->cand) { if (ss->ncand < ss->maxcand) ss->cand[ss->ncand++] = (split_cand){p, ss->rec, ss->first_report, *draws, list}; else ss->overflow = 1; }
                else if (!(ss->first_report && ss->first_report < ss->rec && ss->final_cond > ss->rec) && ss->final_signal < ss->rec &&
                         (!*cut || (*draws > half ? *draws - half : half - *draws) < (*cut_at > half ? *cut_at - half : half - *cut_at))) { *cut = p; *cut_at = *draws; *cut_list = list; }
            }
            break;
        case OP_RENDER_COND: { int m = ((const p_render_cond *)a)->mode; ss->cond = m != 2; if (m < 2) ss->last_cond = ss->rec; break; }   // 2: enabled, no condition
        case OP_REPORT_COUNTER: if (!ss->first_report) ss->first_report = ss->rec; break;
        case OP_SIGNAL_EVENT: ss->last_signal = ss->rec; break;
        case OP_WAIT_EVENT: ss->waits++; break;
        case OP_DRAW: case OP_DRAW_IDX: case OP_DISPATCH: case OP_DRAW_TEX: (*draws)++; break;
        default: break;
        }
        p += h.size;
    }
}
// The cut of a submission's lists: the record worker 1 starts at and the list it is in; NULL when it is too small or has no cut near the middle.
// Two walks: the first for the totals (draws, the last condition and signal), the second to pick with them
static const void *split_pick2(const uint64_t *h, int n, int *list, uint32_t *total, uint32_t *before) {
    uint32_t draws = 0, at = 0; const uint8_t *cut = NULL; int cl = 0; uint64_t budget = 1u << 24; split_state ss = {0};
    for (int i = 0; i < n; i++) if (h[i] && split_count((const uint8_t *)(uintptr_t)h[i], 0, &budget, &draws, &cut, &at, &cl, i, UINT32_MAX, &ss)) return NULL;
    *total = draws; if (draws < SPLIT_MIN || ss.waits) return NULL;   // (any wait: its signal may be in either half or an earlier submission of copy 0's)
    uint64_t last_cond = ss.last_cond, last_signal = ss.last_signal; draws = 0; at = 0; cut = NULL; budget = 1u << 24;
    ss = (split_state){0}; ss.final_cond = last_cond; ss.final_signal = last_signal;
    for (int i = 0; i < n; i++) if (h[i] && split_count((const uint8_t *)(uintptr_t)h[i], 0, &budget, &draws, &cut, &at, &cl, i, *total / 2, &ss)) return NULL;
    if (!cut || at < *total / 4 || at > *total - *total / 4) return NULL;
    *list = cl; *before = at; return cut;
}
// The same pick in one walk: the candidates are kept with what the second walk would test (the first report before them, their record number and draws)
// and tested once the walk has the totals, in walk order, so the earliest of equally near ones wins as before. The walks cost the translation thread
// 1.9 % of its samples (PS5, 2026-12-04). More than SPLIT_CANDS candidates: the two walks. NXRT_VK_SPLIT_ONEPASS=0: always the two walks
#ifndef SPLIT_CANDS
#define SPLIT_CANDS 256   // (the test lowers it)
#endif
int vkc_int(const char *name, int def);
static const void *split_pick(const uint64_t *h, int n, int *list, uint32_t *total, uint32_t *before) {
    static int one = -1; if (one < 0) one = vkc_int("split_onepass", 1);
    if (!one) return split_pick2(h, n, list, total, before);
    split_cand c[SPLIT_CANDS]; uint32_t draws = 0, at = 0; const uint8_t *cut = NULL; int cl = 0; uint64_t budget = 1u << 24;
    split_state ss = {0}; ss.cand = c; ss.maxcand = SPLIT_CANDS;
    for (int i = 0; i < n; i++) if (h[i] && split_count((const uint8_t *)(uintptr_t)h[i], 0, &budget, &draws, &cut, &at, &cl, i, UINT32_MAX, &ss)) return NULL;
    *total = draws; if (draws < SPLIT_MIN || ss.waits) return NULL;
    if (ss.overflow) return split_pick2(h, n, list, total, before);
    uint32_t half = draws / 2; cut = NULL; at = 0;
    for (int k = 0; k < ss.ncand; k++) {
        const split_cand *x = &c[k];
        if (x->first_report && x->first_report < x->rec && ss.last_cond > x->rec) continue;   // a condition after the cut reads a report before it
        if (!(ss.last_signal < x->rec)) continue;                                            // a signal after the cut
        if (!cut || (x->draws > half ? x->draws - half : half - x->draws) < (at > half ? at - half : half - at)) { cut = x->p; at = x->draws; cl = x->list; }
    }
    if (!cut || at < draws / 4 || at > draws - draws / 4) return NULL;
    *list = cl; *before = at; return cut;
}
