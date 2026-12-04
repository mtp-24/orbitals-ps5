// The cut of a submission between the translation workers (NXRT_VK_SPLIT, on by default): included by hle_nvn.c after SPLIT_MIN, and by
// tests/test_split_pick.c, which checks the one-walk pick against the two walks on random record streams
#pragma once
#ifndef SPLIT_MIN_NOW
#define SPLIT_MIN_NOW SPLIT_MIN   // the smallest submission split (hle_nvn.c: NXRT_VK_SPLIT_MIN)
#endif
// What a cut must not separate, as the walk meets it (any depth): a render condition in force (a later worker starts with none: vkr_sub_begin), and GPU
// events: each copy predicts the values its own signals leave (vk_replay.c g_evp), so a submission with any wait is not split, and no cut comes before
// a signal (worker 0's copy, which translates what follows, would not know it). Draw and dispatch counts weigh the halves
// Also: a render condition after the cut reading a counter reported before it (the report lands at completion; serial replay knows it is pending,
// rc_note, a later worker does not). Records are counted (rec) to place them; final_cond is the last condition of the whole submission (the first pass).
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
// The cut of a submission's lists: the record the second piece starts at and the list it is in; NULL when it is too small or has no cut near the middle.
// Two walks: the first for the totals (draws, the last condition and signal), the second to pick with them
static const void *split_pick2(const uint64_t *h, int n, int *list, uint32_t *total, uint32_t *before) {
    uint32_t draws = 0, at = 0; const uint8_t *cut = NULL; int cl = 0; uint64_t budget = 1u << 24; split_state ss = {0};
    for (int i = 0; i < n; i++) if (h[i] && split_count((const uint8_t *)(uintptr_t)h[i], 0, &budget, &draws, &cut, &at, &cl, i, UINT32_MAX, &ss)) return NULL;
    *total = draws; if (draws < SPLIT_MIN_NOW || ss.waits) return NULL;   // (any wait: its signal may be in either half or an earlier submission of copy 0's)
    uint64_t last_cond = ss.last_cond, last_signal = ss.last_signal; draws = 0; at = 0; cut = NULL; budget = 1u << 24;
    ss = (split_state){0}; ss.final_cond = last_cond; ss.final_signal = last_signal;
    for (int i = 0; i < n; i++) if (h[i] && split_count((const uint8_t *)(uintptr_t)h[i], 0, &budget, &draws, &cut, &at, &cl, i, *total / 2, &ss)) return NULL;
    if (!cut || at < *total / 4 || at > *total - *total / 4) return NULL;
    *list = cl; *before = at; return cut;
}
// The same pick in one walk (split_pick_n): the candidates are kept with what the second walk would test (the first report before them, their record number
// and draws) and tested once the walk has the totals, in walk order, so the earliest of equally near ones wins as before. The walks cost the translation
// thread 1.9 % of its samples (PS5, 2026-12-04). More than SPLIT_CANDS candidates: the two walks. NXRT_VK_SPLIT_ONEPASS=0: always the two walks
#ifndef SPLIT_CANDS
#define SPLIT_CANDS 4096   // (the test lowers it). 256 was too few: the opening view's big submission has about 430 target changes (survey, 2026-12-04)
#endif
int vkc_int(const char *name, int def);
// The cuts of a submission among `ways` workers (NXRT_VK_SPLIT_WAYS, 2 to SPLIT_WAYS_MAX): cut k (0-based) nearest (k + 1) / ways of the draws, each a
// candidate that passes the same tests as the one cut of two ways (every test is about the records on either side of that one cut, so any set of
// passing cuts is valid), in walk order, each piece at least half of an even share. When `ways` pieces cannot be had, fewer are tried; with 2 the pick
// is split_pick's exactly (the nearest to half, the earliest of equally near ones, a quarter at least on each side). Returns the number of cuts (0: none),
// with each one's record, list and the draws before it; *total: the submission's draws. More than SPLIT_CANDS candidates: one cut by the two walks
enum { SPLIT_WAYS_MAX = 4 };
static int split_pick_n(const uint64_t *h, int n, int ways, const void **cut, int *list, uint32_t *before, uint32_t *total) {
    static int one = -1; if (one < 0) one = vkc_int("split_onepass", 1);
    if (ways > SPLIT_WAYS_MAX) ways = SPLIT_WAYS_MAX;
    if (ways < 2) return 0;
    if (!one) { const void *c = split_pick2(h, n, list, total, before); if (!c) return 0; cut[0] = c; return 1; }
    static split_cand c[SPLIT_CANDS]; static int ok[SPLIT_CANDS];   // (one caller: hle_nvn.c's aq_main)
    uint32_t draws = 0, at = 0; const uint8_t *cp = NULL; int cl = 0; uint64_t budget = 1u << 24;
    split_state ss = {0}; ss.cand = c; ss.maxcand = SPLIT_CANDS;
    for (int i = 0; i < n; i++) if (h[i] && split_count((const uint8_t *)(uintptr_t)h[i], 0, &budget, &draws, &cp, &at, &cl, i, UINT32_MAX, &ss)) return 0;
    *total = draws; if (draws < SPLIT_MIN_NOW || ss.waits) return 0;
    if (ss.overflow) { const void *x = split_pick2(h, n, list, total, before); if (!x) return 0; cut[0] = x; return 1; }
    int nok = 0;   // ok: the candidates that pass, in walk order
    for (int k = 0; k < ss.ncand; k++) {
        const split_cand *x = &c[k];
        if (x->first_report && x->first_report < x->rec && ss.last_cond > x->rec) continue;   // a condition after the cut reads a report before it
        if (!(ss.last_signal < x->rec)) continue;                                            // a signal after the cut
        ok[nok++] = k;
    }
    for (int w = ways; w >= 2; w--) {
        int pick[SPLIT_WAYS_MAX - 1], from = 0, good = 1;
        for (int k = 0; k < w - 1 && good; k++) {
            uint32_t target = (uint32_t)((uint64_t)draws * (uint64_t)(k + 1) / (uint64_t)w); int best = -1;
            for (int j = from; j < nok; j++) {
                uint32_t d = c[ok[j]].draws, bd = best < 0 ? 0 : c[ok[best]].draws;
                if (best < 0 || (d > target ? d - target : target - d) < (bd > target ? bd - target : target - bd)) best = j;
            }
            if (best < 0) good = 0; else { pick[k] = best; from = best + 1; }
        }
        if (!good) continue;
        uint32_t min = draws / (2 * (uint32_t)w), prev = 0;   // every piece at least half an even share (two ways: a quarter, as split_pick)
        for (int k = 0; k < w - 1 && good; k++) { uint32_t d = c[ok[pick[k]]].draws; if (d - prev < min) good = 0; prev = d; }
        if (!good || draws - prev < min) continue;
        for (int k = 0; k < w - 1; k++) { const split_cand *x = &c[ok[pick[k]]]; cut[k] = x->p; list[k] = x->list; before[k] = x->draws; }
        return w - 1;
    }
    return 0;
}
static const void *split_pick(const uint64_t *h, int n, int *list, uint32_t *total, uint32_t *before) {   // one cut, two ways
    const void *cut[1]; int m = split_pick_n(h, n, 2, cut, list, before, total);
    return m ? cut[0] : NULL;
}

// ---------- Where a submission could be cut (NXRT_VK_SPLIT_SURVEY=1: a log line for some big submissions; measurement only) ----------
// Every record boundary at depth 0 is a possible cut, at a target change (what split_pick_n takes) or inside a pass (a cut there would end the pass and
// begin it again with its contents loaded: not done yet). A boundary passes the same tests as a candidate: no condition in force, no signal after it,
// no condition after it reading a report before it. The line gives, for 2 to 4 pieces with each kind, the largest piece (% of the draws) the nearest
// passing boundaries leave, so whether even pieces exist inside the passes when the target changes do not give them
typedef struct { uint64_t rec, first_report; uint32_t draws; uint8_t rt; } survey_b;
typedef struct { survey_b *b; int nb, cap, cond, waits, ncall_draws, maxcall, passes; uint64_t rec, first_report, last_cond, last_signal; uint32_t draws, pass_draws, max_pass; split_state rt; } survey_t;
static int survey_walk(survey_t *v, const uint8_t *p, int depth, uint64_t *budget) {
    for (;;) {
        op_hdr h; memcpy(&h, p, sizeof h);
        if (!(*budget)--) return -1;
        if (h.op >= OP_COUNT_ || h.size < 8 || (h.size & 7) || (h.op != OP_END && h.size > (64u << 20))) return -1;
        const uint8_t *a = p + 8;
        v->rec++;
        if (!depth && v->draws && !v->cond && h.op != OP_END && v->nb < v->cap) {
            int rt = h.op == OP_SET_RT && split_same_bind(&v->rt, (const p_set_rt *)a) == 0;
            v->b[v->nb++] = (survey_b){v->rec, v->first_report, v->draws, (uint8_t)rt};
        } else if (h.op == OP_SET_RT) split_same_bind(&v->rt, (const p_set_rt *)a);
        switch (h.op) {
        case OP_END: return 0;
        case OP_JUMP: { const uint8_t *t; memcpy(&t, a, 8); if (!t) return -1; p = t; continue; }
        case OP_CALL: { uint64_t t; memcpy(&t, a, 8); if (depth >= 8 || !t) return -1; uint32_t d0 = v->draws;
                        if (survey_walk(v, (const uint8_t *)(uintptr_t)t, depth + 1, budget)) return -1;
                        if (!depth) { uint32_t d = v->draws - d0; v->ncall_draws += (int)d; if ((int)d > v->maxcall) v->maxcall = (int)d; } break; }
        case OP_SET_RT: { const p_set_rt *r = (const p_set_rt *)a; if (r->n > 0 || r->depth) { v->passes++; if (v->pass_draws > v->max_pass) v->max_pass = v->pass_draws; v->pass_draws = 0; } break; }
        case OP_RENDER_COND: { int m = ((const p_render_cond *)a)->mode; v->cond = m != 2; if (m < 2) v->last_cond = v->rec; break; }
        case OP_REPORT_COUNTER: if (!v->first_report) v->first_report = v->rec; break;
        case OP_SIGNAL_EVENT: v->last_signal = v->rec; break;
        case OP_WAIT_EVENT: v->waits++; break;
        case OP_DRAW: case OP_DRAW_IDX: case OP_DISPATCH: case OP_DRAW_TEX: v->draws++; v->pass_draws++; break;
        default: break;
        }
        p += h.size;
    }
}
static double survey_max_piece(const survey_t *v, int ways, int rt_only) {   // the largest piece (% of draws) with the nearest passing boundaries; 100: none
    uint32_t prev = 0, worst = 0; int from = 0;
    for (int k = 1; k < ways; k++) {
        uint32_t target = (uint32_t)((uint64_t)v->draws * (uint64_t)k / (uint64_t)ways); int best = -1;
        for (int j = from; j < v->nb; j++) {
            const survey_b *x = &v->b[j];
            if ((rt_only && !x->rt) || (x->first_report && x->first_report < x->rec && v->last_cond > x->rec) || !(v->last_signal < x->rec) || x->draws <= prev) continue;
            if (best < 0 || (x->draws > target ? x->draws - target : target - x->draws) < (v->b[best].draws > target ? v->b[best].draws - target : target - v->b[best].draws)) best = j;
        }
        if (best < 0) break;
        if (v->b[best].draws - prev > worst) worst = v->b[best].draws - prev;
        prev = v->b[best].draws; from = best + 1;
    }
    if (v->draws - prev > worst) worst = v->draws - prev;
    return v->draws ? 100.0 * worst / v->draws : 100.0;
}
static void split_survey(const uint64_t *h, int n, uint64_t seq) {
    static int on = -1, lines; static uint64_t seen; static survey_b *buf; enum { CAP = 1 << 16 };
    if (on < 0) { on = vkc_int("split_survey", 0); if (on) buf = malloc(CAP * sizeof *buf); if (!buf) on = 0; }
    if (!on || lines >= 400) return;
    survey_t v = {0}; v.b = buf; v.cap = CAP; uint64_t budget = 1u << 24;
    for (int i = 0; i < n; i++) if (h[i] && survey_walk(&v, (const uint8_t *)(uintptr_t)h[i], 0, &budget)) return;
    if (v.draws < SPLIT_MIN_NOW || (seen++ % 40)) return;   // one big submission in 40
    if (v.pass_draws > v.max_pass) v.max_pass = v.pass_draws;
    int nrt = 0, nok = 0, nrtok = 0;
    for (int j = 0; j < v.nb; j++) { const survey_b *x = &v.b[j]; int ok = !(x->first_report && x->first_report < x->rec && v.last_cond > x->rec) && v.last_signal < x->rec; nok += ok; nrt += x->rt; nrtok += ok && x->rt; }
    lines++;
    LOG("[nvn] split survey: op %llu, %u draws in %d lists, %d passes (largest %u draws), %d draws in calls (largest call %d), %d waits, last signal at record %llu of %llu; "
        "depth-0 boundaries %d (%d pass), target changes %d (%d pass); largest piece %% with target changes 2/3/4: %.0f/%.0f/%.0f, with any boundary: %.0f/%.0f/%.0f",
        (unsigned long long)seq, v.draws, n, v.passes, v.max_pass, v.ncall_draws, v.maxcall, v.waits, (unsigned long long)v.last_signal, (unsigned long long)v.rec,
        v.nb, nok, nrt, nrtok, survey_max_piece(&v, 2, 1), survey_max_piece(&v, 3, 1), survey_max_piece(&v, 4, 1), survey_max_piece(&v, 2, 0), survey_max_piece(&v, 3, 0), survey_max_piece(&v, 4, 0));
}
