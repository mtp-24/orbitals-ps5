"""The frame's wait chain from a console timeline (NXRT_NVN_TIMELINE=1, runtime/nvn/gfx/nvn_timeline.h), and what each translation design would
take out of the game's waits, replayed offline.

  chain_sim.py build/ps5/runs/tl1/on/timeline.txt [--min-wait-ms 1]

What it prints:
- the submissions: lists, draws, how long their lists were finished before the submit, queue delay, translation time, split share;
- the game's waits with a timeout that waited (>= --min-wait-ms): their translation and GPU parts, the submission whose fence they wait on, how much
  of that submission was submitted before the wait began, and what was queued ahead;
- the replay: worker 0's queue run again from the submit times with each op's measured translation time, then under each design, and the waits'
  translation parts recomputed from when the awaited submission would be done. The GPU part is left as measured (a design that ends translation
  earlier also starts the GPU earlier; that is not counted, so the gains are a floor in that respect, and a ceiling in that the model has no
  contention for cores).
"""
import argparse, collections, statistics, sys

T = dict(SUBMIT=1, SUBLIST=2, QFENCE=3, OP_BEGIN=4, OP_END=5, SPLIT=6, W1_BEGIN=7, W1_WALKED=8, W1_END=9, DONE=10,
         WAIT_BEGIN=11, WAIT_TR=12, WAIT_END=13, BEGINREC=14, ENDREC=15, CBFENCE=16, PUBLISH=17)
AQ_SEQ = 1 << 62
SPLIT_MIN = 1200


def load(path):
    ev = []
    for line in open(path):
        if line.startswith('#'): continue
        t, ty, th, a, b, c = line.split()
        ev.append((int(t), int(ty), th, int(a, 16), int(b, 16), int(c, 16)))
    ev.sort(key=lambda e: e[0])
    return ev


def windows(ev, gap=1_000_000_000):
    """the capture windows: runs of events with no gap over 1 s"""
    out, cur = [], []
    for e in ev:
        if cur and e[0] - cur[-1][0] > gap: out.append(cur); cur = []
        cur.append(e)
    if cur: out.append(cur)
    return out


class Sub:
    def __init__(s, seq): s.seq = seq; s.submit = s.begin = s.end = s.done = s.w1b = s.w1w = s.w1e = None; s.lists = []; s.total = 0; s.before = 0; s.kind = 1; s.fences = []; s.ready = s.rec_begin = None


def analyse(ev):
    subs = {}; endrec = {}; waits = []; open_w = {}; publish = {}; cbf = []; begun = {}; recspan = {}
    w0_thread = None
    def sub(seq): return subs.setdefault(seq, Sub(seq))
    for t, ty, th, a, b, c in ev:
        if ty == T['SUBMIT']: sub(a).submit = t
        elif ty == T['SUBLIST']: sub(a).lists.append(b)
        elif ty == T['OP_BEGIN']: s = sub(a); s.begin = t; s.kind = b; w0_thread = th
        elif ty == T['OP_END']: sub(a).end = t
        elif ty == T['SPLIT']: s = sub(a); s.total = b; s.before = c
        elif ty == T['W1_BEGIN']: s = sub(a); s.w1b = t if s.w1b is None else min(s.w1b, t); s.pieces = getattr(s, 'pieces', 0) + 1   # b: the worker (several with NXRT_VK_SPLIT_WAYS > 2)
        elif ty == T['W1_WALKED']: s = sub(a); s.w1w = t if s.w1w is None else max(s.w1w, t)
        elif ty == T['W1_END']: s = sub(a); s.w1e = t if s.w1e is None else max(s.w1e, t)
        elif ty == T['DONE']: sub(a).done = t
        elif ty == T['BEGINREC']: begun[a] = t
        elif ty == T['ENDREC']:
            endrec.setdefault(b, []).append(t)
            if a in begun: recspan.setdefault(b, []).append((begun.pop(a), t))
        elif ty == T['CBFENCE']: cbf.append((t, th, a))
        elif ty == T['PUBLISH']: publish.setdefault(a, []).append((t, b))
        elif ty == T['WAIT_BEGIN']: open_w[(th, a)] = dict(th=th, sync=a, begin=t, kind=c >> 1, value=b, tr=None, end=None)
        elif ty == T['WAIT_TR']:
            w = open_w.get((th, a))
            if w: w['tr'] = t
        elif ty == T['WAIT_END']:
            w = open_w.pop((th, a), None)
            if w and w['tr'] is not None: w['end'] = t; waits.append(w)
    # which submission each command-buffer fence belongs to: the op translating on that thread at that time
    spans = sorted((s.begin, s.end, s.seq) for s in subs.values() if s.begin and s.end and s.kind == 1)
    w1spans = sorted((s.w1b, s.w1e, s.seq) for s in subs.values() if s.w1b and s.w1e)
    def owner(t):
        for b, e, q in spans:
            if b <= t <= e: return q
        for b, e, q in w1spans:
            if b <= t <= e: return q
        return None
    fence_sub = {}   # sync -> [(time met, seq)]
    for t, th, a in cbf:
        q = owner(t)
        if q is not None: fence_sub.setdefault(a, []).append((t, q)); subs[q].fences.append(t)
    for s in subs.values():   # how long before the submit its lists were finished
        s.ready = None
        if s.submit is None: continue
        last = None
        for h in s.lists:
            ts = [x for x in endrec.get(h, []) if x <= s.submit]
            if ts: last = max(last or 0, max(ts))
        s.ready = last
        firsts = [max((x for x in recspan.get(h, []) if x[1] <= s.submit), key=lambda x: x[1])[0] for h in s.lists if any(x[1] <= s.submit for x in recspan.get(h, []))]
        s.rec_begin = min(firsts) if firsts else None
    # each wait's awaited submission: an unfenced sync gets the submission whose replay met its fence first after the wait began (a sync object is
    # reused every frame, so a fence met before the wait is an older use of it); a queued fence (AQ_SEQ) names its op
    for w in waits:
        w['sub'] = None
        if w['kind'] == 0:
            cands = [(t, q) for t, q in fence_sub.get(w['sync'], []) if t >= w['begin']]
            if cands: w['sub'] = min(cands)[1]
        elif w['value'] & AQ_SEQ: w['sub'] = w['value'] & ~AQ_SEQ
    return subs, waits


def finish_time(s):
    """when a submission is done (its commit): the later of worker 0's end and a split second half's end"""
    ends = [x for x in (s.end, s.w1e, s.done) if x]
    return max(ends) if ends else None


def replay(subs, model):
    """worker 0's queue run again: an op starts at max(when it may start, the previous op's end) and lasts its modelled time; returns seq -> end"""
    order = sorted(q for q, s in subs.items() if s.begin and s.end)
    t_prev = None; out = {}
    for q in order:
        s = subs[q]
        start_at, dur = model(s)
        st = start_at if t_prev is None else max(start_at, t_prev)
        out[q] = st + dur; t_prev = out[q]
    return out


def measured(s):
    fin = finish_time(s)
    return (s.submit if s.submit is not None else s.begin), fin - s.begin


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('timeline'); ap.add_argument('--min-wait-ms', type=float, default=1.0)
    a = ap.parse_args()
    ev = load(a.timeline)
    wins = windows(ev)
    print(f'{len(ev)} events in {len(wins)} windows')
    tot = collections.Counter(); nframes = 0
    rows = []
    for wi, w in enumerate(wins):
        subs, waits = analyse(w)
        span = (w[-1][0] - w[0][0]) / 1e9
        presents = sum(1 for s in subs.values() if s.kind == 2 and s.end)
        draws = sum(s.total for s in subs.values() if s.kind == 1)
        if not presents: continue
        nframes += presents
        sb = [s for s in subs.values() if s.kind == 1 and s.begin and s.end and s.submit is not None]
        big = [s for s in sb if s.total >= SPLIT_MIN]
        waits = [x for x in waits if (x['end'] - x['begin']) / 1e6 >= a.min_wait_ms]
        trw = sum(x['tr'] - x['begin'] for x in waits) / 1e6; gpw = sum(x['end'] - x['tr'] for x in waits) / 1e6
        # the designs
        def ideal2(s): st, d = measured(s); return st, d / 2
        def at_endrec(s): st, d = measured(s); return (min(st, s.ready) if s.ready else st), d
        def at_begin(s): st, d = measured(s); return (min(st, s.rec_begin) if s.rec_begin else st), d   # translation keeps pace with the recording from its start
        def nway(n):
            def m(s):
                st, d = measured(s)
                if s.w1b and s.w1w and s.w1e:   # split now: worker 1's walk covered the first half's records, so a full walk costs about twice it.
                    # Worker k of n walks k/n of the records, then translates 1/n of the work; the last one ends the submission
                    walk_full = 2 * (s.w1w - s.w1b); work = (s.end - s.begin) + (s.w1e - s.w1w)
                    return st, walk_full * (n - 1) / n + work / n
                return st, d
            return m
        designs = [('measured', measured), ('translation 2x faster', ideal2), ('start at EndRecording', at_endrec),
                   ('start at BeginRecording', at_begin), ('3-way split', nway(3)), ('4-way split', nway(4)), ('BeginRecording + 4-way', lambda s: (at_begin(s)[0], nway(4)(s)[1])),
                   ('BeginRecording + 2-way', lambda s: (at_begin(s)[0], nway(2)(s)[1])),
                   ('2-way split (model check: ~0)', nway(2)), ('no split (1-way)', nway(1)), ('translation 0.95x', lambda s: (measured(s)[0], measured(s)[1] * 0.95))]
        base_end = replay(subs, measured)
        for name, m in designs:
            ends = replay(subs, m); save = 0.0
            for x in waits:
                q = x['sub']
                if q is None or q not in ends or q not in base_end: continue
                tr_now = x['tr'] - x['begin']
                shift = base_end[q] - ends[q]   # how much earlier the awaited submission would be done
                save += min(tr_now, max(0, shift))   # (clamped: the replay is open-loop, so a slower design backs the queue up without bound)
            tot[name] += save / 1e6
        tot['tr wait'] += trw; tot['gpu wait'] += gpw
        if wi < 40:
            assigned = sum(1 for x in waits if x['sub'] is not None)
            lead = [(s.submit - s.ready) / 1e6 for s in sb if s.ready]
            qd = [(s.begin - s.submit) / 1e6 for s in sb]
            rows.append(f'window {wi}: {span:.1f} s, {presents} frames, {draws / presents:.0f} draws a frame, {len(sb) / presents:.1f} submissions a frame '
                        f'({len(big) / presents:.1f} of {SPLIT_MIN}+ draws); waits {len(waits) / presents:.1f} a frame ({assigned} of {len(waits)} tied to a submission), '
                        f'translation part {trw / presents:.1f} ms, GPU part {gpw / presents:.1f} ms a frame; lists finished before submit by median '
                        f'{statistics.median(lead) if lead else 0:.2f} ms; queue delay median {statistics.median(qd) if qd else 0:.2f} ms')
            for x in waits[:6] if wi == 0 else []:
                q = x['sub']; s = subs.get(q) if q is not None else None
                if s and s.submit is not None and s.begin and s.end:
                    rows.append(f'   wait {(x["end"] - x["begin"]) / 1e6:5.1f} ms (translation {(x["tr"] - x["begin"]) / 1e6:5.1f}): on submission {q} with {s.total} draws, '
                                f'submitted {(s.submit - x["begin"]) / 1e6:+.1f} ms from the wait, lists finished {(s.ready - x["begin"]) / 1e6 if s.ready else float("nan"):+.1f}, '
                                f'translated {(s.begin - x["begin"]) / 1e6:+.1f} .. {(finish_time(s) - x["begin"]) / 1e6:+.1f}, fences met at '
                                + ', '.join(f'{(f - x["begin"]) / 1e6:+.1f}' for f in s.fences[:4]))
    print('\n'.join(rows))
    if not nframes: sys.exit('no frames')
    print(f'\nper frame over {nframes} frames: the game waits {tot["tr wait"] / nframes:.2f} ms on translation and {tot["gpu wait"] / nframes:.2f} ms on the GPU')
    for name in ('translation 2x faster', 'start at EndRecording', 'start at BeginRecording', '3-way split', '4-way split', 'BeginRecording + 4-way', 'BeginRecording + 2-way', '2-way split (model check: ~0)', 'no split (1-way)', 'translation 0.95x'):
        print(f'  {name:30s} takes {tot[name] / nframes:5.2f} ms a frame out of the translation wait')


if __name__ == '__main__':
    main()
