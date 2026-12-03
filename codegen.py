# SwitchRecomp - Copyright 2026 MZ Labs
# Licensed under the GNU Affero General Public License v3.0, see LICENSE.txt and NOTICE.txt.
# Forks and derived works have to keep the credit to SwitchRecomp by MZ Labs and the startup screen.
"""
codegen: analysis -> C.
  - function discovery (.eh_frame, symbols, reloc targets, BL targets, hints)
  - one C function per guest function, gotos between blocks, switch on entry
  - fallback interpreter from the same a64.py templates
  - output split into chunks so they compile in parallel
"""
import array, bisect, re, sys
from pathlib import Path
import a64
from a64 import lit, TABLE

UNCOND = ('b', 'br', 'ret', 'brk')

# The TV resolution option wraps this parser through the runtime dispatch table
# (runtime/orbitals_settings.c). Calls to this entry must reach that table.
# The NSO loader trims the trailing zero padding from build IDs.
ORBITALS_MAIN_BUILD_ID = bytes.fromhex('0f8ef52cf4eee37628f366a539d5d6ad')
_ABI_HEADER = (Path(__file__).with_name('runtime') / 'module_abi.h').read_text(encoding='ascii')
_HOOK = {name: int(value, 16) for directive, name, value in
         (line.split() for line in _ABI_HEADER.splitlines() if line.startswith('#define SWR_ORBITALS_'))}
ORBITALS_RES_PARSER = _HOOK['SWR_ORBITALS_PARSE_RES']


# Direct branches to these hooks must use the runtime dispatch table.
DYNAMIC_CALLS = {ORBITALS_MAIN_BUILD_ID.hex(): (ORBITALS_RES_PARSER, 0x40c5020, 0x40c5ce0)}


def dynamic_call_targets(mods):
    targets = set()
    for mod in mods:
        if getattr(mod, 'name', None) != 'main':
            continue
        for entry in DYNAMIC_CALLS.get(bytes(mod.build_id).rstrip(b'\0').hex(), ()):
            offset, size = mod.text
            if not offset <= entry or entry + 4 > offset + size:
                continue
            if entry == ORBITALS_RES_PARSER and (entry + 8 > offset + size or (
                    mod.word(entry), mod.word(entry + 4)) != (
                        _HOOK['SWR_ORBITALS_PARSE_RES_INSN1'], _HOOK['SWR_ORBITALS_PARSE_RES_INSN2'])):
                continue
            targets.add(mod.base + entry)
    return targets


# ======================================================================= analysis
class Func:
    __slots__ = ('start', 'addrs', 'leaders', 'mod', 'has_br', 'name', 'aset')

    def __init__(self, start, addrs, mod):
        self.start = start; self.addrs = addrs; self.mod = mod
        self.leaders = set(); self.has_br = False; self.name = 'F_%X' % start
        # .eh_frame functions as ranges, a set of every address gets huge on big games
        self.aset = addrs if isinstance(addrs, range) else set(addrs)


_PLAIN = (1, 'x')


class Program:
    def __init__(self, mods, hints=()):
        self.mods = mods
        self.hints = set(hints)
        self.dyn_calls = dynamic_call_targets(mods)
        self._lastm = None
        for m in mods:
            m._t0 = m.base + m.text[0]; m._t1 = m._t0 + m.text[1]
            # unpack all of .text in one go
            o = m.text[0]; n = m.text[1] // 4
            m._words = array.array('I', bytes(m.image[o:o + n * 4]))
            if sys.byteorder != 'little': m._words.byteswap()
        # keep only control flow per instruction (1 byte state each); storing the C for everything
        # doesn't fit in RAM for ~100 MB of code
        self.cf = {}              # addr -> (w, branch tuple or None)
        for m in mods: m._st = bytearray(m.text[1] // 4 + 1)   # 0 unseen, 1 plain, 2 in cf

    def mod_of(self, a):
        m = self._lastm   # usually the same module as last call
        if m is not None and m._t0 <= a < m._t1: return m
        for m in self.mods:
            if m._t0 <= a < m._t1:
                self._lastm = m; return m
        return None

    def word(self, a):
        m = self.mod_of(a)
        if not m: return None
        return m._words[(a - m._t0) >> 2]

    def decode(self, a):
        """instruction + its C, only needed at emit time (a64 caches C per encoding)"""
        m = self._lastm
        if m is None or not (m._t0 <= a < m._t1):
            m = self.mod_of(a)
            if not m: return (None, None)
        w = m._words[(a - m._t0) >> 2]
        try:
            res = a64.emit_static(w, a)
        except Exception as e:
            raise RuntimeError('error translating %08X at %X: %s' % (w, a, e))
        return (w, res)

    def decode_cf(self, a):
        """analysis view: (w, branch tuple | None | 'x' for a plain instruction)"""
        m = self._lastm
        if m is None or not (m._t0 <= a < m._t1):
            m = self.mod_of(a)
            if not m: return (None, None)
        i = (a - m._t0) >> 2
        st = m._st; k = st[i]
        if k == 1: return _PLAIN
        if k == 2: return self.cf[a]
        w = m._words[i]
        try:
            res = a64.emit_static(w, a)
        except Exception as e:
            raise RuntimeError('error translating %08X at %X: %s' % (w, a, e))
        if isinstance(res, tuple) or res is None:
            r = (w, res); self.cf[a] = r; st[i] = 2; return r
        st[i] = 1
        return _PLAIN

    # --------------------------------------------------------------------------
    def analyze(self, say=print):
        starts = {}      # addr -> end, None = needs exploring
        for m in self.mods:
            t0 = m.base + m.text[0]; t1 = t0 + m.text[1]
            for s, n in m.fde:
                a = m.base + s
                if t0 <= a < t1 and n > 0 and not a & 3:
                    starts[a] = min(a + n, t1)
            for f in m.funcs:
                starts.setdefault(m.base + f, None)
            for f in m.relptrs:
                starts.setdefault(m.base + f, None)
            starts.setdefault(t0, None)           # entry point
        for h in self.hints:
            if self.mod_of(h): starts.setdefault(h, None)
        # overlapping FDEs: keep the outermost as one function
        funcs = {}
        fde_sorted = sorted((a, e) for a, e in starts.items() if e)
        covered = []          # (start, end) of FDE ranges
        last_end = 0
        for a, e in fde_sorted:
            if a < last_end: continue
            covered.append((a, e)); last_end = e
        cstarts = [x[0] for x in covered]

        def inside_fde(a):
            i = bisect.bisect_right(cstarts, a) - 1
            return i >= 0 and covered[i][0] <= a < covered[i][1], (covered[i] if i >= 0 else None)

        for a, e in covered:
            funcs[a] = Func(a, range(a, e, 4), self.mod_of(a))
        known = set(cstarts) | set(funcs)   # build once, not per explored function
        # seeds with no FDE get explored recursively
        work = [a for a, e in starts.items() if not e]
        extra_entries = set()
        seen_seed = set()
        while work:
            a = work.pop()
            if a in seen_seed or a & 3: continue
            seen_seed.add(a)
            ok, rng = inside_fde(a)
            if ok:
                if a != rng[0]: extra_entries.add(a)
                continue
            if a in funcs or not self.mod_of(a): continue
            addrs = self.explore(a, known, work)
            if addrs: funcs[a] = Func(a, addrs, self.mod_of(a)); known.add(a)
        # BL to unknown targets -> more seeds
        changed = True
        rounds = 0
        pending = list(funcs.values())
        while changed and rounds < 8:
            changed = False; rounds += 1
            new = []; added = []
            for f in pending:
                for x in f.addrs:
                    w, r = self.decode_cf(x)
                    if isinstance(r, tuple) and r[0] in ('bl', 'b', 'bc'):
                        t = r[-1]
                        if isinstance(t, int) and t not in funcs and self.mod_of(t) and t not in seen_seed:
                            if r[0] != 'bl' and t in f.aset: continue
                            ok, rng = inside_fde(t)
                            if ok:
                                if r[0] == 'bl' and t != rng[0]: extra_entries.add(t)
                                continue
                            if r[0] == 'bl': new.append(t)
                            elif t < f.start or t > f.addrs[-1]: new.append(t)
            for a in new:
                if a in funcs or a in seen_seed: continue
                seen_seed.add(a)
                addrs = self.explore(a, known, None)
                if addrs:
                    nf = Func(a, addrs, self.mod_of(a)); funcs[a] = nf; known.add(a); added.append(nf); changed = True
            pending = added
        self.funcs = funcs
        self.extra_entries = extra_entries
        self.compute_leaders()
        ni = sum(len(f.addrs) for f in funcs.values())
        say('Functions: %d  instructions: %d' % (len(funcs), ni))
        return funcs

    def explore(self, a, stops, work):
        """walk from a, stopping at other known functions"""
        seen = set(); todo = [a]
        while todo and len(seen) <= 200000:     # runaway walk into data: stop for good, not per branch
            x = todo.pop()
            while True:
                if x in seen or (x != a and x in stops): break
                w, r = self.decode_cf(x)
                if w is None: break
                seen.add(x)
                if r is None: break
                if isinstance(r, tuple):
                    k = r[0]
                    if k == 'bc':
                        t = r[2]
                        if self.mod_of(t): todo.append(t)
                    elif k == 'b':
                        t = r[1]
                        if self.mod_of(t) and t not in stops and abs(t - a) < 0x100000: todo.append(t)
                        break
                    elif k in ('br', 'ret', 'brk'):
                        break
                    elif k == 'bl':
                        if work is not None and self.mod_of(r[1]): work.append(r[1])
                x += 4
                if len(seen) > 200000: break
        return sorted(seen)

    def compute_leaders(self):
        entry_points = sorted(self.extra_entries | self.hints)
        for f in self.funcs.values():
            s = f.aset
            L = {f.start}
            prev_term = False
            for x in f.addrs:
                if prev_term: L.add(x)
                w, r = self.decode_cf(x)
                prev_term = False
                if isinstance(r, tuple):
                    k = r[0]
                    if k in ('b', 'bc'):
                        t = r[-1]
                        if t in s: L.add(t)
                    if k in ('bl', 'blr'): L.add(x + 4)
                    if k in UNCOND: prev_term = True
                    if k == 'br': f.has_br = True
                elif r is None:
                    prev_term = True
            first = bisect.bisect_left(entry_points, f.addrs[0])
            end = bisect.bisect_right(entry_points, f.addrs[-1], first)
            L.update(e for e in entry_points[first:end] if e in s)
            f.leaders = {x for x in L if x in s}


# ======================================================================= emit
def fix_undef(code, pc, w, st='', ld=''):
    if 'UNDEF()' not in code: return code
    call = 'c->rt->undef(c,%s,%s)' % (lit(pc), lit(w))
    if st or ld: call = '(%s%s%s)' % ('FL_ST(), ' if st else '', call, ', FL_LD()' if ld else '')
    return code.replace('UNDEF()', call)


# NZCV in a local of the lifted function (cpu.h NZCV F_, FL_INIT, FL_ST, FL_LD). An instruction's C goes one of three ways:
#   - it touches the flags only through these helpers and c->n/z/cf/vf: rewritten to work on F_ (cpu.h *_f);
#   - it passes c to something else: kept as it is, on the CPU's flags, with F_ stored before it and loaded after,
#     unless that something is known not to touch the flags (_FLAG_FREE: cpu.h and cpu_helpers.c, where nothing reads or
#     writes c->n/z/cf/vf but fp_cmp*, swr_mrs and swr_msr; swr_simd included);
#   - neither: unchanged.
_FLAG_FIELD = re.compile(r'\bc->(n|z|cf|vf)\b')
_FLAG_CALL = re.compile(r'\b(adds64|adds32|subs64|subs32|sbcs64|sbcs32|logic64|logic32|fcmp_|set_nzcv|cond_ok)\(c,')
_FLAG_GET = re.compile(r'\bget_nzcv\(c\)')
_FLAG_FREE = re.compile(r'\b(swr_simd|v_qdmulh16|v_fmla32|v_f3_32|v_f3_64|ldx|stx|ldxp|stxp)\(c,')
_BARE_C = re.compile(r'\bc\b(?!->)|\bc->rt->')
# what an instruction on F_ does to it: the helpers that set all four flags, reads of single flags, and the rest
_FL_KILL = re.compile(r'\b(adds64|adds32|subs64|subs32|sbcs64|sbcs32|logic64|logic32|fcmp_|set_nzcv)_f\(&F_,')
_FL_READ_ALL = re.compile(r'\b(cond_ok_f|get_nzcv_f)\(&F_')
_FL_FIELD = re.compile(r'\bF_\.(n|z|cf|vf)\b(\s*=(?!=))?')
_FL_BIT = {'n': 1, 'z': 2, 'cf': 4, 'vf': 8}
FL_ALL = 15
# where F_ is stored: False keeps only the stores the sync points and exits need (no eager or edge stores below); the
# results are the same bits either way. tests/a64/flags_diff.py runs both
NZCV_PLACE = True


_FL_MEMO = {}     # a64 hands out the same C for the same encoding: a game has far fewer distinct texts than instructions


def flags_local(code):
    """(C on F_, True) when code touches the flags only in the ways F_ handles; (code, False) when it needs the CPU's
    flags (stored before, loaded after); (code, None) when it has nothing to do with the flags"""
    r = _FL_MEMO.get(code)
    if r is None:
        if len(_FL_MEMO) > 1 << 20: _FL_MEMO.clear()
        r = _FL_MEMO[code] = _flags_local(code)
    return r


def _flags_local(code):
    rest = _FLAG_FREE.sub('', _FLAG_GET.sub('', _FLAG_CALL.sub('', _FLAG_FIELD.sub('', code))))
    if _BARE_C.search(rest.replace('UNDEF()', '')): return code, False
    new = _FLAG_GET.sub('get_nzcv_f(&F_)', _FLAG_CALL.sub(r'\1_f(&F_,', _FLAG_FIELD.sub(r'F_.\1', code)))
    return new, (True if new != code else None)


_FE_MEMO = {}


def flags_effect(code):
    r = _FE_MEMO.get(code)
    if r is None:
        if len(_FE_MEMO) > 1 << 20: _FE_MEMO.clear()
        r = _FE_MEMO[code] = _flags_effect(code)
    return r


def _flags_effect(code):
    """(flags read, all four set, any set) of C on F_. In every template the reads come before the writes (a condition,
    a carry in). All four are set only by one helper call that always runs, or CCMP's 'if(...) helper; else set_nzcv';
    any other write (RMIF's) counts as a read of all four and no kill"""
    use = 0; write = False
    if _FL_READ_ALL.search(code): use = FL_ALL
    for m in _FL_FIELD.finditer(code):
        if m.group(2): use = FL_ALL; write = True
        else: use |= _FL_BIT[m.group(1)]
    kills = _FL_KILL.findall(code)
    kill = False
    if kills:
        write = True
        if 'if(' not in code or re.match(r'^if\(.*\) \(?(void\)|fcmp__f)[^;]*; else set_nzcv_f\(&F_,[^;]*\);$', code):
            kill = True
        else: use = FL_ALL
    if write and not kill: use = FL_ALL
    return use, kill, write


def emit_function(prog, f, funcs, nzcv_local=True):
    s = f.addrs; sset = set(s)
    L = f.leaders
    # SWR_FN (cpu.h): guest memory M as a restrict parameter. So that a loop which only reads guest memory still sees
    # other threads' stores (a poll), every backward branch and every jump through D_ is a compiler barrier (CBAR):
    # without one the compiler may hoist the load out of the loop and spin forever (tests/test_lift_alias.py)
    dec = [prog.decode(x) for x in s]
    need_d = len(L) > 1
    # None: no flag work here (or nzcv_local off, tests/a64/flags_diff.py's reference): the flags stay on the CPU
    fl = flags_plan(f, s, dec, need_d) if nzcv_local else None
    idx = {x: i for i, x in enumerate(s)} if fl else None
    out = ['SWR_FN(%s)' % f.name]
    if fl:
        out.append(' FL_INIT();')        # every entry comes through here, the dispatch's (D_) too
    if need_d:
        out.append(' if(UNLIKELY(e!=%s)){ c->pc=e; goto D_; }' % lit(f.start))
    else:
        out.append(' if(UNLIKELY(e!=%s)){ CALLDYN(e); return; }' % lit(f.start))
    if s and s[0] != f.start:
        out.append(' goto L_%X;' % f.start)

    dyn = getattr(prog, 'dyn_calls', ())
    # the flags to the CPU before anything outside the function can see them (when F_ was set since the CPU's were last
    # right), and back after anything that may have changed them comes back (when something reads them before they are set)
    def st(i): return 'FL_ST(); ' if fl and fl['st'][i] else ''
    def ld(i): return ' FL_LD();' if fl and fl['ld'][i] else ''
    def op(i, o): return fl['code'][i] if fl and isinstance(o, str) and i in fl['code'] else o

    def tail(t, sti=''):
        if t in funcs and t not in dyn: return '{ %s%s(c,%s); return; }' % (sti, funcs[t].name, lit(t))
        return '{ %sCALLDYN(%s); return; }' % (sti, lit(t))

    def call(t, sti, ldi):
        if t in funcs and t not in dyn: return '%s%s(c,%s);%s' % (sti, funcs[t].name, lit(t), ldi)
        return '%sCALLDYN(%s);%s' % (sti, lit(t), ldi)

    def local(t, x):   # a branch inside the function: a backward one closes a loop, so it is a barrier (above)
        if fl and (idx[x], idx[t]) in fl['estore']: return ('{ CBAR(); FL_ST(); goto L_%X; }' if t <= x else '{ FL_ST(); goto L_%X; }') % t
        return ('{ CBAR(); goto L_%X; }' if t <= x else 'goto L_%X;') % t

    for i, x in enumerate(s):
        if x in L: out.append('L_%X:' % x)
        w, r = dec[i]
        nxt = x + 4
        sto = 'FL_ST(); ' if fl and fl['dout'][i] else ''   # the store of a tail after this instruction
        if w is None or r is None:
            out.append(' %sc->pc=%s; c->rt->undef(c,%s,%s); return;' % (st(i), lit(x), lit(x), lit(w or 0)))
            continue
        if isinstance(r, str):
            if r and not fl: out.append(' ' + fix_undef(r, x, w))
            elif r:
                code, k = fl['body'][i]
                if k is False: out.append(' %s%s%s' % (st(i), fix_undef(code, x, w), ld(i)))   # on the CPU's flags
                else: out.append(' ' + fix_undef(code, x, w, st(i), ld(i)) + (' FL_ST();' if fl['eager'][i] else ''))
        else:
            k = r[0]
            if k == 'b':
                t = r[1]
                out.append(' ' + local(t, x) if t in sset else ' ' + tail(t, sto))
                continue
            if k == 'bc':
                cnd, t = op(i, r[1]), r[2]
                if cnd == '1':
                    out.append(' ' + local(t, x) if t in sset else ' ' + tail(t, sto)); continue
                out.append(' if(%s) %s' % (cnd, local(t, x) if t in sset else tail(t, sto)))
            elif k == 'bl':
                t = r[1]
                # the flags come back before the pc check: on that return the CPU's are the callee's
                out.append(' c->x[30]=%s; %s if(UNLIKELY(c->pc!=%s)) return;' % (lit(nxt), call(t, st(i), ld(i)), lit(nxt)))
            elif k == 'blr':
                out.append(' { u64 t_=%s; c->x[30]=%s; %sCALLDYN(t_);%s if(UNLIKELY(c->pc!=%s)) return; }' % (r[1], lit(nxt), st(i), ld(i), lit(nxt)))
            elif k == 'br':
                if need_d: out.append(' CBAR(); %sc->pc=%s; goto D_;' % (st(i), r[1]))   # stays in the function, F_ too
                else: out.append(' { u64 t_=%s; %sCALLDYN(t_); return; }' % (r[1], st(i)))
                continue
            elif k == 'ret':
                out.append(' %sc->pc=%s; return;' % (st(i), r[1])); continue
            elif k == 'svc':
                out.append(' c->pc=%s; %sc->rt->svc(c,%s);%s' % (lit(nxt), st(i), r[1], ld(i)))
            elif k == 'brk':
                out.append(' %sc->pc=%s; c->rt->brk(c,%s,%s); return;' % (st(i), lit(x), lit(x), r[1])); continue
        # fell off the end
        if nxt not in sset or (i + 1 < len(s) and s[i + 1] != nxt):
            out.append(' ' + tail(nxt, sto))
        elif fl and (i, i + 1) in fl['estore']:
            out.append(' FL_ST();')      # on the way into the next instruction only (flags_plan)
    if need_d:
        out.append('D_: switch(c->pc){')
        for x in sorted(L):
            out.append('  case %s: goto L_%X;' % (lit(x), x))
        out.append('  default: CALLDYN(c->pc); return; }')   # F_ is clean here: a BR to D_ stores it first
    out.append('}')
    return '\n'.join(out)


def flags_plan(f, s, dec, need_d):
    """where a function keeping NZCV in F_ stores it to the CPU and loads it back; None to leave the function on the CPU.
    A sync point is a call (BL, BLR), svc, an instruction kept on the CPU's flags, an undef; an exit is a return, a tail
    call, brk, an undef that returns, the dispatch's default. F_ is 'dirty' at a point when some path to it from the
    entry or the last sync point sets F_. Only then can the CPU's flags differ from the guest's: elsewhere the CPU holds
    the caller's flags or what the callee, svc or handler left, with nothing set since. So a sync point or an exit
    stores F_ only where it is dirty. F_ is 'live' after a sync point when some path from there reads F_, or reaches a
    store, before something sets all four: only then is F_ loaded back. Every load and store left out would only have
    moved the same bits again"""
    if not any(flags_local(r)[1] for w, r in dec if isinstance(r, str) and r) and \
            not any(flags_local(o)[1] is not None for w, r in dec if isinstance(r, tuple) for o in r[1:] if isinstance(o, str)):
        return None                                   # nothing here works on the flags
    n = len(s)
    idx = {x: i for i, x in enumerate(s)}
    body = {}; code = {}
    use = [0] * n; kill = [False] * n; write = [False] * n
    sync = [False] * n      # F_ to the CPU before (when dirty), back after (when live)
    term = [False] * n      # a sync point that leaves the function: it only stores
    undef = [False] * n     # an undef inside the instruction, taken or not
    hard = [False] * n      # an undef inside an instruction that works on F_: stored before and loaded after, always
    to_d = [False] * n      # a BR through the dispatch: stores when dirty, so that every leader is clean from D_
    tail = [False] * n      # a tail call after the instruction (a branch out, or the end of the code): stores when dirty
    succ = [[] for _ in range(n)]
    any_fl = False
    for i, (w, r) in enumerate(dec):
        x = s[i]; nxt = x + 4
        fall = True
        if w is None or r is None:
            sync[i] = term[i] = True; fall = False
        elif isinstance(r, str):
            if r:
                c_, k = flags_local(r); body[i] = (c_, k)
                if k is False: sync[i] = True
                else:
                    if k:
                        any_fl = True
                        use[i], kill[i], write[i] = flags_effect(c_)
                    if 'UNDEF()' in r:
                        undef[i] = True
                        if k: hard[i] = True; use[i] = FL_ALL; kill[i] = False; write[i] = True
        else:
            kd = r[0]
            for o in r[1:]:
                if isinstance(o, str):
                    c_, k = flags_local(o)
                    if k is False: return None                # a branch operand on the CPU's flags: none in a64.py
                    if k:
                        if kd != 'bc': return None                # flags in a target: none in a64.py
                        any_fl = True; code[i] = c_; use[i] |= flags_effect(c_)[0]
            if kd == 'b' or (kd == 'bc' and r[1] == '1'):
                if r[-1] in idx: succ[i].append(idx[r[-1]])
                else: tail[i] = True
                fall = False
            elif kd == 'bc':
                if r[2] in idx: succ[i].append(idx[r[2]])
                else: tail[i] = True
            elif kd in ('bl', 'blr', 'svc'):
                sync[i] = True
            elif kd == 'br':
                if need_d: succ[i].append(n); to_d[i] = True  # n: the dispatch, D_
                else: sync[i] = term[i] = True
                fall = False
            elif kd in ('ret', 'brk'):
                sync[i] = term[i] = True; fall = False
        if fall:
            if nxt not in idx or (i + 1 < n and s[i + 1] != nxt): tail[i] = True
            else: succ[i].append(i + 1)
    if not any_fl: return None
    D = n
    lead = sorted(idx[x] for x in f.leaders) if need_d else []
    succ.append(lead)
    pred = [[] for _ in range(n + 1)]
    for i in range(n + 1):
        for j in succ[i]: pred[j].append(i)
    # a store on a forward edge (estore: (from, to)) into a point that other paths reach clean, for 'if(x) call();':
    # without it the path that skips the call stays dirty, and so does the rest of the function, every call after it
    # storing F_ and loading it back. Only where the flags at that point go on to a store before being set (sr) and
    # not on a backward edge by the later rules (a loop that sets the flags would store them on every turn); the first `more` rule
    # can put one there, only when the loop header already stores on every path, so no turn stores more than before
    estore = set()
    # must: every path from this point reaches a store (a sync point, an exit, a BR to the dispatch) before all four are
    # set. An instruction that sets F_ where 'must' holds after it stores F_ right away (eager): the store has to happen on
    # every path anyway, and done there F_ need not stay in registers until the sync point (spills)
    must = [False] * (n + 1)
    work = list(range(n + 1)); inq = [True] * (n + 1)

    def must_out(i):
        return (bool(succ[i]) or i < n and tail[i]) and all(must[j] for j in succ[i])
    while work:
        i = work.pop(); inq[i] = False
        if i == D: v = must_out(i)
        else: v = sync[i] or to_d[i] or (not kill[i] and must_out(i))
        if v and not must[i]:
            must[i] = True
            for p in pred[i]:
                if not inq[p]: inq[p] = True; work.append(p)
    eager = [NZCV_PLACE and write[i] and not hard[i] and must_out(i) for i in range(n)]
    din = [False] * (n + 1); dout = [False] * (n + 1)

    def dirty():
        # ---- forward from the entry (clean) and the dispatch (clean: a BR to it stores first)
        for k in range(n + 1): din[k] = dout[k] = False
        work = list(range(n, -1, -1)); inq = [True] * (n + 1)
        while work:
            i = work.pop(); inq[i] = False
            d = any(dout[p] and (p, i) not in estore for p in pred[i])
            din[i] = d
            if i == D or to_d[i]: o = False
            elif sync[i]: o = d if term[i] else False
            elif eager[i]: o = False
            else: o = d or write[i]
            if o != dout[i]:
                dout[i] = o
                for j in succ[i]:
                    if not inq[j]: inq[j] = True; work.append(j)
    # sr: from this point the flags reach a store (a sync point, an exit, a BR to the dispatch) before all four are set
    sr = [False] * (n + 1)
    work = list(range(n + 1)); inq = [True] * (n + 1)
    while work:
        i = work.pop(); inq[i] = False
        if i == D: v = any(sr[j] for j in succ[i])
        else: v = sync[i] or to_d[i] or undef[i] or tail[i] or (not kill[i] and any(sr[j] for j in succ[i]))
        if v != sr[i]:
            sr[i] = v
            for p in pred[i]:
                if not inq[p]: inq[p] = True; work.append(p)
    for _ in range(n + 2):
        dirty()
        if not NZCV_PLACE: break
        more = set()
        # into a point from where the store is certain ('must'): store on the way in, F_ need not stay in registers
        for i in range(n):
            if dout[i]:
                more.update((i, j) for j in succ[i] if j < n and must[j] and not sync[j] and not to_d[j] and (i, j) not in estore)
        for j in range(n):
            if not sr[j] or not din[j]: continue
            ps = [p for p in pred[j] if (p, j) not in estore]
            if not any(not dout[p] for p in ps): continue      # every way in is dirty: nothing to gain
            more.update((p, j) for p in ps if dout[p] and p < j)
        if not more: break
        estore |= more
    dirty()                                          # dirty as the edge stores leave it
    estore = {e for e in estore if dout[e[0]]}       # an edge made clean by a later one stores nothing
    # ---- live, backward. A store is a use of all four
    lin = [0] * (n + 1); lout = [0] * (n + 1)
    work = list(range(n + 1)); inq = [True] * (n + 1)
    while work:
        i = work.pop(); inq[i] = False
        lo = 0
        for j in succ[i]: lo |= FL_ALL if (i, j) in estore else lin[j]
        lout[i] = lo
        if i == D: li = lo
        elif sync[i]: li = FL_ALL if din[i] else 0                 # stores (when dirty), then calls: nothing flows through
        elif to_d[i]: li = lo | (FL_ALL if din[i] else 0)          # stores (when dirty), F_ goes on
        else:
            after = lo | (FL_ALL if tail[i] and dout[i] or eager[i] else 0)
            st_ = FL_ALL if undef[i] and (din[i] or hard[i]) else 0
            li = use[i] | st_ | (0 if kill[i] else after)
        if li != lin[i]:
            lin[i] = li
            for p in pred[i]:
                if not inq[p]: inq[p] = True; work.append(p)
    st = [False] * n; ld = [False] * n
    for i in range(n):
        if sync[i] or to_d[i]:
            st[i] = din[i]
            ld[i] = sync[i] and not term[i] and lout[i] != 0
        elif undef[i]:
            st[i] = din[i] or hard[i]
            ld[i] = lout[i] != 0 or hard[i]
    return {'body': body, 'code': code, 'st': st, 'ld': ld, 'dout': dout[:n], 'estore': estore, 'eager': eager}


# ======================================================================= interpreter
def gen_interp(step_mode=False):
    """step_mode: execute a single instruction and return the next pc (tests)"""
    bodies = a64.gen_interp_cases()
    L = []
    fname = 'u64 swr_step(CPU* RESTRICT c, u32 w, u64 pc)' if step_mode else 'static void swr_interp(CPU* RESTRICT c, u64 e)'
    L.append(fname + '{')
    L.append(' u8* const M=c->mem;')
    if not step_mode:
        L.append(' u64 pc=e; u32 w; if(c->rt->note_hint) c->rt->note_hint(e);')
        L.append(' for(;;){')
        L.append('  w=RD32(pc);')
    L.append('  switch(w>>21){')
    buckets = a64.build_buckets()
    for top in range(1 << 11):
        lst = buckets[top]
        if not lst: continue
        L.append('  case %d:' % top)
        for i in lst:
            name, m, v, spec, fn = TABLE[i]
            L.append('   if((w&%su)==%su) goto E_%d;' % (hex(m), hex(v), i))
        L.append('   goto U_;')
    L.append('  default: goto U_; }')
    for i, (name, m, v, spec, fn) in enumerate(TABLE):
        L.append(' E_%d: /* %s */' % (i, name))
        cases = bodies[i]
        if spec:
            L.append('  switch(%s){' % a64.spec_index_expr(spec))
        for idx, (combo, decl, r) in enumerate(cases):
            body = interp_body(r, step_mode)
            if spec:
                L.append('  case %d: { %s%s }' % (idx, decl, body))
            else:
                L.append('  { %s%s }' % (decl, body))
        if spec:
            L.append('  default: goto U_; }')
    if step_mode:
        L.append(' U_: c->rt->undef(c,pc,w); return pc;')
        L.append(' N_: return pc+4;')
        L.append('}')
    else:
        L.append(' U_: c->pc=pc; c->rt->undef(c,pc,w); return;')
        L.append(' N_: pc+=4; continue;')
        L.append(' J_: { GuestFn f_=swr_lookup(c,pc); if(f_!=swr_interp_entry){ f_(c,pc); return; } continue; }')
        L.append(' }')
        L.append('}')
    return '\n'.join(L)


def interp_body(r, step):
    if r is None: return 'goto U_;'
    if isinstance(r, str):
        return (r + ' goto N_;').replace('UNDEF()', 'goto U_')
    k = r[0]
    if step:
        if k == 'b': return 'return %s;' % r[1]
        if k == 'bc': return 'if(%s) return %s; goto N_;' % (r[1], r[2])
        if k == 'bl': return '{ u64 t_=%s; c->x[30]=pc+4; return t_; }' % r[1]
        if k == 'blr': return '{ u64 t_=%s; c->x[30]=pc+4; return t_; }' % r[1]
        if k in ('br', 'ret'): return 'return %s;' % r[1]
        if k == 'svc': return 'c->pc=pc+4; c->rt->svc(c,%s); goto N_;' % r[1]
        if k == 'brk': return 'c->rt->brk(c,pc,%s); return pc;' % r[1]
    if k == 'b': return 'pc=%s; goto J_;' % r[1]
    if k == 'bc': return 'if(%s){ pc=%s; goto J_; } goto N_;' % (r[1], r[2])
    if k == 'bl': return '{ u64 t_=%s; c->x[30]=pc+4; CALLDYN(t_); if(c->pc!=pc+4) return; goto N_; }' % r[1]
    if k == 'blr': return '{ u64 t_=%s; c->x[30]=pc+4; CALLDYN(t_); if(c->pc!=pc+4) return; goto N_; }' % r[1]
    if k == 'br': return 'pc=%s; goto J_;' % r[1]
    if k == 'ret': return 'c->pc=%s; return;' % r[1]
    if k == 'svc': return 'c->pc=pc+4; c->rt->svc(c,%s); goto N_;' % r[1]
    if k == 'brk': return 'c->pc=pc; c->rt->brk(c,pc,%s); return;' % r[1]
    raise ValueError(k)

