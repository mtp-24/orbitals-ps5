# Orbitals PC Recomp, based on SwitchRecomp by MZ Labs. AGPL-3.0, see LICENSE.txt and NOTICE.txt.
"""NZCV in a local of each lifted function (codegen.emit_function, cpu.h NZCV F_) against the flags on the CPU (the
reference: emit_function with nzcv_local=False, or another codegen.py given with --ref): random guest programs of four
functions with flag-setting ALU ops (ADDS/SUBS imm, shifted, extended; ANDS/BICS; ADCS/SBCS; CCMP/CCMN; FCMP/FCCMP;
MSR NZCV; RMIF), flag readers (B.cond, CSEL/CSINC/CSINV/CSNEG, ADC/SBC, FCSEL, MRS NZCV), CBZ/TBZ, counted loops,
BL/BLR between the functions, tail calls, BR through the dispatch (D_), SVC/WFE/undef handlers that read the flags and
change them, MRS/MSR through swr_mrs/swr_msr, and entries at a middle address. Each program runs from random registers,
flags and memory through both, and both must leave the same CPU (all registers, NZCV, pc), memory and handler log.

  python tests/a64/flags_diff.py ROOT OUTDIR [seed] [--ref OLD_CODEGEN.py]   -> OUTDIR/flags.c
  cc -arch x86_64 -O2 -w -fwrapv -fno-strict-aliasing -I ROOT/runtime OUTDIR/flags.c ROOT/runtime/cpu_helpers.c -lm -o flags && ./flags"""
import sys, os, re, random, struct, importlib.util

args = [a for a in sys.argv[1:]]
ref_path = None
if '--ref' in args:
    k = args.index('--ref'); ref_path = args[k + 1]; del args[k:k + 2]
root, out = args[0], args[1]
seed = int(args[2]) if len(args) > 2 else 1
PROGRAMS = int(args[3]) if len(args) > 3 else 40
random.seed(seed)
sys.path.insert(0, root)
import codegen
from nxloader import Module
ref = None
if ref_path:
    sp = importlib.util.spec_from_file_location('codegen_ref', ref_path); ref = importlib.util.module_from_spec(sp); sp.loader.exec_module(ref)

BASE = 0x8000000
NF = 4                 # functions per program: F_i may call F_j for j > i only, so every run ends
SPAN = 0x1000          # bytes of code per function
R = list(range(16))    # data registers; x16/x17 call and branch addresses, x19 the memory base,
CNT = 20               # x20+i function i's loop counter, x24+i its saved link register


def r(): return random.choice(R)


def rz(): return random.choice(R + [31])          # a destination or a source that may be the zero register


def cond(): return random.randrange(16)


# ---------------------------------------------------------------- encodings
def setter():
    k = random.randrange(13); sf = random.randrange(2); op = random.randrange(2)
    if k == 0: return (sf << 31) | (op << 30) | 0x31000000 | (random.randrange(2) << 22) | (random.choice([0, 1, 2, 0xFFF, random.randrange(4096)]) << 10) | (r() << 5) | rz()
    if k == 1: return (sf << 31) | (op << 30) | 0x2B000000 | (random.randrange(3) << 22) | (rz() << 16) | (random.randrange(64 if sf else 32) << 10) | (rz() << 5) | rz()
    if k == 2: return (sf << 31) | (op << 30) | 0x2B200000 | (rz() << 16) | (random.randrange(8) << 13) | (random.randrange(5) << 10) | (r() << 5) | rz()
    if k == 3:
        if sf: return 0xF2400000 | (random.randrange(64) << 16) | (random.randrange(63) << 10) | (rz() << 5) | rz()
        return 0x72000000 | (random.randrange(32) << 16) | (random.randrange(31) << 10) | (rz() << 5) | rz()
    if k == 4: return (sf << 31) | 0x6A000000 | (random.randrange(4) << 22) | (random.randrange(2) << 21) | (rz() << 16) | (random.randrange(64 if sf else 32) << 10) | (rz() << 5) | rz()
    if k == 5: return (sf << 31) | (op << 30) | 0x3A000000 | (rz() << 16) | (rz() << 5) | rz()
    if k == 6:   # CCMP / CCMN, register or immediate
        imm = random.randrange(2)
        return (sf << 31) | (op << 30) | 0x3A400000 | ((random.randrange(32) if imm else rz()) << 16) | (cond() << 12) | (imm << 11) | (rz() << 5) | random.randrange(16)
    if k == 7:   # FCMP / FCMPE, register or zero
        opc = random.randrange(4)
        return 0x1E202000 | (random.randrange(2) << 22) | ((0 if opc & 1 else random.randrange(8)) << 16) | (random.randrange(8) << 5) | (opc << 3)
    if k == 8:   # FCCMP / FCCMPE
        return 0x1E200400 | (random.randrange(2) << 22) | (random.randrange(8) << 16) | (cond() << 12) | (random.randrange(8) << 5) | (random.randrange(2) << 4) | random.randrange(16)
    if k == 9: return 0xD51B4200 | r()                                                  # MSR NZCV, Xt
    if k == 10: return 0xBA000400 | (random.randrange(64) << 15) | (r() << 5) | random.randrange(16)   # RMIF
    if k == 11: return (sf << 31) | 0x71000000 | (random.randrange(4096) << 10) | (r() << 5) | 31   # CMP imm
    return (sf << 31) | 0x6B000000 | (rz() << 16) | (r() << 5) | 31                     # CMP reg


def reader():
    k = random.randrange(5); sf = random.randrange(2)
    if k == 0: return (sf << 31) | (random.randrange(2) << 30) | 0x1A800000 | (rz() << 16) | (cond() << 12) | (random.randrange(2) << 10) | (rz() << 5) | r()
    if k == 1: return (sf << 31) | (random.randrange(2) << 30) | 0x1A000000 | (rz() << 16) | (rz() << 5) | r()   # ADC / SBC
    if k == 2: return 0xD53B4200 | r()                                                  # MRS Xt, NZCV
    if k == 3: return 0x1E200C00 | (random.randrange(2) << 22) | (random.randrange(8) << 16) | (cond() << 12) | (random.randrange(8) << 5) | random.randrange(8)
    return (sf << 31) | 0x1A9F07E0 | ((cond() & 14) << 12) | r()                       # CSET (CSINC Rd, ZR, ZR, invert(cond))


def plain():
    k = random.randrange(6)
    if k == 0: return (random.randrange(2) << 31) | 0x11000000 | (random.randrange(4096) << 10) | (r() << 5) | r()   # ADD imm
    if k == 1: return 0xF9000000 | (random.randrange(64) << 10) | (19 << 5) | rz()     # STR Xt, [x19, #8k]
    if k == 2: return 0xF9400000 | (random.randrange(64) << 10) | (19 << 5) | r()      # LDR
    if k == 3: return 0xD2800000 | (random.randrange(4) << 21) | (random.randrange(65536) << 5) | r()   # MOVZ
    if k == 4: return 0xAA000000 | (rz() << 16) | (rz() << 5) | r()                     # ORR (MOV)
    return 0xCA000000 | (rz() << 16) | (rz() << 5) | r()                                 # EOR


def handler():
    k = random.randrange(6)
    if k == 0: return 0xD4000001 | (random.randrange(65536) << 5)          # SVC
    if k == 1: return 0xD503205F                                          # WFE (rt->wfe)
    if k == 2: return 0xD53B4400 | r()                                    # MRS FPCR (swr_mrs)
    if k == 3: return 0xD53B4420 | r()                                    # MRS FPSR (swr_mrs)
    if k == 4: return 0xD51B4420 | r()                                    # MSR FPSR (swr_msr)
    return 0xD53BE040 | r()                                               # MRS CNTVCT (swr_mrs, rt->ticks)


import a64
SIMD = []          # AdvSIMD words that go to swr_simd (cpu_helpers.c), some of them turned down there: undef, then on
while len(SIMD) < 64:
    w = random.choice([0x0E000000, 0x2E000000, 0x4E000000, 0x5E000000, 0x7E000000]) | random.getrandbits(25)
    try: t = a64.emit_static(w, BASE)
    except Exception: continue
    if isinstance(t, str) and t.startswith('if(!swr_simd('): SIMD.append(w)


def movaddr(rd, a):
    return [0xD2A00000 | (((a >> 16) & 0xFFFF) << 5) | rd, 0xF2800000 | ((a & 0xFFFF) << 5) | rd]


# ---------------------------------------------------------------- programs
class Fn:
    def __init__(self, i):
        self.i = i; self.items = []; self.labels = {}; self.top = []; self.nl = 0; self.hints = []

    def label(self):
        self.nl += 1; name = 'l%d' % self.nl; self.items.append(('label', name)); return name

    def w(self, word): self.items.append(('w', word))


def body(fn, n, in_loop):
    """n random items; at the top level, forward branches to later top-level labels (filled in at the end)"""
    i = fn.i
    for _ in range(n):
        k = random.random()
        if not in_loop and random.random() < 0.25: fn.top.append(fn.label())
        if k < 0.28: fn.w(setter())
        elif k < 0.48: fn.w(reader())
        elif k < 0.60: fn.w(plain())
        elif k < 0.66: fn.w(handler())
        elif k < 0.68: fn.w(random.choice(SIMD))
        elif k < 0.76 and i < NF - 1:      # a call, BL or BLR, to a later function
            j = random.randrange(i + 1, NF)
            if random.random() < 0.6: fn.items.append(('bl', j))
            else: [fn.w(x) for x in movaddr(16, BASE + j * SPAN)]; fn.w(0xD63F0000 | (16 << 5))
        elif not in_loop and k < 0.90:     # a forward branch on the flags, a register or a bit
            t = random.randrange(5)
            if t <= 2: fn.items.append(('fwd', 'bc', cond()))
            elif t == 3: fn.items.append(('fwd', 'cbz', (random.randrange(2), random.randrange(2), r())))
            else: fn.items.append(('fwd', 'tbz', (random.randrange(2), random.randrange(64), r())))
        elif not in_loop and k < 0.94:     # a counted loop with a flag-setting body
            cnt = CNT + i
            fn.w(0x52800000 | (random.randrange(1, 5) << 5) | cnt)
            top = fn.label()
            body(fn, random.randrange(1, 6), True)
            fn.w(0xF1000400 | (cnt << 5) | cnt)              # SUBS x_cnt, x_cnt, #1
            fn.items.append(('bcl', 1, top))                 # B.NE top
            z = random.randrange(6)
            if z == 0: fn.w(handler())
            elif z == 1 and i < NF - 1: fn.items.append(('bl', random.randrange(i + 1, NF)))
            elif z == 2: fn.items.append(('brfwd',))
        elif not in_loop:                  # BR through the dispatch to a later label
            fn.items.append(('brfwd',))
        else: fn.w(setter())


def make_program():
    fns = []
    for i in range(NF):
        fn = Fn(i)
        leaf = i == NF - 1
        if not leaf: fn.w(0xAA1E03E0 | (CNT + 4 + i))        # MOV x24+i, x30
        body(fn, random.randrange(4, 28), False)
        fn.top.append(fn.label())
        if not leaf: fn.w(0xAA0003FE | ((CNT + 4 + i) << 16))   # MOV x30, x24+i
        e = random.random()
        if e < 0.15 and i < NF - 1: fn.items.append(('tail', random.randrange(i + 1, NF)))
        elif e < 0.20: fn.w(0x00000000)                      # undefined: the handler, then out
        else: fn.w(0xD65F03C0)                               # RET
        fns.append(fn)
    # resolve: addresses, forward targets, hints (BR targets, middle entries)
    words = {}
    for fn in fns:
        a = BASE + fn.i * SPAN; addr = {}
        for it in fn.items:
            if it[0] == 'label': addr[it[1]] = a; continue
            a += 12 if it[0] == 'brfwd' else 4                # brfwd: MOVZ, MOVK, BR
        assert a < BASE + (fn.i + 1) * SPAN
        fn.addr = addr
        a = BASE + fn.i * SPAN
        order = [it[1] for it in fn.items if it[0] == 'label' and it[1] in fn.top]
        for it in fn.items:
            if it[0] == 'label': continue
            kind = it[0]
            later = [addr[l] for l in order if addr[l] > a]
            if kind == 'w': words[a] = it[1]; a += 4
            elif kind == 'bl': words[a] = 0x94000000 | (((BASE + it[1] * SPAN - a) >> 2) & 0x3FFFFFF); a += 4
            elif kind == 'tail': words[a] = 0x14000000 | (((BASE + it[1] * SPAN - a) >> 2) & 0x3FFFFFF); a += 4
            elif kind == 'bcl': words[a] = 0x54000000 | ((((addr[it[2]] - a) >> 2) & 0x7FFFF) << 5) | it[1]; a += 4
            elif kind == 'fwd':
                t = random.choice(later); off = (t - a) >> 2
                if it[1] == 'bc': words[a] = 0x54000000 | ((off & 0x7FFFF) << 5) | it[2]
                elif it[1] == 'cbz': sf, nz, rt = it[2]; words[a] = (sf << 31) | 0x34000000 | (nz << 24) | ((off & 0x7FFFF) << 5) | rt
                else: nz, bit, rt = it[2]; words[a] = ((bit >> 5) << 31) | 0x36000000 | (nz << 24) | ((bit & 31) << 19) | ((off & 0x3FFF) << 5) | rt
                a += 4
            elif kind == 'brfwd':
                t = random.choice(later); fn.hints.append(t)
                m1, m2 = movaddr(17, t); words[a] = m1; words[a + 4] = m2; words[a + 8] = 0xD61F0000 | (17 << 5); a += 12
        fn.end = a
        mids = [addr[l] for l in order if addr[l] != BASE + fn.i * SPAN]
        if mids and random.random() < 0.7: fn.hints.append(random.choice(mids))
    return fns, words


def lift(fns, words):
    image = bytearray(NF * SPAN)
    for a, w in words.items(): struct.pack_into('<I', image, a - BASE, w)
    m = Module('main', bytes(image), (0, len(image)), (0, 0), (0, 0), 0, bytes.fromhex('cc' * 16))
    m.base = BASE
    prog = codegen.Program([m], hints=[h for fn in fns for h in fn.hints])
    funcs = {}
    for fn in fns:
        start = BASE + fn.i * SPAN
        funcs[start] = codegen.Func(start, list(range(start, fn.end, 4)), m)
    prog.funcs = funcs; prog.extra_entries = set()
    prog.compute_leaders()
    new = [codegen.emit_function(prog, f, funcs) for f in funcs.values()]
    codegen.NZCV_PLACE = False
    lazy = [codegen.emit_function(prog, f, funcs) for f in funcs.values()]
    codegen.NZCV_PLACE = True
    old = [(ref or codegen).emit_function(prog, f, funcs, **({} if ref else {'nzcv_local': False})) for f in funcs.values()]
    return funcs, old, {'N': new, 'P': lazy}


C_HEAD = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static void interp_stub(CPU* c, u64 e);
GuestFn swr_interp_entry = interp_stub;
#define NLOGMAX 512
typedef struct { u64 kind, a, nz, cv, x0, pc; } Log;
static Log g_log[NLOGMAX]; static int g_nlog;
static void note(CPU* c, u64 kind, u64 a){
  if(g_nlog<NLOGMAX){ Log* l=&g_log[g_nlog]; l->kind=kind; l->a=a; l->nz=((u64)c->n<<32)|c->z; l->cv=((u64)c->cf<<32)|c->vf; l->x0=c->x[0]; l->pc=c->pc; }
  g_nlog++;
  u64 h=(c->x[0]^(u64)g_nlog*0x9E3779B97F4A7C15ull^kind<<7)*0xBF58476D1CE4E5B9ull; h^=h>>31;
  c->n=(h>>1)&1; c->z=(h>>2)&1; c->cf=(h>>3)&1; c->vf=(h>>4)&1; c->x[0]^=h>>8; }
static void interp_stub(CPU* c, u64 e){ note(c,9,e); c->pc=0xBAD0; }
static void h_svc(CPU* c, u32 imm){ note(c,1,imm); }
static void h_undef(CPU* c, u64 pc, u32 w){ note(c,2,pc^((u64)w<<32)); }
static void h_brk(CPU* c, u64 pc, u32 imm){ note(c,3,pc); }
static void h_wfe(CPU* c){ note(c,4,0); }
static void h_fpcr(CPU* c){ note(c,5,c->fpcr); }
static void h_sev(void){}
static u64 h_ticks(void){ return 0x1234567; }
static const RtAPI RT={h_svc,h_undef,0,h_ticks,h_brk,h_fpcr,h_sev,h_wfe,31250000};
static u64 g_rng;
static u64 rnd(void){ g_rng+=0x9E3779B97F4A7C15ull; u64 z=g_rng; z=(z^(z>>30))*0xBF58476D1CE4E5B9ull; z=(z^(z>>27))*0x94D049BB133111EBull; return z^(z>>31); }
static u64 rval(void){
  static const u64 sp[]={0,1,2,0x7FFFFFFFull,0x80000000ull,0xFFFFFFFFull,0x100000000ull,0x7FFFFFFFFFFFFFFFull,0x8000000000000000ull,~0ull,~0ull-1,3,5};
  u64 k=rnd()%4; return k==0? sp[rnd()%13] : k==1? rnd()%8 : rnd(); }
#define MEMSZ 0x10000
static u8 g_mem0[MEMSZ], g_memA[MEMSZ], g_memB[MEMSZ];
static void init(CPU* c){
  memset(c,0,sizeof *c);
  for(int i=0;i<31;i++) c->x[i]=rval();
  c->x[19]=0x1000; c->x[30]=0xFFFF0000ull; c->x[31]=0x8000;
  static const double fs[]={0.0,-0.0,1.0,-1.0,2.5,1e300,-1e-300,1.0/0.0,-1.0/0.0};
  for(int i=0;i<8;i++){
    u64 k=rnd()%6;
    if(k==0){ u64 nan=0x7FF8000000000000ull|(rnd()&0xFFFF); memcpy(&c->v[i].d[0],&nan,8); }
    else if(k==1){ u32 nan=0x7FC00000u|(u32)(rnd()&0xFF); c->v[i].s[0]=nan; c->v[i].s[1]=(u32)rnd(); }
    else if(k==2){ float f=(float)fs[rnd()%9]; memcpy(&c->v[i].s[0],&f,4); c->v[i].s[1]=(u32)rnd(); }
    else if(k==3){ c->v[i]=c->v[rnd()%8]; }
    else { double d=fs[rnd()%9]; memcpy(&c->v[i].d[0],&d,8); }
    c->v[i].d[1]=rnd();
  }
  c->n=rnd()&1; c->z=rnd()&1; c->cf=rnd()&1; c->vf=rnd()&1;
  c->code_lo=BASE_; c->code_hi=BASE_+NF_*SPAN_; c->rt=&RT;
}
static void dump(const char* t, const CPU* c){
  printf("%s pc %llx nzcv %u%u%u%u", t, (unsigned long long)c->pc, c->n, c->z, c->cf, c->vf);
  for(int i=0;i<32;i++) printf(" x%d=%llx", i, (unsigned long long)c->x[i]); printf("\n"); }
'''


def c_program(p, funcs, old, new, entries):
    """program p: the reference (O) and each new variant (N: stores placed, P: lazy stores only) with their dispatch
    tables, and prog<p>(runs), which runs all of them from the same random states"""
    texts = {'O': old}
    texts.update(new)
    L = []
    for tag, ts in texts.items():
        for t in ts: L.append(re.sub(r'\bF_([0-9A-F]+)\b', '%s%d_' % (tag, p) + r'\1', t))
    for tag in texts:
        ents = ','.join('{%dull,%s%d_%s}' % (l, tag, p, f.name[2:]) for a, f in funcs.items() for l in sorted(f.leaders))
        L.append('static const struct { u64 a; GuestFn f; } %s_ENT%d[]={%s};' % (tag, p, ents))
    L += ['static int prog%d(int runs){' % p,
          ' static GuestFn d[%d][NF_*SPAN_/4]; memset(d,0,sizeof d);' % len(texts)]
    for k, tag in enumerate(texts):
        L.append(' for(unsigned i=0;i<sizeof %s_ENT%d/sizeof %s_ENT%d[0];i++) d[%d][(%s_ENT%d[i].a-BASE_)>>2]=%s_ENT%d[i].f;' % (
            tag, p, tag, p, k, tag, p, tag, p))
    L += [' static const u64 ent[]={%s};' % ','.join('%dull' % e for e in entries),
          ' int bad=0;',
          ' for(int t=0;t<runs && !bad;t++){',
          '  CPU c0; init(&c0); for(int i=0;i<MEMSZ;i++) g_mem0[i]=(u8)rnd();',
          '  u64 e=ent[t%%%d]; u64 fa=BASE_+((e-BASE_)&~(u64)(SPAN_-1));' % len(entries),
          '  CPU a; memcpy(&a,&c0,sizeof a); memcpy(g_memA,g_mem0,MEMSZ); a.mem=g_memA; a.disp=d[0];',
          '  static Log la[NLOGMAX]; g_nlog=0; d[0][(fa-BASE_)>>2](&a,e); int na=g_nlog; memcpy(la,g_log,sizeof la);',
          '  a.mem=0; a.disp=0; g_runs++; g_logs+=na; if(a.pc==0xFFFF0000ull) g_clean++;',
          '  for(int k=1;k<%d && !bad;k++){' % len(texts),
          '   CPU b; memcpy(&b,&c0,sizeof b); memcpy(g_memB,g_mem0,MEMSZ); b.mem=g_memB; b.disp=d[k];',
          '   g_nlog=0; d[k][(fa-BASE_)>>2](&b,e); b.mem=0; b.disp=0;',
          '   if(memcmp(&a,&b,sizeof a) || memcmp(g_memA,g_memB,MEMSZ) || na!=g_nlog || memcmp(la,g_log,sizeof(Log)*(na<NLOGMAX?na:NLOGMAX))){',
          '    printf("MISMATCH program %d variant %%d run %%d entry %%llx (log %%d vs %%d)\\n", k, t, (unsigned long long)e, na, g_nlog);' % p,
          '    dump("ref", &a); dump("new", &b); bad=1; } }',
          ' }',
          ' return bad; }']
    return '\n'.join(L)


progs = []
for p in range(PROGRAMS):
    fns, words = make_program()
    funcs, old, new = lift(fns, words)
    entries = [BASE + fn.i * SPAN for fn in fns] + [h for fn in fns for h in fn.hints if h in funcs[BASE + fn.i * SPAN].leaders]
    progs.append((p, funcs, old, new, entries))

os.makedirs(out, exist_ok=True)
with open(os.path.join(out, 'flags.c'), 'w') as fo:
    fo.write('#include "cpu.h"\n#define BASE_ 0x%Xull\n#define NF_ %d\n#define SPAN_ %d\n' % (BASE, NF, SPAN))
    fo.write('static long g_runs, g_logs, g_clean;\n')
    fo.write(C_HEAD)
    for p, funcs, old, new, entries in progs:
        fo.write('\n'.join('void %s%d_%s(CPU* RESTRICT c, u64 e);' % (t, p, f.name[2:]) for f in funcs.values() for t in ['O'] + list(new)) + '\n')
        fo.write(c_program(p, funcs, old, new, entries) + '\n')
    fo.write('int main(int argc, char** argv){ int runs=argc>1? atoi(argv[1]) : 200; g_rng=%d; int bad=0;\n' % seed)
    for p, *_ in progs: fo.write(' bad|=prog%d(runs);\n' % p)
    fo.write(' printf("%%s: %d programs, %%ld runs, %%ld handler calls, %%ld returned to the caller\\n", bad? "FAIL" : "ok", g_runs, g_logs, g_clean);\n' % len(progs))
    fo.write(' return bad; }\n')
for tag, what in (('N', 'placed stores'), ('P', 'lazy stores')):
    ts = [t for pr in progs for t in pr[3][tag]]
    print('%s: %d functions with NZCV in F_, %d FL_ST, %d FL_LD' % (
        what, sum(t.count('FL_INIT();') for t in ts), sum(t.count('FL_ST()') for t in ts), sum(t.count('FL_LD()') for t in ts)))
print('wrote %s: %d programs' % (os.path.join(out, 'flags.c'), len(progs)))
