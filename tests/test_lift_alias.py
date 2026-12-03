# Orbitals PC Recomp, based on SwitchRecomp by MZ Labs. AGPL-3.0, see LICENSE.txt and NOTICE.txt.
"""Guest memory as a restrict parameter of the lifted functions (cpu.h SWR_FN, codegen.emit_function), compiled and run.

The lifted C tells the compiler that guest memory and the CPU struct never overlap, so a guest store no longer makes it
reload every guest register. Two things must still hold, and each case here would break without its guard:
  - a call may read and write guest memory: a guest word stored before a call and loaded after it is loaded again
    (SWR_FN escapes the guest memory pointer; without that, clang forwards the stored value across the call);
  - a loop that only reads guest memory sees another thread's store: a polling loop ends (a compiler barrier on every
    backward branch; without it, clang hoists the load and the loop spins forever, in leaf functions already before).
Both also hold in functions that keep NZCV in a local (codegen.flags_plan): a poll on a CMP / B.EQ, and a CMP before the
call read by a B.NE after it. The guest code is real A64 words through the real codegen. Each case is compiled at -O1 and -O2, on the host and, on an
arm64 Mac, also for x86_64 (Rosetta), and run with a time limit.
Run: python3 -m unittest tests.test_lift_alias (needs a host C compiler: clang, gcc or CC_HOST)."""
import os
import platform
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import codegen
from nxloader import Module

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = 0x8000000
RET = 0xd65f03c0
CODE = {   # offset -> words
    0x100: [0x91000529,    # P (leaf poll): add x9, x9, #1
            0xb9400008,    #   ldr w8, [x0]
            0x34ffffc8,    #   cbz w8, P
            RET],
    0x200: [0x94000040,    # N (poll after a call): bl R
            0x91000529,    #   add x9, x9, #1
            0xb9400008,    #   ldr w8, [x0]
            0x34ffffc8,    #   cbz w8, N+4
            RET],
    0x300: [RET],          # R
    0x400: [0xd2880001,    # S: mov x1, #0x4000
            0xd2800029,    #   mov x9, #1
            0xf9000029,    #   str x9, [x1]
            0x9400003d,    #   bl W
            0xd2880001,    #   mov x1, #0x4000
            0xf9400022,    #   ldr x2, [x1]
            RET],
    0x500: [0xd288000a,    # W: mov x10, #0x4000
            0xd280004b,    #   mov x11, #2
            0xf900014b,    #   str x11, [x10]
            RET],
    0x600: [0xb9400008,    # Q (leaf poll on the flags): ldr w8, [x0]
            0x7100011f,    #   cmp w8, #0
            0x54ffffc0,    #   b.eq Q
            RET],
    0x700: [0xd2880001,    # T: mov x1, #0x4000
            0xd2800029,    #   mov x9, #1
            0xf9000029,    #   str x9, [x1]
            0xf100053f,    #   cmp x9, #1
            0x97ffff7c,    #   bl W
            0x54000061,    #   b.ne T+0x20 (the flags from before the call: not taken)
            0xd2880001,    #   mov x1, #0x4000
            0xf9400022,    #   ldr x2, [x1]
            RET],
}


def program():
    image = bytearray(0x800)
    for off, words in CODE.items():
        for i, w in enumerate(words): struct.pack_into('<I', image, off + 4 * i, w)
    m = Module('main', bytes(image), (0, len(image)), (0, 0), (0, 0), 0, bytes.fromhex('bb' * 16))
    m.base = BASE
    prog = codegen.Program([m])
    funcs = {}
    for off, words in CODE.items():
        f = codegen.Func(BASE + off, [BASE + off + 4 * i for i in range(len(words))], m)
        f.leaders = set(f.addrs)
        funcs[f.start] = f
    return prog, funcs


MAIN = r'''
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
GuestFn swr_interp_entry;
static _Alignas(64) u8 g_mem[0x10000];
static CPU g_c;
static void* flip(void* a){ (void)a; usleep(20000); __atomic_store_n((u32*)(g_mem+0x6000),1,__ATOMIC_SEQ_CST); return 0; }
int main(int argc, char** argv){
  int k=argv[1][0]-'0';
  alarm(5);   /* a hoisted poll spins forever: the run is killed and the case fails */
  memset(&g_c,0,sizeof g_c); g_c.mem=g_mem;
  if(k==0){ F_8000400(&g_c,0x8000400); printf("x2 %llu\n",(unsigned long long)g_c.x[2]); return 0; }
  if(k==4){ F_8000700(&g_c,0x8000700); printf("x2 %llu\n",(unsigned long long)g_c.x[2]); return 0; }
  pthread_t t; g_c.x[0]=0x6000; pthread_create(&t,0,flip,0);
  if(k==1) F_8000100(&g_c,0x8000100); else if(k==2) F_8000200(&g_c,0x8000200); else F_8000600(&g_c,0x8000600);
  pthread_join(t,0); printf("done\n"); return 0; }
'''


def compilers():
    cc = os.environ.get('CC_HOST') or shutil.which('clang') or shutil.which('gcc')
    if not cc: return []
    out = [(cc, [])]
    if platform.system() == 'Darwin' and platform.machine() == 'arm64': out.append((cc, ['-arch', 'x86_64']))
    return out


class LiftAliasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prog, funcs = program()
        cls.text = {f.start: codegen.emit_function(prog, f, funcs) for f in funcs.values()}
        protos = '#include "cpu.h"\n' + ''.join('void %s(CPU* RESTRICT c, u64 e);\n' % f.name for f in funcs.values())
        # W, the callee that writes guest memory, in a unit of its own as most callees are: the compiler can't see what it does
        cls.c = protos + '\n'.join(t for a, t in cls.text.items() if a != BASE + 0x500) + MAIN
        cls.w = protos + cls.text[BASE + 0x500]

    def run_case(self, case):
        ccs = compilers()
        if not ccs: self.skipTest('no host C compiler')
        with tempfile.TemporaryDirectory() as d:
            src, wsrc = os.path.join(d, 'lift.c'), os.path.join(d, 'w.c')
            with open(src, 'w') as f: f.write(self.c)
            with open(wsrc, 'w') as f: f.write(self.w)
            ran = 0
            for cc, arch in ccs:
                for opt in ('-O1', '-O2'):
                    exe = os.path.join(d, 'lift%s%s' % (''.join(arch), opt))
                    b = subprocess.run([cc, *arch, opt, '-w', '-fwrapv', '-fno-strict-aliasing', '-I', os.path.join(ROOT, 'runtime'),
                                        src, wsrc, '-o', exe, '-lpthread'], capture_output=True, text=True)
                    if b.returncode and arch: continue   # no x86_64 toolchain or runner here
                    self.assertEqual(b.returncode, 0, b.stderr[-2000:])
                    r = subprocess.run([exe, str(case)], capture_output=True, text=True, timeout=30)
                    yield '%s %s' % (' '.join(arch) or 'host', opt), r
                    ran += 1
            self.assertGreater(ran, 0)

    def test_a_call_may_change_guest_memory(self):
        for what, r in self.run_case(0):
            self.assertEqual((r.returncode, r.stdout.strip()), (0, 'x2 2'), what)

    def test_flags_in_a_local_a_call_may_change_guest_memory(self):
        self.assertIn('FL_INIT();', self.text[BASE + 0x700])   # NZCV in F_ here (else the case says nothing new)
        for what, r in self.run_case(4):
            self.assertEqual((r.returncode, r.stdout.strip()), (0, 'x2 2'), what)

    def test_flags_in_a_local_a_polling_loop_on_the_flags_sees_another_threads_store(self):
        self.assertIn('FL_INIT();', self.text[BASE + 0x600])
        for what, r in self.run_case(3):
            self.assertEqual((r.returncode, r.stdout.strip()), (0, 'done'), what)

    def test_a_leaf_polling_loop_sees_another_threads_store(self):
        for what, r in self.run_case(1):
            self.assertEqual((r.returncode, r.stdout.strip()), (0, 'done'), what)

    def test_a_polling_loop_after_a_call_sees_another_threads_store(self):
        for what, r in self.run_case(2):
            self.assertEqual((r.returncode, r.stdout.strip()), (0, 'done'), what)

    def test_the_guards_are_where_the_loops_close(self):
        # one barrier per backward branch, none on the forward code
        self.assertEqual(self.text[BASE + 0x100].count('CBAR()'), 1)
        self.assertEqual(self.text[BASE + 0x200].count('CBAR()'), 1)
        self.assertEqual(self.text[BASE + 0x400].count('CBAR()'), 0)
        self.assertEqual(self.text[BASE + 0x600].count('CBAR()'), 1)
        self.assertIn('SWR_FN(F_8000400)', self.text[BASE + 0x400])

    def test_the_entry_escapes_guest_memory(self):
        # CBAR keeps a polling load in its loop only while M has escaped (cpu.h SWR_FN); the tests above can pass without
        # it when clang inlines the poll into main, so the macro is checked directly
        h = (Path(__file__).resolve().parent.parent / 'runtime/cpu.h').read_text()
        fn = h[h.index('#define SWR_FN(n) static inline'):]
        self.assertIn('__asm__("" : : "r"(M))', fn[:fn.index('#endif')])


if __name__ == '__main__':
    unittest.main()
