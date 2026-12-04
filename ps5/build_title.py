"""Build Orbitals as a PS5 title: the runtime, the NVN layer and the recompiled game code, linked with RADV.

  python3 ps5/build_title.py --game games/orbitals      the title (dist/<TITLE_ID>/eboot.bin)
  python3 ps5/build_title.py --game DIR --inventory     compile, and report unresolved names only

The stack comes first (python3 ps5/prepare_stack.py). The game's C is generated here by switchrecomp.py with the code
at the console's code region (rt.h PS5_CODE_BASE; the runtime refuses code placed elsewhere), and linked into the title
(the console loads no separate code module): the runtime finds it through swr_module_static. Everything is written
under build/ps5/; the game folder (exefs/, romfs/) is only read.
"""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import module_build  # noqa: E402
import prepare_stack as stack  # noqa: E402
from switchrecomp import RUNTIME_SRC, release_id  # noqa: E402

WORK = ROOT / "build/ps5"
TITLE = WORK / "title"
OBJ = WORK / "obj"
GENERATED = WORK / "gen/Orbitals_build"
CODE_BASE = 160 << 30   # runtime/rt.h PS5_CODE_BASE: the console's code region
TITLE_ID = "PPSA99300"   # PPSA and five digits, unique on the console: not one of new-title.py's taken ids or MKW's
TITLE_NAME = "Orbitals"
RT = ROOT / "runtime"
NVN = RT / "nvn"
# the runtime's sources on the console: plat.c's place is plat_ps5.c; no GL, no SDL, no optional codecs yet
RT_SOURCES = [("plat_ps5" if s == "plat" else s) for s in RUNTIME_SRC] + [
    "gpu_nogl", "shader_proc", "backend_ps5", "input_script", "prof_ps5", *(["tls_count_ps5"] if os.environ.get("SWR_TLS_COUNT") else []),
    "pgo_ps5", "entry", "host1x", "edenvk_stub"]
ATTRIBUTE3 = 0x40 | 0x40000   # param.json: may ask for 119.88 Hz, declares VRR (title_setup)
NVN_SKIP = {"vk_window.c", "vk_window_hwnd.c", "vk_window_x11.c"}   # the other systems' windows (host/vk_window_ps5.c)
COMMON = ["-march=znver2", "-fPIC", "-fno-strict-aliasing", "-ffunction-sections", "-fdata-sections",
          "-D__PS5__", "-D__PROSPERO__"]


def title_setup(env: dict[str, str]) -> Path:
    # the title's tools look for the stack beside the title (stage-notices.py: ../PS5_PayloadSDK for the notices)
    WORK.mkdir(parents=True, exist_ok=True)
    for name in ("PS5_Vulkan", "PS5_Mesa", "PS5_PayloadSDK"):
        link = WORK / name
        if link.is_symlink() and link.resolve() != (stack.STACK / name).resolve():
            link.unlink()
        if not link.exists():
            link.symlink_to(stack.STACK / name, target_is_directory=True)
    if not TITLE.is_dir():
        template = stack.STACK / "PS5_VulkanTemplate"
        subprocess.run([sys.executable, str(template / "ps5/tools/new-title.py"), str(TITLE),
                        "--title-id", TITLE_ID, "--name", TITLE_NAME, "--refresh", "60"], check=True, env=env)
    # the home screen's tile (link-title.sh copies the title's sce_sys/icon0.png into dist/): the launcher's own icon
    # (launcher/assets/orbitals-icon.png, tools/launcher_art) at the console's 512x512; a title without one gets no tile
    # param.json attribute3 (read by the console when the title is registered, so a change needs the folder registered again):
    # 0x40 lets the title ask VideoOut for 119.88 Hz, 0x40000 declares VRR as retail titles with VRR do. With the console's VRR
    # on, the system makes the 119.88 Hz request VRR 119.88 Hz without "Apply to Unsupported Games" (recompia-ps5's
    # tools/ps5/build_titles.py; ps5/mesa-patches/ps5_mesa-videoout-vrr-keep-120.patch keeps 119.88 Hz when a VRR TV idles at its
    # lowest rate). The runtime asks for it unless NXRT_PS5_REFRESH=60 (runtime/nvn/host/vk_window_ps5.c)
    param = TITLE / "ps5/sce_sys/param.json"
    data = json.loads(param.read_text())
    if data.get("attribute3") != ATTRIBUTE3:
        data["attribute3"] = ATTRIBUTE3
        param.write_text(json.dumps(data, indent=2) + "\n")
    icon = TITLE / "ps5/sce_sys/icon0.png"
    source = HERE / "sce_sys/icon0.png"
    if not icon.is_file() or icon.read_bytes() != source.read_bytes():
        shutil.copyfile(source, icon)
    return Path(subprocess.check_output(["bash", str(TITLE / "ps5/tools/setup-sdk.sh")], env=env, text=True).strip())


def generate(game: Path) -> Path:
    """switchrecomp.py's C for the game, its modules at the console's code region (unchanged files keep their time)."""
    subprocess.run([sys.executable, str(ROOT / "switchrecomp.py"), str(game), "--no-build", "--no-copy-data",
                    "--outdir", str(GENERATED.parent), "-o", "Orbitals", "--code-base", hex(CODE_BASE), "-q"], check=True)
    return GENERATED


def nvn_sources() -> list[Path]:
    files = [NVN / "hle_nvn.c"]
    for d in ("host", "gfx", "s2tex", "gen", "vk"):
        files += sorted(p for p in (NVN / d).iterdir() if p.suffix in (".c", ".cpp") and p.name not in NVN_SKIP)
    return files + sorted((NVN / "vk/third_party").glob("*/*.cpp"))


def shaders(out: Path) -> None:
    """The NVN layer's GLSL, as headers (tools/build_nvn.py's shaders(): the same names and target)."""
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted((NVN / "vk/shaders").iterdir()):
        if not f.is_file() or (f.name.startswith("test_") and f.name != "test_fill.comp"):
            continue
        var = f.name.replace(".", "_")
        header = out / f"{var}.h"
        inputs = [f, *(NVN / "vk/shaders/fidelityfx").glob("*")] if f.name == "present.frag" else [f]
        if header.exists() and header.stat().st_mtime >= max(p.stat().st_mtime for p in inputs):
            continue
        subprocess.run(["glslangValidator", "-V", "--target-env", "vulkan1.3", "--vn", f"{var}_spv", "-o", str(header),
                        str(f)], check=True, stdout=subprocess.DEVNULL)


def glue(out: Path) -> Path:
    """What the runtime asks of the code module on other systems, here linked in (main.c load_code)."""
    path = out / "ps5_module_glue.c"
    text = ('#include <stdint.h>\n'
            'struct SwrModule;\n'
            'const struct SwrModule* swr_module(void);\n'
            'const struct SwrModule* swr_module_static(void){ return swr_module(); }\n'
            'extern const uint64_t swr_dynamic_calls[];\n'
            'const uint64_t* swr_module_static_dynamic_calls(void){ return swr_dynamic_calls; }\n')
    if not path.exists() or path.read_text() != text:
        path.write_text(text)
    return path


def ninja_path(path: Path) -> str:
    return str(path).replace("$", "$$").replace(" ", "$ ").replace(":", "$:")


def compile_objects(sdk: Path, generated: Path, env: dict[str, str], jobs: int) -> tuple[list[Path], bool]:
    OBJ.mkdir(parents=True, exist_ok=True)
    shader_dir = OBJ / "nvn-shaders"
    shaders(shader_dir)
    template_external = stack.STACK / "PS5_VulkanTemplate/external"   # the Vulkan headers RADV is built with
    rt = ["-std=gnu17", *COMMON, "-O2", "-w", f"-I{RT}", "-DSWR_HAVE_NVN", "-DSWR_NO_H264", "-DSWR_NO_OPUS",
          f'-DSWR_RELEASE="{release_id()}"', f'-DSWR_CODE_CONTRACT="{module_build.runtime_contract()}"']
    nvn_inc = [f"-I{NVN / 'host/linux'}", *(f"-I{NVN / d}" for d in ("host", "gfx", "s2tex", "gen", "vk")),
               f"-I{shader_dir}", f"-I{template_external}"]
    nvn_c = ["-std=gnu17", *COMMON, "-O2", "-w", "-fms-extensions", "-D_USE_MATH_DEFINES", "-DWIN32_LEAN_AND_MEAN",
             "-DNXRT_GFX_VK", "-include", "nvn_guard.h", "-Dplat_sleep_ns=nvn_plat_sleep_ns",
             "-Dplat_yield=nvn_plat_yield", "-Dguest_ns=nvn_guest_ns", "-Dg_t0_ns=nvn_g_t0_ns",
             "-include", "stddef.h", "-include", "windows.h", *nvn_inc]
    nvn_cxx = ["-std=gnu++17", *COMMON, "-O2", "-w", *nvn_inc]
    astc = ["-std=gnu++17", *COMMON, "-O2", "-w", "-DASTCENC_NEON=0", "-DASTCENC_SVE=0", "-DASTCENC_SSE=41",
            "-DASTCENC_AVX=2", "-DASTCENC_X86_GATHERS=0", "-DASTCENC_POPCNT=1", "-DASTCENC_F16C=1"]
    # switchrecomp.py's module_cflags, on the console's CPU, at -O1: MKW Pit Stop measured its generated C slower at -O2
    # on the console (more instructions and memory operands in the hottest functions, its docs/ps5/roadmap.md)
    # The module keeps its own swr_interp_entry, as it does as a separate code module on the other systems (the runtime
    # has one too, main.c); linked into one image, the module's is renamed
    # Orbitals measured the other way: -O2 +0.7 fps over -O1 in gameplay (2026-12-03, two runs each), so -O2 is the default.
    # PS5_LIFT_OPT=-O1 (or another level, with flags: "-O2 -fno-unroll-loops") builds the lifted code that way instead, for
    # an A/B on the console
    lift = ["-std=gnu17", *COMMON, *shlex.split(os.environ.get("PS5_LIFT_OPT", "-O2")), "-fwrapv", "-w", f"-I{RT}", "-foptimize-sibling-calls",
            "-fno-semantic-interposition", "-fvisibility=hidden", "-Dswr_interp_entry=swr_module_interp_entry"]
    # Profile-guided builds (runtime/pgo_ps5.c; the counters come off the console with NXRT_PGO):
    #   PS5_PGO=gen  counts what PS5_PGO_PARTS names (below), the lifted functions only those PS5_PGO_LIST=<file> names
    #                (clang -fprofile-list: "fun:F_..." lines, ps5/order_file.py --pgo-list): never every lifted function
    #                (longshot's title with counters for its whole game, +103 MB, did not load)
    #   PS5_PGO_USE=<.profdata>  builds the runtime and the lifted code with that profile (llvm@22's llvm-profdata merge);
    #                off (or 0) for none. How to make a profile: ps5/pgo/README.md
    pgo, pgo_list, pgo_use = os.environ.get("PS5_PGO", ""), os.environ.get("PS5_PGO_LIST", ""), os.environ.get("PS5_PGO_USE", "")
    # The default profile: ps5/pgo/orbitals.profdata (session pgo1c, 5 December: the 3,000 hottest lifted functions, gameplay
    # with two players; pgo2: +1.2 fps moving, 47.3 to 48.5). Used unless PS5_PGO_USE names another or is "off", and never in
    # a counting build. Lifted functions it does not cover, or that changed since, build as without it (clang skips a
    # function whose shape no longer matches the profile); make a new one after the lifter changes (ps5/pgo/README.md)
    default_profile = Path(__file__).resolve().parent / "pgo" / "orbitals.profdata"
    if pgo == "gen" and pgo_use not in ("", "off", "0"):
        print(f"PGO: PS5_PGO_USE={pgo_use} left out: a counting build uses no profile")
    if pgo_use in ("off", "0") or pgo == "gen":
        pgo_use = ""
    elif not pgo_use and default_profile.exists():
        pgo_use = str(default_profile)
    #   PS5_PGO_PARTS=lift  which parts count: lift (the default), rt, nvn, or several. A counting runtime (rt, nvn) froze
    #                Orbitals at the title, every time, with or without the writer and with one translation thread (5 December)
    parts = {p.strip() for p in os.environ.get("PS5_PGO_PARTS", "lift").split(",") if p.strip()}
    if pgo == "gen" and (not parts or parts - {"rt", "nvn", "lift"}):
        raise SystemExit(f"PS5_PGO_PARTS={os.environ.get('PS5_PGO_PARTS')!r}: one or more of rt, nvn, lift")
    if pgo == "gen" and "lift" in parts and not pgo_list:
        raise SystemExit("PS5_PGO=gen counts the lifted functions PS5_PGO_LIST names (ps5/pgo/README.md); give it, or PS5_PGO_PARTS without lift")
    if pgo == "gen":
        if "rt" in parts:
            rt.append("-fprofile-instr-generate")
        if "nvn" in parts:
            for f in (nvn_c, nvn_cxx):
                f.append("-fprofile-instr-generate")
        if pgo_list and "lift" in parts:
            lift += ["-fprofile-instr-generate", f"-fprofile-list={Path(pgo_list).resolve()}"]
        print(f"PGO: counting {', '.join(sorted(parts & {'rt', 'nvn', 'lift'}))}{' (lifted: the functions in ' + pgo_list + ')' if pgo_list and 'lift' in parts else ''}")
    elif pgo not in ("", "0", "off"):
        raise SystemExit(f"PS5_PGO={pgo}: gen, or 0/off (PS5_PGO_USE=<file> builds with a profile)")
    profile_dep = ""   # the profile as an input of every object it builds: one changed in place builds them again
    if pgo_use:
        if not Path(pgo_use).is_file():
            raise SystemExit(f"PS5_PGO_USE={pgo_use}: no such profile (off builds without one)")
        profile_dep = f" | {ninja_path(Path(pgo_use).resolve())}"
        use = f"-fprofile-instr-use={Path(pgo_use).resolve()}"
        for f in (rt, nvn_c, nvn_cxx, lift):
            f.append(use)
        print(f"PGO: building with {pgo_use}")
    ninja = []
    for name, compiler, flags in (("rt", "prospero-clang", rt), ("nvn_c", "prospero-clang", nvn_c),
                                  ("nvn_cxx", "prospero-clang++", nvn_cxx), ("astc", "prospero-clang++", astc),
                                  ("lift", "prospero-clang", lift)):
        command = shlex.join([str(sdk / "bin" / compiler), *flags]).replace("$", "$$")
        ninja += [f"rule {name}", f"  command = {command} -MMD -MF $out.d -c $in -o $out", "  depfile = $out.d",
                  "  deps = gcc", "  description = compile $in"]
    files = [(RT / f"{s}.c", Path("rt") / f"{s}.o", "rt") for s in RT_SOURCES]
    for f in nvn_sources():
        rule = "astc" if "astcenc" in f.parts else "nvn_cxx" if f.suffix == ".cpp" else "nvn_c"
        files.append((f, Path("nvn") / f.relative_to(NVN).with_suffix(".o"), rule))
    files.append((glue(OBJ), Path("glue/ps5_module_glue.o"), "rt"))
    # the units this generation wrote (generation.json): a folder can keep chunks of an earlier generation that had more
    units = [generated / name for name in json.loads((generated / "generation.json").read_text())["units"]]
    missing = [u.name for u in units if not u.is_file()]
    if missing:
        raise SystemExit(f"{generated}: generation.json lists units that are missing ({', '.join(missing[:5])})")
    files += [(f, Path("lift") / f.with_suffix(".o").name, "lift") for f in units]
    files.append((RT / "lift_end_ps5.c", Path("rt/lift_end_ps5.o"), "rt"))   # right after the lifted code (its end, prof_ps5.c)
    objects = []
    for source, relative, rule in files:
        obj = OBJ / relative
        obj.parent.mkdir(parents=True, exist_ok=True)
        objects.append(obj)
        ninja.append(f"build {ninja_path(obj)}: {rule} {ninja_path(source)}{profile_dep if rule != 'astc' else ''}")
    manifest = OBJ / "build.ninja"
    text = "\n".join(ninja) + "\n"
    if not manifest.exists() or manifest.read_text() != text:
        manifest.write_text(text)
    log = OBJ / "compile.log"
    with log.open("w") as stream:
        result = subprocess.run(["ninja", "-C", str(OBJ), "-f", str(manifest), "-j", str(jobs), "-k", "0"], env=env,
                                stdout=stream, stderr=subprocess.STDOUT, check=False)
    failed = [line.removeprefix("FAILED: ").strip() for line in log.read_text(errors="replace").splitlines()
              if line.startswith("FAILED: ")]
    print(f"compile: {len(objects) - len(failed)} of {len(objects)} objects, log {log}")
    return [o for o in objects if o.is_file() and str(o) not in failed], result.returncode == 0


def inventory(sdk: Path, objects: list[Path], env: dict[str, str]) -> Path | None:
    """One relocatable object of everything, and the names it still imports (the console's libraries, RADV, libc)."""
    aggregate, log, report = OBJ / "orbitals.o", OBJ / "inventory-link.log", OBJ / "imports.txt"
    rsp = OBJ / "objects.rsp"
    rsp.write_text("\n".join(shlex.quote(str(o)) for o in objects) + "\n")
    # the SDK's ld.lld wrapper looks in llvm-config's bindir, where Homebrew has no lld (a formula of its own):
    # Homebrew's lld at the SDK's LLVM major when there is one (prospero-lld, the title link's, falls back itself)
    lld22 = Path("/opt/homebrew/opt/lld@22/bin/ld.lld")
    lld = lld22 if lld22.is_file() else sdk / "bin/ld.lld"
    wrap = ["--wrap=__emutls_get_address"] if os.environ.get("SWR_TLS_COUNT") else []   # measurement builds: runtime/tls_count_ps5.c
    result = subprocess.run([str(lld), "-r", *wrap, f"@{rsp}", "-o", str(aggregate)], env=env, text=True,
                            capture_output=True, check=False)
    log.write_text(result.stdout + result.stderr)
    if result.returncode:
        print(f"relocatable link failed: {log}")
        return None
    names = subprocess.check_output([str(sdk / "bin/llvm-nm"), "--undefined-only", "--format=just-symbols",
                                     str(aggregate)], env=env, text=True).split()
    report.write_text("\n".join(names) + "\n")
    print(f"imports: {len(names)} names, {report}")
    return aggregate


def link(sdk: Path, aggregate: Path, env: dict[str, str]) -> Path | None:
    vulkan = stack.STACK / "PS5_Vulkan"
    work = WORK / "link"
    work.mkdir(parents=True, exist_ok=True)
    (work / "samples.txt").write_text("\n")   # link-title.sh's list of the template's samples: none
    log = work / "title-link.log"
    # PS5_ORDER=<file>: the hot lifted functions together (ps5/order_file.py from an NXRT_COUNT run), through a hook put into
    # the generated link-title.sh (its final link takes no extra flags of its own)
    script = TITLE / "ps5/tools/link-title.sh"
    text = script.read_text()
    hook = '-e _start ${PS5_LINK_EXTRA:-} -o "$work/link/llvm-pie.elf"'
    if hook not in text:
        if '-e _start -o "$work/link/llvm-pie.elf"' not in text:
            sys.exit(f"{script}: its final link line changed; PS5_ORDER's hook cannot go in")
        script.write_text(text.replace('-e _start -o "$work/link/llvm-pie.elf"', hook))
    order = os.environ.get("PS5_ORDER", "")
    extra = f"--symbol-ordering-file={Path(order).resolve()} --no-warn-symbol-ordering" if order else ""
    if os.environ.get("PS5_PGO") == "gen":   # clang asks for compiler-rt's profile library, which runtime/pgo_ps5.c stands in for
        extra += " --no-dependent-libraries"
    if order:
        print(f"symbol order: {order}")
    # LC_ALL=C: link-title.sh hands the linker the SDK's stubs as a "*.so" glob, and the first stub that defines a
    # name binds it. In a UTF-8 locale (macOS) the glob sorts libkernel_stub_weak.so (soname libkernel_web.sprx)
    # before libkernel.so, so the kernel's names bound to libkernel_web, which gives a title nothing: the first
    # malloc jumped to address 0 (sceKernelReserveVirtualRange null, CE-108255-1 at the first console boot)
    with log.open("w") as stream:
        result = subprocess.run(["bash", str(TITLE / "ps5/tools/link-title.sh"), str(work), str(vulkan), str(sdk),
                                 str(aggregate)], env=dict(env, RADV_ARCHIVE=str(stack.RADV_ARCHIVE), PS5_LINK_EXTRA=extra,
                                                           PS5_CLANG=str(stack.CLANG_WRAPPER), LC_ALL="C"),
                                stdout=stream, stderr=subprocess.STDOUT, check=False)
    print(f"title link log: {log}")
    package = TITLE / "dist" / TITLE_ID
    return package if result.returncode == 0 and (package / "eboot.bin").is_file() else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--game", type=Path, required=True, help="the game folder (exefs/ and romfs/)")
    parser.add_argument("--inventory", action="store_true", help="compile and report unresolved names, no title")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    args = parser.parse_args()
    game = args.game.resolve()
    if not (game / "exefs/main").is_file():
        parser.error(f"{game} holds no exefs/main")
    if stack.check():
        raise SystemExit("the PS5 stack is incomplete: python3 ps5/prepare_stack.py")
    if not shutil.which("glslangValidator"):
        raise SystemExit("glslangValidator is needed for the NVN layer's shaders")
    env = stack.tool_env()
    sdk = title_setup(env)
    generated = generate(game)
    objects, complete = compile_objects(sdk, generated, env, args.jobs)
    if not complete:
        return 1
    aggregate = inventory(sdk, objects, env)
    if aggregate is None or args.inventory:
        return 0 if aggregate else 1
    package = link(sdk, aggregate, env)
    if package is None:
        return 1
    print(package)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
