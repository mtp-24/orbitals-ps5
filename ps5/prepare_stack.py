"""Set up the PS5 build stack for Orbitals in build/ps5-stack: the pinned checkouts, PS5_Vulkan's native tools and
the RADV archive a title links.

  python3 ps5/prepare_stack.py            clone what is missing, build what is missing
  python3 ps5/prepare_stack.py --check    only report what is there

The four repositories are partial clones (blob:none) of their GitHub upstreams, so git fetches a pinned file the
first time a build reads it. Everything is written inside this repository's build/ folder. RADV is built from
PS5_Mesa with the fixes in ps5/mesa-patches/ applied; its provenance file records the revision, the SDK and the
patches, and a later run rebuilds only when one of them changed. The first RADV build takes a long time.
"""
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STACK = ROOT / "build/ps5-stack"
PYTOOLS = ROOT / "build/ps5/pytools"
PATCHES = ROOT / "ps5/mesa-patches"
# The revisions PS5_VulkanTemplate @ 91179df builds titles against (the same set MKW Pit Stop's PS5 build pins).
UPSTREAM = "https://github.com/mihawk-99/{}.git"
PINS = {
    "PS5_VulkanTemplate": "91179df760df1e6c6f2d4d172bc435319d79ff3c",
    "PS5_Vulkan": "7f492b4c6f67a4e8c8c67a4272cfeef22abea9cc",
    "PS5_Mesa": "0f86253f674c425052948eb3cb116c81e646a734",
    "PS5_PayloadSDK": "611893fc25ef3e138f5bc2c90d829d8b58174cd2",
}
# compiler-rt's builtins (__emutls_get_address, ...): PS5_Vulkan's link recipe takes them from the resource dir of
# PS5_CLANG, a Linux clang's; Homebrew's macOS clang has builtins for macOS only, so they are built for the console from
# the source of the same LLVM (22.1.8, the SDK wrappers' llvm@22) and that one query is answered by bin/clang
COMPILER_RT = STACK / "compiler-rt-22.1.8"
COMPILER_RT_TAG, COMPILER_RT_COMMIT = "llvmorg-22.1.8", "ca7933e47d3a3451d81e72ac174dcb5aa28b59d1"
RESOURCE = STACK / "clang-resource"
BUILTINS = RESOURCE / "lib/linux/libclang_rt.builtins-x86_64.a"
CLANG_WRAPPER = STACK / "bin/clang"
LLVM22 = Path("/opt/homebrew/opt/llvm@22/bin")
VULKAN = STACK / "PS5_Vulkan"
RADV_DIR = VULKAN / ".deps/native/radv-release"
RADV_ARCHIVE = RADV_DIR / "lib/libvulkan_radeon.ps5.a"
PROVENANCE = RADV_DIR / "PROVENANCE.txt"


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def patch_digest() -> str:
    h = hashlib.sha256()
    for patch in sorted(PATCHES.glob("*.patch")):
        h.update(patch.name.encode() + b"\0" + patch.read_bytes())
    return h.hexdigest()


def checkouts() -> None:
    STACK.mkdir(parents=True, exist_ok=True)
    for name, revision in PINS.items():
        repo = STACK / name
        fresh = not repo.is_dir()
        if fresh:
            subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", UPSTREAM.format(name),
                            str(repo)], check=True)
        if fresh or git(repo, "rev-parse", "HEAD") != revision:
            subprocess.run(["git", "-C", str(repo), "-c", "advice.detachedHead=false", "checkout", "-q", revision],
                           check=True)
        if name == "PS5_VulkanTemplate" and not (repo / "external/glm/.git").exists():
            # new-title.py copies glm into each title (git archive of the submodule at the template's pin)
            subprocess.run(["git", "-C", str(repo), "submodule", "update", "-q", "--init", "--filter=blob:none",
                            "external/glm"], check=True)
        if git(repo, "status", "--porcelain", "--untracked-files=no"):
            raise SystemExit(f"{repo} has tracked changes; the build uses the pinned sources only")
        print(f"  ok  {name} {revision[:10]}")


def pytools() -> Path:
    meson = PYTOOLS / "bin/meson"
    if not meson.is_file():
        python = shutil.which("python3.14") or sys.executable
        subprocess.run([python, "-m", "venv", str(PYTOOLS)], check=True)
        subprocess.run([str(PYTOOLS / "bin/pip"), "install", "-q", "mako", "meson", "pyyaml", "packaging"], check=True)
    return meson


def tool_env() -> dict[str, str]:
    env = dict(os.environ, PS5_PAYLOAD_SDK_FORK=str(STACK / "PS5_PayloadSDK"), MESON=str(pytools()))
    env["PATH"] = os.pathsep.join([str(PYTOOLS / "bin"), env["PATH"]])
    # The stack's scripts are written for GNU tools: sha256sum --check, make 3.82+'s choice of the most specific
    # pattern rule (macOS's make 3.81 takes the first one and the SDK's regex objects miss their folder), and bash 4+
    # (${format,,} in PS5_Vulkan tools/build.sh; macOS's /bin/bash is 3.2).
    for gnubin in (Path("/opt/homebrew/opt/coreutils/libexec/gnubin"), Path("/opt/homebrew/opt/make/libexec/gnubin"),
                   Path("/opt/homebrew/opt/bash/bin")):
        if gnubin.is_dir():
            env["PATH"] = os.pathsep.join([str(gnubin), env["PATH"]])
    llvm22 = Path("/opt/homebrew/opt/llvm@22/bin")
    if llvm22.is_dir():   # the SDK wrappers find clang through llvm-config; Homebrew keeps 22 off PATH
        env.setdefault("LLVM_CONFIG", str(llvm22 / "llvm-config"))
        env["PATH"] = os.pathsep.join([str(llvm22), env["PATH"]])
    return env


def native_tools(env: dict[str, str]) -> None:
    if not ((VULKAN / ".deps/native/ps5-payload-sdk/bin/prospero-lld").is_file()
            and (VULKAN / ".deps/native/zlib/root/.source-version").is_file()):
        # zlib's configure sees a macOS host and sets ARFLAGS=-o for Apple's libtool; the script then archives with
        # llvm-ar, which needs an operation: the standard rc, given to every make as a command-line variable
        subprocess.run(["bash", "tools/setup-native-dependencies.sh"], cwd=VULKAN,
                       env=dict(env, MAKEFLAGS="ARFLAGS=rc"), check=True)
    if not ((VULKAN / "build/host/ps5-native-tool").is_file() and (VULKAN / "runtime/libc.prx").is_file()):
        # the libc.prx target (tools/rebuild-libc.sh) also builds the native tool; make's default goal is PS5_Vulkan's
        # own sample app, which a title does not need
        subprocess.run(["make", "runtime/libc.prx"], cwd=VULKAN, env=env, check=True)
        if not (VULKAN / "build/host/ps5-native-tool").is_file():
            raise SystemExit("PS5_Vulkan's make did not build build/host/ps5-native-tool")


def radv_current() -> bool:
    if not (RADV_ARCHIVE.is_file() and PROVENANCE.is_file()):
        return False
    info = dict(line.split(": ", 1) for line in PROVENANCE.read_text().splitlines() if ": " in line)
    return (info.get("revision") == PINS["PS5_Mesa"] and info.get("patch sha256") == patch_digest()
            and info.get("archive sha256") == sha256(RADV_ARCHIVE))


def radv(env: dict[str, str]) -> None:
    if radv_current():
        print(f"  ok  RADV {RADV_ARCHIVE}")
        return
    src = VULKAN / ".deps/work/radv-src"
    work = VULKAN / ".deps/work/radv-build-ps5-release"
    env = dict(env, PS5_MESA_FORK=str(STACK / "PS5_Mesa"), PS5_MESA_REVISION=PINS["PS5_Mesa"])
    # mesa_clc, a host tool, links the host's LLVM with the SPIR-V translator and libclc built for that same major
    # (Mesa wants the translator at the LLVM's own x.y): Homebrew has them for its current llvm only, so this step
    # runs on that llvm. meson follows LLVM_CONFIG, as the SDK wrappers do (the PS5 build takes clang 18 or later).
    host_llvm = Path("/opt/homebrew/opt/llvm/bin")
    if host_llvm.is_dir():
        env["PATH"] = os.pathsep.join([str(host_llvm), env["PATH"]])
        env["LLVM_CONFIG"] = str(host_llvm / "llvm-config")
    # The patches go onto the pinned source only: a tree of another revision, or without the marker of this patch set (another set's, or none, as
    # after a run stopped while patching or a refresh that dropped it) is made again rather than read for which patches it
    # holds. A tree cannot be read that way: a changed patch neither applies nor reverses, and with -f an applied hunk
    # applies a second time by fuzz (os_time.c had its clock twice)
    marker, revision = src / ".applied-patches", src / ".revision"
    stale = revision.is_file() and revision.read_text().strip() != PINS["PS5_Mesa"]   # a pin moved: the tree is the old source
    if src.is_dir() and (stale or not marker.is_file() or marker.read_text().strip() != patch_digest()):
        shutil.rmtree(src)
        shutil.rmtree(work, ignore_errors=True)
    if not (src / ".revision").is_file():
        PROVENANCE.unlink(missing_ok=True)   # build-radv.sh skips the source tree while the provenance matches
    if not (src / ".revision").is_file() or not (work / "build.ninja").is_file():
        subprocess.run(["bash", "tools/build-radv.sh", "release"], cwd=VULKAN, env=env, check=True)
    if not marker.is_file():
        # onto the pinned source (above), each patch checked whole first. -f: no questions (macOS patch otherwise answers
        # its own "Unreversed patch detected! Ignore -R?" with yes); --fuzz=0: a patch that no longer fits is an error
        for patch in sorted(PATCHES.glob("*.patch")):
            def run(*flags: str) -> int:
                return subprocess.run(["patch", "-d", str(src), "-p1", "-f", "--fuzz=0", "-s", *flags, "-i", str(patch)],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
            if run("--dry-run") or run():
                sys.exit(f"{patch.name} does not apply to the pinned source {src} (the tree is made again on the next run)")
        marker.write_text(patch_digest() + "\n")
    subprocess.run(["ninja", "-C", str(work), "src/amd/vulkan/libvulkan_radeon.a"], env=env, check=True)
    RADV_ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(work / "src/amd/vulkan/libvulkan_radeon.a", RADV_ARCHIVE)
    sdk = (VULKAN / ".deps/native/ps5-payload-sdk/.ps5-sdk-revision").read_text().strip()
    PROVENANCE.write_text("\n".join([
        "RADV for the PlayStation 5, built by Orbitals ps5/prepare_stack.py",
        f"revision: {PINS['PS5_Mesa']}", "assertions: off", f"sdk: {sdk}",
        f"patch sha256: {patch_digest()}", f"archive sha256: {sha256(RADV_ARCHIVE)}",
    ]) + "\n")
    print(f"  built RADV {RADV_ARCHIVE}")


def builtin_sources(builtins: Path) -> list[Path]:
    """compiler-rt's x86_64 list on Linux (lib/builtins/CMakeLists.txt): the generic sources and the conditional ones
    a Linux build adds, the 128-bit and bf16 float ones, x86's, the 80-bit long double ones and x86_64/, whose files
    replace the generic ones of the same name (filter_builtin_sources)."""
    cmake = (builtins / "CMakeLists.txt").read_text()
    def listed(name: str) -> list[str]:
        body = re.search(rf"set\({name}\s+(.*?)\)", cmake, re.S).group(1)
        return [w for w in body.split() if not w.startswith("${")]
    # atomic.c is left out as upstream's default (COMPILER_RT_EXCLUDE_ATOMIC_BUILTIN); gcc_personality_v0.c is in, the
    # SDK having unwind.h (HAVE_UNWIND_H)
    names = (listed("GENERIC_SOURCES") + ["emutls.c", "enable_execute_stack.c", "eprintf.c", "gcc_personality_v0.c",
             "clear_cache.c"] + listed("GENERIC_TF_SOURCES") + listed("BF16_SOURCES") + listed("x86_80_BIT_SOURCES"))
    arch = ["cpu_model/x86.c", "i386/fp_mode.c", "x86_64/floatdidf.c", "x86_64/floatdisf.c", "x86_64/floatundidf.S",
            "x86_64/floatundisf.S", "x86_64/floatdixf.c", "x86_64/floatundixf.S"]
    replaced = {Path(a).stem for a in arch}
    return [builtins / n for n in dict.fromkeys(names) if Path(n).stem not in replaced] + [builtins / a for a in arch]


BUILTIN_FLAGS = ["-O3", "-fPIC", "-fno-builtin", "-fvisibility=hidden", "-fomit-frame-pointer", "-DVISIBILITY_HIDDEN",
                 "-DCOMPILER_RT_HAS_FLOAT16"]
BUILTIN_STAMP = RESOURCE / ".builtins"


def builtin_recipe() -> str:
    """What the archive was built from: the pinned commit, the source list (this file's choice of it), the flags and the
    compiler (PS5_Vulkan's prospero-clang18 and SDK at its pin, on LLVM22's clang)."""
    sources = builtin_sources(COMPILER_RT / "compiler-rt/lib/builtins") if (COMPILER_RT / ".git").is_dir() else []
    h = hashlib.sha256("\n".join([COMPILER_RT_COMMIT, *(str(s) for s in sources), *BUILTIN_FLAGS, PINS["PS5_Vulkan"],
                                  str(LLVM22 / "clang")]).encode())
    return h.hexdigest()


def compiler_rt(env: dict[str, str]) -> None:
    if (BUILTINS.is_file() and CLANG_WRAPPER.is_file() and BUILTIN_STAMP.is_file()
            and BUILTIN_STAMP.read_text().strip() == builtin_recipe()):
        print(f"  ok  builtins {BUILTINS}")
        return
    if not (COMPILER_RT / ".git").is_dir():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", COMPILER_RT_TAG, "--filter=blob:none",
                        "--no-checkout", "https://github.com/llvm/llvm-project.git", str(COMPILER_RT)], check=True)
        subprocess.run(["git", "-C", str(COMPILER_RT), "sparse-checkout", "set", "--no-cone", "compiler-rt/lib/builtins"],
                       check=True)
        subprocess.run(["git", "-C", str(COMPILER_RT), "checkout", "-q"], check=True)
    if git(COMPILER_RT, "rev-parse", "HEAD") != COMPILER_RT_COMMIT:
        raise SystemExit(f"{COMPILER_RT} is not {COMPILER_RT_TAG} ({COMPILER_RT_COMMIT})")
    builtins = COMPILER_RT / "compiler-rt/lib/builtins"
    out = STACK / "compiler-rt-build"
    shutil.rmtree(out, ignore_errors=True)   # a changed list leaves no stale objects behind
    out.mkdir(parents=True)
    # compiled as RADV's link compiles: PS5_Vulkan's prospero-clang18 (the console's target, emulated TLS) on its SDK
    cc = ["sh", str(VULKAN / "tooling/prospero-clang18")]
    cc_env = dict(env, PS5_PAYLOAD_SDK=str(VULKAN / ".deps/native/ps5-payload-sdk"), PS5_CLANG=str(LLVM22 / "clang"))
    flags = [*BUILTIN_FLAGS, f"-I{builtins}"]
    objects = []
    for source in builtin_sources(builtins):
        obj = out / (source.relative_to(builtins).as_posix().replace("/", "_") + ".o")
        std = [] if source.suffix == ".S" else ["-std=c11"]
        subprocess.run([*cc, *std, *flags, "-c", str(source), "-o", str(obj)], env=cc_env, check=True)
        objects.append(obj)
    BUILTINS.parent.mkdir(parents=True, exist_ok=True)
    BUILTINS.unlink(missing_ok=True)
    subprocess.run([str(LLVM22 / "llvm-ar"), "rcs", str(BUILTINS), *map(str, objects)], check=True)
    CLANG_WRAPPER.parent.mkdir(parents=True, exist_ok=True)
    CLANG_WRAPPER.write_text(
        "#!/bin/sh\n"
        "# PS5_CLANG for PS5_Vulkan's link recipe: Homebrew's clang 22, except that the resource dir it names is the one\n"
        "# with compiler-rt's builtins built for the console (ps5/prepare_stack.py)\n"
        f'if [ "$#" -eq 1 ] && [ "$1" = "--print-resource-dir" ]; then echo "{RESOURCE}"; exit 0; fi\n'
        f'exec "{LLVM22 / "clang"}" "$@"\n')
    CLANG_WRAPPER.chmod(0o755)
    BUILTIN_STAMP.write_text(builtin_recipe() + "\n")
    print(f"  built builtins {BUILTINS} ({len(objects)} objects)")


def check() -> int:
    missing = 0
    for name, revision in PINS.items():
        repo = STACK / name
        ok = repo.is_dir() and git(repo, "rev-parse", "HEAD") == revision
        print(f"  {'ok' if ok else 'missing'}  {name}")
        missing += not ok
    for label, path in (("payload SDK", VULKAN / ".deps/native/ps5-payload-sdk/bin/prospero-lld"),
                        ("native tool", VULKAN / "build/host/ps5-native-tool"),
                        ("libc.prx", VULKAN / "runtime/libc.prx")):
        print(f"  {'ok' if path.is_file() else 'missing'}  {label}")
        missing += not path.is_file()
    print(f"  {'ok' if radv_current() else 'missing'}  RADV (patched)")
    missing += not radv_current()
    ok = (BUILTINS.is_file() and CLANG_WRAPPER.is_file() and BUILTIN_STAMP.is_file()
          and BUILTIN_STAMP.read_text().strip() == builtin_recipe())
    print(f"  {'ok' if ok else 'missing'}  compiler-rt builtins")
    missing += not ok
    return 1 if missing else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only report what is set up")
    args = parser.parse_args()
    if args.check:
        return check()
    checkouts()
    env = tool_env()
    native_tools(env)
    radv(env)
    compiler_rt(env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
