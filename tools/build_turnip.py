"""Build an isolated Turnip candidate (f1r or f2r) from hash-matched local inputs, never run it.

The donor is read-only. All compiler outputs, dependency files, import libraries,
snapshots and logs belong to this workspace. No game/driver probe is invoked.
"""
from pathlib import Path
import concurrent.futures
import ctypes
import hashlib
import json
import shutil
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DONOR = ROOT.parent / 'SnapRYU_UT/turnip'
DB = DONOR / 'build'
DS = DONOR / 'mesa/src/freedreno/vulkan'
NINJA = Path('C:/msys64/clangarm64/bin/ninja.exe')
TARGET = 'src/freedreno/vulkan/vulkan_freedreno.dll'
EXPECTED = '4e30ae22db3f0ed46f0ac5aca8a5cb4d3c1bb2c93f968a1eeec65d2c6dabe3c6'

STAGES = {
    'f1r': ('turnip-f1r', 'nvn_foundation_f1r_20261117'),
    'f2r': ('turnip-f2r', 'nvn_foundation_f2r_20261117'),
}


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def split(command):
    fn = ctypes.windll.shell32.CommandLineToArgvW
    fn.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_int)]
    fn.restype = ctypes.POINTER(ctypes.c_wchar_p)
    n = ctypes.c_int()
    p = fn(command, ctypes.byref(n))
    if not p:
        raise ctypes.WinError()
    try:
        return [p[i] for i in range(n.value)]
    finally:
        ctypes.windll.kernel32.LocalFree.argtypes = [ctypes.c_void_p]
        ctypes.windll.kernel32.LocalFree(p)


def path_at(arg, base=DB):
    return (base / arg.replace('\\', '/')).resolve()


def run_read(args):
    return subprocess.check_output(
        list(map(str, args)), cwd=DB, creationflags=subprocess.CREATE_NO_WINDOW
    ).decode('utf-8', errors='replace')


def sections(path):
    d = path.read_bytes()
    pe = struct.unpack_from('<I', d, 0x3c)[0]
    machine, n = struct.unpack_from('<HH', d, pe + 4)
    assert machine == 0xaa64
    opt = struct.unpack_from('<H', d, pe + 20)[0]
    off = pe + 24 + opt
    result = {}
    for i in range(n):
        r = off + 40 * i
        name = d[r:r + 8].rstrip(b'\0').decode()
        size, start = struct.unpack_from('<II', d, r + 16)
        result[name] = hashlib.sha256(d[start:start + size]).hexdigest()
    return result


def link_args(plan, folder, patched):
    folder.mkdir(parents=True, exist_ok=True)
    replacements = (
        {Path(b['original']).resolve(): Path(b['output']) for b in plan['affected_objects']}
        if patched
        else {}
    )
    args = []
    for arg in plan['link_argv']:
        lower = arg.lower()
        if lower.startswith('-wl,/out:'):
            args.append('-Wl,/OUT:' + str(folder / 'vulkan_freedreno.dll'))
        elif lower.startswith(('-wl,/implib:', '/implib:')):
            continue
        elif lower.startswith(('-wl,/pdb:', '/pdb:')):
            continue
        elif lower.startswith('-wl,/def:'):
            args.append('-Wl,/DEF:' + str(path_at(arg[9:])))
        elif lower.startswith('-wl,/wholearchive:'):
            args.append('-Wl,/WHOLEARCHIVE:' + str(path_at(arg[len('-Wl,/WHOLEARCHIVE:'):])))
        else:
            p = path_at(arg)
            if p.is_file():
                args.append(str(replacements.get(p, p)))
            else:
                args.append(arg)
    args += [
        '-Wl,/IMPLIB:' + str(folder / 'vulkan_freedreno.lib'),
        '-Wl,/PDB:' + str(folder / 'vulkan_freedreno.pdb'),
    ]
    return args


def run_stage(stage: str, mode: str) -> None:
    if stage not in STAGES:
        raise ValueError(f'Unknown stage {stage!r}; expected one of {sorted(STAGES)}')
    driver_dir, evidence_dir = STAGES[stage]
    build_dir = ROOT / 'build' / driver_dir
    evidence = ROOT / '_xfer' / evidence_dir
    evidence.mkdir(parents=True, exist_ok=True)

    def save(name, data):
        (evidence / name).write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')

    def run_cmd(name, args, cwd=build_dir):
        save(name + '-command.json', {'argv': list(map(str, args)), 'cwd': str(cwd)})
        with (evidence / (name + '.log')).open('wb') as f:
            p = subprocess.run(
                list(map(str, args)),
                cwd=cwd,
                stdout=f,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        if p.returncode:
            raise RuntimeError(f'{name}: exit {p.returncode}; see {evidence / (name + ".log")}')

    if mode == 'prepare':
        assert (
            sha(DB / TARGET) == EXPECTED
            and sha(ROOT / 'build/release/bin/turnip/vulkan_freedreno.dll') == EXPECTED
        )
        build_dir.mkdir(parents=True, exist_ok=True)
        snap = build_dir / 'source/vulkan'
        if not snap.exists():
            shutil.copytree(DS, snap)
        original = {p.name: sha(p) for p in DS.iterdir() if p.is_file()}
        for name, digest in original.items():
            if name not in ('tu_cs.h', 'tu_cs.cc'):
                assert sha(snap / name) == digest, 'An existing source snapshot changed'
        for name in ('tu_cs.h', 'tu_cs.cc'):
            shutil.copy2(ROOT / 'drivers' / driver_dir / 'src' / name, snap / name)
        deptext = run_read([NINJA, '-t', 'deps'])
        (evidence / 'donor-dependencies.txt').write_text(deptext, encoding='utf-8')
        affected = set()
        obj = None
        for line in deptext.splitlines():
            if line and not line[0].isspace():
                obj = line.split(': #deps', 1)[0]
            elif obj and line.strip():
                if path_at(line.strip()) == (DS / 'tu_cs.h').resolve():
                    affected.add(path_at(obj))
        affected.add((DB / 'src/freedreno/vulkan/vulkan_freedreno.dll.p/tu_cs.cc.obj').resolve())
        entries = json.loads((DB / 'compile_commands.json').read_text())
        builds = []
        for entry in entries:
            args = split(entry['command'])
            out = path_at(args[args.index('-o') + 1])
            if out not in affected:
                continue
            source = path_at(entry['file'])
            try:
                source_input = snap / source.relative_to(DS.resolve())
            except ValueError:
                source.relative_to((DB / 'src/freedreno/vulkan').resolve())
                source_input = source
            newout = build_dir / 'objects' / out.name
            newout.parent.mkdir(exist_ok=True)
            rewritten = [args[0]]
            i = 1
            while i < len(args):
                arg = args[i]
                if arg in ('-o', '-MF', '-MQ'):
                    value = str(newout) + ('.d' if arg == '-MF' else '')
                    rewritten.extend([arg, value])
                    i += 2
                    continue
                if arg.startswith('-I'):
                    p = path_at(arg[2:])
                    try:
                        p = snap / p.relative_to(DS.resolve())
                    except ValueError:
                        pass
                    rewritten.append('-I' + str(p))
                    i += 1
                    continue
                if path_at(arg) == source:
                    rewritten.append(str(source_input))
                else:
                    rewritten.append(arg)
                i += 1
            builds.append({
                'name': out.name,
                'original': str(out),
                'output': str(newout),
                'source': str(source),
                'argv': rewritten,
            })
        assert {Path(b['original']) for b in builds} == affected, 'Incomplete dependency coverage'
        compdb = json.loads(run_read([NINJA, '-t', 'compdb', '-x', 'cpp_LINKER', 'cpp_LINKER_RSP']))
        link = next(x for x in compdb if x['output'].replace('\\', '/') == TARGET)
        args = split(link['command'])
        link_inputs = {}
        for arg in args[1:]:
            p = path_at(arg)
            if p.is_file() and p.suffix.lower() in ('.obj', '.a', '.lib', '.def'):
                link_inputs[str(p)] = sha(p)
        save('driver-build-plan.json', {
            'donor': str(DONOR),
            'baseline_sha256': EXPECTED,
            'snapshot': str(snap),
            'donor_vulkan_source_sha256': original,
            'affected_objects': builds,
            'link_argv': args,
            'link_inputs_sha256': link_inputs,
        })
        print(json.dumps({
            'stage': stage,
            'affected_objects': len(builds),
            'link_inputs': len(link_inputs),
            'source_snapshot': str(snap),
        }), flush=True)
        return

    plan = json.loads((evidence / 'driver-build-plan.json').read_text())
    assert all(sha(p) == h for p, h in plan['link_inputs_sha256'].items()), 'Donor objects changed'
    if mode == 'control':
        run_cmd('driver-control-link', link_args(plan, build_dir / 'control', False))
        expected = sections(DB / TARGET)
        actual = sections(build_dir / 'control/vulkan_freedreno.dll')
        save('driver-control.json', {
            'expected': expected,
            'actual': actual,
            'all_sections_identical': expected == actual,
        })
        assert expected == actual, 'Control link does not reproduce original driver sections'
        print('Original driver sections reproduced exactly', flush=True)
        return

    assert mode == 'build', f'Unknown mode {mode!r}; expected prepare, control, or build'
    assert json.loads((evidence / 'driver-control.json').read_text())['all_sections_identical']

    def compile_one(b):
        run_cmd('driver-' + b['name'], b['argv'])
        return b['name']

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for name in pool.map(compile_one, plan['affected_objects']):
            print('compiled ' + name, flush=True)
    run_cmd('driver-candidate-link', link_args(plan, build_dir / 'candidate', True))
    output = build_dir / 'candidate/vulkan_freedreno.dll'
    save('driver-candidate.json', {
        'path': str(output),
        'sha256': sha(output),
        'bytes': output.stat().st_size,
        'sections': sections(output),
        'donor_unchanged': sha(DB / TARGET) == EXPECTED,
        'runtime_tested': False,
    })
    assert all(sha(p) == h for p, h in plan['link_inputs_sha256'].items()), 'Donor objects changed'
    print('Built ' + str(output), flush=True)


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit('Usage: python tools/build_turnip.py <f1r|f2r> <prepare|control|build>')
    run_stage(sys.argv[1], sys.argv[2])


if __name__ == '__main__':
    main()
