#!/usr/bin/env python3
"""Compile-check every generated .cu file; report failures without hiding them.

Syntax checks do not establish linkability, device-code generation or runtime
correctness. Use this inventory to prioritize the remaining migration work.
"""
import argparse
import concurrent.futures
import json
import pathlib
import shlex
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', type=pathlib.Path, required=True)
    p.add_argument('--jobs', type=int, default=8)
    p.add_argument('--scope', choices=('core', 'all'), default='core',
                   help='core excludes archived and NVIDIA cubin wrapper sources')
    a = p.parse_args()
    build = a.build.resolve()
    tree = build / 'hip_source'
    inventory = tree / 'migration_inventory.json'
    if not inventory.is_file():
        p.error('HIP source mirror is missing. Build cuphy_hip_sources first.')
    commands = json.loads((build / 'compile_commands.json').read_text())
    base = next(x for x in commands if x['file'].endswith('/modulation_mapper.cu'))
    args = shlex.split(base['command'])
    flags = []; skip = False
    for v in args:
        if skip:
            skip = False
            continue
        if v == '-o':
            skip = True
        elif v not in {'-c', base['file']}:
            flags.append(v)
    flags += ['-fsyntax-only', '-ferror-limit=6', '-Wno-unknown-pragmas']
    sources = sorted(tree / entry['file']
                     for entry in json.loads(inventory.read_text())['files']
                     if entry['file'].endswith('.cu'))
    if a.scope == 'core':
        sources = [f for f in sources if f.is_relative_to(tree / 'src/cuphy')
                   and '/attic/' not in str(f) and '/ldpc_cubin_wrappers/' not in str(f)
                   # This legacy TU is absent from the product CMake list and
                   # references implementations that are commented out upstream.
                   and f.name != 'ldpc2_global.cu']
    logs = build / 'audit_logs'; logs.mkdir(exist_ok=True)

    def compile_file(f):
        rel = f.relative_to(tree)
        log = logs / (str(rel).replace('/', '__') + '.log')
        try:
            r = subprocess.run(flags + [str(f)], cwd=build, capture_output=True, text=True, timeout=60)
            log.write_text(r.stdout+r.stderr)
            return {'file': str(rel), 'syntax': 'pass' if r.returncode == 0 else 'fail',
                    'exit_code': r.returncode, 'log': str(log.relative_to(build)),
                    'errors': [line for line in r.stderr.splitlines() if 'error:' in line][:6]}
        except subprocess.TimeoutExpired:
            log.write_text('Compile check exceeded 60 seconds.\n')
            return {'file': str(rel), 'syntax': 'timeout', 'log': str(log.relative_to(build))}
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        for i, result in enumerate(pool.map(compile_file, sources), 1):
            results.append(result)
            if i % 50 == 0: print(f'Checked {i}/{len(sources)}', flush=True)
    report = {'notice': 'Syntax checks only; not runtime validation.',
              'total': len(results), 'passed': sum(x['syntax']=='pass' for x in results),
              'files': results}
    report_file = build / f'compile_audit_{a.scope}.json'
    report_file.write_text(json.dumps(report, indent=2)+'\n')
    print(f'Syntax passed {report["passed"]}/{report["total"]}. See {report_file}')
    return 0 if report['passed'] == report['total'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
