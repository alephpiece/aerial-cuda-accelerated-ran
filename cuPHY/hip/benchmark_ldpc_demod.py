#!/usr/bin/env python3
"""Repeat unchanged standalone workloads and retain every timing/validation log.

Historical A100X values are single-run API-event measurements, not steady
kernel profiles. Steady BW100 results are supplementary and are never used
to claim the A100X single-run target has been met.
"""
import argparse
import atexit
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', type=Path, required=True)
    p.add_argument('--before', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', type=int, required=True)
    p.add_argument('--trials', type=int, default=15)
    p.add_argument('--steady-runs', type=int, default=1000)
    p.add_argument('--cpu', type=int)
    p.add_argument('--cu-mask',
                   help='Optional process-scoped CU list; for example 0 for the one-codeword latency experiment')
    p.add_argument('--high-clock', action='store_true',
                   help='Temporarily use the normal high performance level and restore it at exit')
    p.add_argument('--exclusive', action='store_true',
                   help='Use only when the operator has confirmed exclusive device ownership')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HIP_VISIBLE_DEVICES=str(args.device), CUPHY_HIP_BENCHMARK_LOG='1')
    for key in ('HSA_CU_MASK', 'ROC_GLOBAL_CU_MASK', 'CUPHY_HIP_LDPC_GENERIC'):
        env.pop(key, None)
    if args.cu_mask is not None:
        env.update(ROCR_VISIBLE_DEVICES=str(args.device), HIP_VISIBLE_DEVICES='0',
                   HSA_CU_MASK='0:' + args.cu_mask)
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})

    def smi(name):
        r = subprocess.run(['hy-smi', '-d', str(args.device), '--showuse',
                            '--showmemavailable', '--showclocks', '--showperflevel'],
                           capture_output=True, text=True)
        (args.output / name).write_text(r.stdout + r.stderr)
        return r.stdout + r.stderr

    metadata = dict(device=args.device, exclusive_confirmed=args.exclusive,
                    cpu_affinity=sorted(os.sched_getaffinity(0)),
                    start_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()),
                    timer='original example API loop between GPU events',
                    demod_block=1024,
                    cu_mask=args.cu_mask,
                    runtime_environment={key: env.get(key) for key in
                        ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'HSA_CU_MASK', 'ROC_GLOBAL_CU_MASK',
                         'HIP_FORCE_DEV_KERNARG', 'HIP_DIRECT_DISPATCH']},
                    a100x_ldpc_us=17.4, a100x_demod_us=56.6,
                    a100x_baseline='A100X-examples-benchmark-result.txt; historical single run',
                    caution='Shared-card measurements do not establish an isolated-device acceptance result'
                            if not args.exclusive else '')
    metadata['smi_before'] = smi('device-before.txt')
    if args.high_clock:
        match = re.search(r'Performance Level:\s*(auto|low|high|manual)', metadata['smi_before'])
        if not match:
            raise RuntimeError('Cannot determine the performance level to restore')
        previous = match[1]
        def restore():
            r = subprocess.run(['hy-smi', '-d', str(args.device), '--setperflevel', previous],
                               capture_output=True, text=True)
            (args.output / 'device-restored.txt').write_text(r.stdout + r.stderr)
        atexit.register(restore)
        r = subprocess.run(['hy-smi', '-d', str(args.device), '--setperflevel', 'high'],
                           capture_output=True, text=True, check=True)
        (args.output / 'device-high.txt').write_text(r.stdout + r.stderr)
        metadata['previous_performance_level'] = previous
    rows = []
    cases = [('ldpc', 'cuphy_hip_ldpc_example', ['-r', '1']),
             ('demod', 'cuphy_hip_sym_demod', ['-q', '256', '-s', '1000', '-r', '1'])]

    def run(label, path, argv, trial, mode):
        path = path.resolve()
        stamp = time.perf_counter()
        r = subprocess.run([str(path), *argv], env=env, cwd=args.build.resolve(),
                           capture_output=True, text=True, timeout=120)
        wall_us = (time.perf_counter() - stamp) * 1e6
        output = r.stdout + r.stderr
        logfile = args.output / f'{label}-{mode}-{trial:02d}.log'
        logfile.write_text(output)
        m = re.search(r'Average \((\d+) runs\) elapsed time in usec\s*=\s*([\d.]+)', output)
        if r.returncode or not m:
            raise RuntimeError(f'{logfile}: rc={r.returncode}, missing timing={not bool(m)}')
        if label.startswith('demod') and mode != 'before' and 'LLR reference comparison: PASS' not in output:
            raise RuntimeError(f'{logfile}: missing LLR reference PASS')
        if label.startswith('ldpc') and not re.search(r'bit error count\s*=\s*0[,\s]', output):
            raise RuntimeError(f'{logfile}: decoded bit errors')
        init = re.search(r'Context initialization CPU usec = ([\d.]+)', output)
        item = dict(example=label, mode=mode, trial=trial, api_us=float(m[2]), runs=int(m[1]),
                    process_wall_us=wall_us, context_init_us=float(init[1]) if init else None,
                    binary=str(path), binary_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    command=[str(path), *argv], log=str(logfile), returncode=r.returncode)
        rows.append(item)
        print(f'{label} {mode} trial={trial}: {item["api_us"]:.1f} us', flush=True)

    for trial in range(args.trials):
        for name, binary, argv in cases:
            # Alternate the order so one version does not consistently get
            # a different background-load or clock state.
            variants = [('before', args.before / binary), ('after', args.build / binary)]
            if trial % 2:
                variants.reverse()
            for mode, path in variants:
                run(name, path, argv, trial, mode)
    for name, binary, argv in cases:
        steady = argv[:-1] + [str(args.steady_runs)]
        if name == 'demod':
            steady.append('-w')
        for trial in range(3):
            run(name, args.build / binary, steady, trial, 'steady')
    metadata['smi_after'] = smi('device-after.txt')
    (args.output / 'environment.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + '\n')
    (args.output / 'samples.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False) + '\n')
    summary = []
    for name, _, _ in cases:
        baseline = 17.4 if name == 'ldpc' else 56.6
        for mode in ['before', 'after', 'steady']:
            group = [r for r in rows if r['example'] == name and r['mode'] == mode]
            values = [r['api_us'] for r in group]
            median = statistics.median(values)
            mean = statistics.mean(values)
            comparable = mode != 'steady'
            summary.append(dict(example=name, mode=mode, trials=len(values),
                median_us=median, mean_us=mean, min_us=min(values), max_us=max(values),
                a100x_historical_us=baseline if comparable else '',
                bw100_extra_latency_pct=(mean / baseline - 1) * 100 if comparable else '',
                bw100_median_extra_latency_pct=(median / baseline - 1) * 100 if comparable else '',
                within_30pct_observed=mean <= baseline * 1.3 if mode == 'after' else '',
                isolated_device_confirmed=args.exclusive,
                isolated_acceptance=(args.exclusive and mean <= baseline * 1.3)
                    if mode == 'after' else '',
                median_context_init_us=statistics.median([r['context_init_us'] for r in group
                    if r['context_init_us'] is not None]) if any(r['context_init_us'] is not None for r in group) else '',
                median_process_wall_us=statistics.median(r['process_wall_us'] for r in group)))
    with (args.output / 'comparison.tsv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=summary[0].keys(), delimiter='\t')
        w.writeheader()
        w.writerows(summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
