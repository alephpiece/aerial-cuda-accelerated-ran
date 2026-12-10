#!/usr/bin/env python3
"""Compare optimized and retained generic decoders on identical input tensors.

Compares the exported HDF5 tensors byte for byte. The example exports
soft outputs as FP32 after converting them from decoder-native FP16.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import h5py
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', type=int, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HIP_VISIBLE_DEVICES=str(args.device), CUPHY_HIP_BENCHMARK_LOG='1')
    for key in ('HSA_CU_MASK', 'ROC_GLOBAL_CU_MASK', 'CUPHY_HIP_LDPC_GENERIC'):
        env.pop(key, None)
    results = []

    def compare(name, options):
        outputs = []
        counts = []
        for generic in [True, False]:
            mode = 'generic' if generic else 'optimized'
            target = args.output / f'{name}-{mode}.h5'
            runenv = dict(env)
            if generic:
                runenv['CUPHY_HIP_LDPC_GENERIC'] = '1'
            command = [str(args.binary.resolve()), *options, '-r', '1', '-u', '-o', str(target.resolve())]
            r = subprocess.run(command, env=runenv, capture_output=True, text=True, timeout=120)
            (args.output / f'{name}-{mode}.log').write_text(r.stdout + r.stderr)
            if r.returncode:
                raise RuntimeError(f'{name}/{mode}: rc={r.returncode}: {r.stdout[-500:]}')
            outputs.append(target)
            count = re.search(r'bit error count = (\d+)', r.stdout)
            if not count:
                raise RuntimeError(f'{name}/{mode}: missing hard-decision error count')
            counts.append(int(count[1]))
        with h5py.File(outputs[0]) as a, h5py.File(outputs[1]) as b:
            equal = {key: a[key][...].tobytes() == b[key][...].tobytes()
                     for key in ['sourceData', 'inputLLR', 'outputLLR', 'decodedData']}
        result = dict(case=name, tensors_byte_equal=equal, hard_bit_error_counts=counts,
                      passed=all(equal.values()) and counts[0] == counts[1])
        results.append(result)
        print(json.dumps(result), flush=True)
        return outputs[0]

    seed = compare('z384-p8-n1-snr10', [])
    for z, parity, iterations, snr in [
            (384, 8, 0, 0), (384, 8, 4, 0), (384, 8, 10, -2), (384, 4, 3, 1),
            (128, 8, 4, 0), (128, 5, 3, 0), (64, 6, 2, 0), (32, 7, 3, 0),
            (384, 8, 1, -6), (384, 8, 1, 0), (384, 8, 1, 20)]:
        compare(f'z{z}-p{parity}-n{iterations}-snr{snr}',
                ['-Z', str(z), '-p', str(parity), '-n', str(iterations), '-S', str(snr)])
    for z in [2, 3, 7, 15, 24, 56, 96, 192]:
        compare(f'packing-z{z}', ['-Z', str(z), '-S', '0'])
    compare('codewords4', ['-w', '4'])
    compare('codewords4-iterations3', ['-w', '4', '-n', '3', '-S', '0'])
    for norm in ['0.0', '0.5', '1.0']:
        compare(f'norm{norm}', ['-m', norm, '-S', '0'])
    for clamp in ['0.00001', '2', '32', '64']:
        compare(f'clamp{clamp}', ['-C', clamp, '-S', '0'])

    # Exercise ties, signed zero, subnormals and saturation using the public
    # file-input API. These inputs test equivalence, not error-free decoding.
    patterns = dict(
        zeros=np.array([0.0, -0.0], dtype=np.float32),
        ties=np.array([1., 1., -1., -1., 2., -2.], dtype=np.float32),
        half_subnormals=np.array([2.**-24, -(2.**-24), 2.**-14, -(2.**-14)], dtype=np.float32),
        saturated=np.array([1e10, -1e10, 0., -0.], dtype=np.float32),
        nonfinite=np.array([np.nan, np.inf, -np.inf, 0., -0.,
                            np.finfo(np.float32).max], dtype=np.float32))
    for name, pattern in patterns.items():
        path = args.output / f'input-{name}.h5'
        shutil.copyfile(seed, path)
        with h5py.File(path, 'r+') as f:
            ds = f['inputLLR']
            ds[...] = np.resize(pattern, ds.size).reshape(ds.shape)
        compare(name, ['-i', str(path.resolve())])
    (args.output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    if not all(r['passed'] for r in results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
