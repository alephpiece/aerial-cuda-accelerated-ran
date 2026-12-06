#!/usr/bin/env python3
"""Generate a HIP source tree and an explicit, non-certifying migration inventory.

Uses the installed DTK hipify-perl substitution table (AMD MIT-licensed tool).
Tokenizes once instead of applying thousands of regexes to every source line.
Does not rewrite identifiers inside comments/string literals, or change warp
semantics. Architecture-specific changes belong in the original source files.
"""
import argparse
import hashlib
import json
import pathlib
import re

TOKEN = re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\b[A-Za-z_]\w*\b')
INCLUDE = re.compile(r'(^\s*#\s*include\s*[<"])([^>"\n]+)([>"])', re.M)
RISKS = {
    'inline_assembly': r'\b(?:asm|__asm__)\b',
    'warp_collectives': r'\b__(?:shfl\w*|ballot\w*|activemask|syncwarp|match\w*)\b',
    'cuda_pipeline': r'cuda::|cooperative_groups/(?:memcpy_async|reduce)',
    'nvidia_math': r'cufftdx|cutlass|\bnvcuda\b|mma\.sync|wgmma',
    'tensorrt': r'NvInfer|nvinfer|NvOnnx|\.engine',
    'cuda_arch_gate': r'__CUDA_ARCH__|__CUDACC_VER_MAJOR__',
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=pathlib.Path, required=True)
    p.add_argument('--output', type=pathlib.Path, required=True)
    p.add_argument('--hipify', type=pathlib.Path, default=pathlib.Path('/opt/dtk/bin/hipify'))
    p.add_argument('--input-list', type=pathlib.Path, help='Relative source paths from CMake')
    a = p.parse_args()
    source, output = a.source.resolve(), a.output.resolve()
    if output == source or output in source.parents:
        p.error('output must not overwrite the source tree')
    table = a.hipify.read_text()
    table = table.split('sub simpleSubstitutions {', 1)[1].split('sub transformKernelLaunch', 1)[0]
    entries = re.findall(r'subst\("([^"]*)", "([^"]*)", "([^"]*)"\)', table)
    headers, names = {}, {}
    for old, new, kind in entries:
        old, new = old.replace(r'\/', '/'), new.replace(r'\/', '/')
        (headers if kind.startswith('include') else names)[old] = new
    # Driver node layout differs from runtime hipKernelNodeParams. Keep a cuPHY
    # descriptor, launched through hipModuleLaunchKernel; never alias the layouts.
    names['CUDA_KERNEL_NODE_PARAMS'] = 'cuphyHipKernelNodeParams'
    names['cudaGetFuncBySymbol'] = 'hipGetFuncBySymbol'
    names['cudaFuncSetAttribute'] = 'cuphyHipFuncSetAttribute'
    names['cuFuncSetAttribute'] = 'hipDrvFuncSetAttribute'
    for name in list(names):
        if re.fullmatch(r'CUDA_[RC]_\d+[FIU]', name):
            names[name] = name.replace('CUDA_', 'HIP_')
    headers['cuda_fp16.hpp'] = 'hip/hip_fp16.h'
    # The handoff used gsl-lite 0.x defaults with the gsl_lite namespace.
    headers['gsl-lite/gsl-lite.hpp'] = 'gsl/gsl-lite.hpp'
    headers['device_launch_parameters.h'] = 'hip/hip_runtime.h'
    # DTK 25.10 ships a reduce.h whose relative include is broken.  Keep the
    # CUDA include spelling so our HIP_ROOT compatibility header is selected.
    headers['cooperative_groups/reduce.h'] = 'cooperative_groups/reduce.h'
    names['CUmoduleLoadingMode_enum'] = 'hipModuleLoadingMode'
    # CUDA 12 graph node parameter API has direct HIP counterparts in DTK's
    # hip_runtime_api.h, but the bundled hipify table predates these symbols.
    names['CUgraphNodeParams'] = 'hipGraphNodeParams'
    names['CU_GRAPH_NODE_TYPE_CONDITIONAL'] = 'hipGraphNodeTypeConditional'
    names['cuGraphInstantiate'] = 'cuphyHipGraphInstantiate'
    names['cuGraphAddNode'] = 'hipGraphAddNode'
    names.update({'__activemask': 'cuphyHipActiveMask32', '__syncwarp': 'cuphyHipSyncWarp32',
                  '__ballot_sync': 'cuphyHipBallot32', '__any_sync': 'cuphyHipAny32',
                  '__all_sync': 'cuphyHipAll32', '__shfl_sync': 'cuphyHipShuffle32',
                  '__shfl_down_sync': 'cuphyHipShuffleDown32', '__shfl_up_sync': 'cuphyHipShuffleUp32',
                  '__shfl_xor_sync': 'cuphyHipShuffleXor32',
                  '__match_any_sync': 'cuphyHipMatchAny32',
                  '__match_all_sync': 'cuphyHipMatchAll32',
                  '__hcmadd': 'cuphyHipComplexFma'})
    names.update({'__hmin2': 'cuphyHipHalf2Min', '__hmax2': 'cuphyHipHalf2Max'})
    names['__cvta_generic_to_shared'] = 'cuphyHipSharedOffset'
    report = {'architecture': 'gfx936', 'wavefront': 64,
              'notice': 'Source transformation is not compilation or correctness validation.',
              'hipify_sha256': hashlib.sha256(a.hipify.read_bytes()).hexdigest(), 'files': []}
    inventory = output / 'migration_inventory.json'
    previous = (json.loads(inventory.read_text())['files'] if inventory.exists() else [])
    if a.input_list:
        paths = [pathlib.Path(path) for path in a.input_list.read_text().splitlines() if path]
        if any(path.is_absolute() or '..' in path.parts for path in paths):
            p.error('input paths must be relative to the source tree')
        inputs = [source / path for path in paths]
    else:
        inputs = sorted(source.rglob('*'))
    for f in inputs:
        if not f.is_file() or output == f or output in f.parents:
            continue
        rel = f.relative_to(source)
        if rel.parts[0] == 'hip' or any(x.startswith('build') for x in rel.parts):
            continue
        if f.suffix not in {'.cu', '.cuh', '.h', '.hpp', '.cpp', '.c', '.tpp'}:
            continue
        original = f.read_text()
        translated = TOKEN.sub(lambda m: names.get(m[0], m[0]), original)
        translated = INCLUDE.sub(lambda m: m[1] + headers.get(m[2], m[2]) + m[3]
                                 if headers.get(m[2], m[2]) else '', translated)
        target = output / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.read_text() != translated:
            target.write_text(translated)
        report['files'].append({'file': str(rel), 'changed': original != translated,
            'risks': {k: [n for n, line in enumerate(original.splitlines(), 1) if re.search(rx, line)]
                      for k, rx in RISKS.items() if re.search(rx, original)},
            'remaining_cuda_symbols': sorted(set(re.findall(r'\b(?:cuda[A-Z]\w*|CU_[A-Z_]\w*|CUDA_[A-Z_]\w*)\b', translated))),
            'validation': 'not_validated'})
    output.mkdir(parents=True, exist_ok=True)
    # Independent host parity-check tables, extracted from the upstream base
    # graph definitions. Validation computes H*c, not the encoder algorithm.
    ldpc = (source / 'src/cuphy/error_correction/nrLDPC.cuh').read_text()
    reference = ['// Derived from NVIDIA nrLDPC.cuh, Apache-2.0.\n#pragma once\nnamespace ldpc_reference {']
    for bg, rows, nnz in [(1, 46, 316), (2, 42, 197)]:
        for suffix, dims in [('csr_row_array', f'[{rows+1}]'), ('csr_col_array', f'[{nnz}]'),
                             ('shift_Z', f'[51][{nnz}]'), ('Z_shift_index', '[385]')]:
            if bg == 2 and suffix == 'Z_shift_index':
                continue  # Both upstream base graphs use bg1_Z_shift_index.
            name = f'bg{bg}_{suffix}'
            match = re.search(r'\b' + name + r'\s*(?:\[[^\]]*\])+\s*=\s*(\{[\s\S]*?\});', ldpc)
            if match is None:
                raise RuntimeError(f'Missing LDPC reference table: {name}')
            reference.append(f'static constexpr int {name}{dims} = {match[1]};')
    reference.append('}')
    ref_file = output / 'ldpc_reference.hpp'
    ref_text = '\n'.join(reference) + '\n'
    if not ref_file.exists() or ref_file.read_text() != ref_text:
        ref_file.write_text(ref_text)
    # Delete only paths owned by the previous translation. The inventory is
    # written last so an interrupted run can retry the cleanup.
    current = {entry['file'] for entry in report['files']}
    for entry in previous:
        if entry['file'] not in current:
            stale = output / entry['file']
            if stale.resolve().is_relative_to(output) and stale != output:
                stale.unlink(missing_ok=True)
    inventory.write_text(json.dumps(report, indent=2) + '\n')
    print(f'Prepared {len(report["files"])} source/header files in {output}')


if __name__ == '__main__':
    main()
