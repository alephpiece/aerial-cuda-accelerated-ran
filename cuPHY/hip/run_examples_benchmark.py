#!/usr/bin/env python3
"""Replay the A100X example case list on one isolated BW100 device.

Preserves per-case commands, input hashes, full stdout/stderr and verdict
evidence. A zero return code alone is never described as a reference pass.
"""
import argparse
import collections
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shlex
import signal
import subprocess
import time


TARGETS = {
    'bfc': 'bfc', 'cfo_ta_est': 'cfo_ta_est', 'ch_est': 'ch_est',
    'channel_eq': 'channel_eq', 'channel_estimation': 'channel_estimation',
    'csirs_rx_multi_cell': 'csirs_rx_multi', 'csirs_tx_multi_cell': 'csirs_tx_multi',
    'comp_cwTreeTypes': 'comp_cw_tree_types', 'csi_rs': 'csi_rs',
    'dl_rate_matching': 'dl_rate_matching', 'error_correction': 'ldpc_example',
    'graphs': 'graphs_example', 'ldpc_encode': 'ldpc_encode',
    'modulation_mapper': 'modulation_mapper', 'pdcch': 'pdcch',
    'pdcch_tx_multi_cell': 'pdcch_multi', 'pdsch_dmrs': 'pdsch_dmrs',
    'pdsch_tx': 'pdsch_tx', 'pdsch_tx_multi_cell': 'pdsch_multi',
    'polar_decoder': 'polar_decoder', 'polar_encoder': 'polar_encoder',
    'polar_seg_deRm_deItl': 'polar_seg_derm_deitl',
    'prach_receiver_multi_cell': 'prach_multi',
    'pucch_F0_receiver': 'pucch_f0', 'pucch_F1_receiver': 'pucch_f1',
    'pucch_F234_uci_seg': 'pucch_uci_seg', 'pucch_F2_front_end': 'pucch_f2_front_end',
    'pucch_F3_front_end': 'pucch_f3_front_end', 'pucch_F3_segLLRs': 'pucch_f3_seg_llrs',
    'pucch_rx_pipeline': 'pucch_rx_pipeline', 'pusch_rateMatch': 'pusch_rate_match',
    'pusch_rx_multi_pipe': 'pusch_rx_multi', 'simplex_decoder': 'simplex_decoder',
    'srs_bfw': 'srs_bfw', 'srs_chEst': 'srs_ch_est',
    'srs_rx_pipeline': 'srs_rx_pipeline', 'srs_tx': 'srs_tx', 'ss': 'ss',
    'ssb_tx_multi_cell': 'ssb_multi', 'sym_demod': 'sym_demod',
    'test_example': 'test_example', 'uciOnPusch_csi2_ctrl': 'uci_csi2_ctrl',
    'uciOnPusch_deSeg_part0': 'uci_deseg_part0',
    'uciOnPusch_deSeg_part2': 'uci_deseg_part2', 'uci_on_pusch_deRm': 'uci_deratematch',
}
UNAVAILABLE = {
    'ReedMuller_decoder': 'SKIP_NO_TV: 基线和本地该目录均无可用测试向量。',
    'cuphy_pti_example': 'UNSUPPORTED: NIC PCI/PCIe时间戳示例，当前HIP后端未提供对应入口。',
    'cupti_example': 'UNSUPPORTED: NVIDIA CUPTI专用接口不适用于BW100 HIP。',
    'delay_kernel_bench': 'UNSUPPORTED: 当前BW100 TV辅助库仅支持零人为延迟，未迁移该非零GPU延迟基准。',
    'gen_pucch_perf_curve': 'SKIP_NO_TV: 基线无输入；本地目录也无独立曲线测试向量/runner。',
    'gen_pusch_bler_curve': 'SKIP_NO_TV: 基线无输入；本地目录也无独立曲线测试向量/runner。',
    'prach_test': 'SKIP_NO_TV: 基线无输入；本地目录也无独立性能曲线测试向量/runner。',
    'pusch_crc': 'SKIP_NO_TV: 基线无输入；本地目录也无独立CRC测试向量/runner。',
}
CHANNELS = {
    'csirs_rx_multi_cell': 'CSIRS_RX', 'csirs_tx_multi_cell': 'CSIRS',
    'pdcch_tx_multi_cell': 'PDCCH', 'pdsch_tx_multi_cell': 'PDSCH',
    'prach_receiver_multi_cell': 'PRACH', 'ssb_tx_multi_cell': 'SSB',
}


def run_capture(cmd, env=None, timeout=30):
    try:
        r = subprocess.run(cmd, text=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, env=env, timeout=timeout)
        return r.stdout
    except Exception as exc:
        return repr(exc)


def reference_cases(path):
    text = path.read_text()
    starts = list(re.finditer(r'^\[(\d+)/53\] example=(\S+)\s+case=(.*)$', text, re.M))
    cases = []
    for idx, m in enumerate(starts):
        block = text[m.start():starts[idx + 1].start() if idx + 1 < len(starts) else len(text)]
        # Stop before summary/root-cause notes for the final case.
        block = block.split('执行汇总 (summary)', 1)[0]
        cases.append(dict(index=int(m[1]), example=m[2], case=m[3].strip(),
                          a100_cmd=re.search(r'^CMD\s*:\s*(.*)$', block, re.M)[1],
                          a100_result=re.search(r'^RESULT\s*:\s*(.*)$', block, re.M)[1],
                          a100_output=block))
    return cases


def errors_in(text):
    errors = []
    for line in text.splitlines():
        low = line.lower()
        if not re.search(r'mismatch|\bfail(?:ed|ure)?\b|\bexception\b|\berror\b|\bnan\b', low):
            continue
        if any(x in low for x in ['no mismatches', 'zero mismatches', 'execution completed']):
            continue
        if re.search(r'\b0\s+mismatches?\b', low):
            continue
        if re.search(r'(?:mismatch(?:es)?|error)\s+count\s*[:=]\s*0(?:\D|$)', low):
            continue
        if re.search(r'metric\s*-\s*tb crc error.*mismatchedcrc tbs\s+0\b', low):
            continue
        if re.search(r'mismatch detected|mismatch found|reference check:\s*failed|\bexception(?:\s+during|:)|'
                     r'\b[1-9][0-9]*\s+mismatches?\s+out', low):
            errors.append(line)
        elif re.search(r'\b(?:bit|byte|block) error count\s*[:=]\s*[1-9]', low):
            errors.append(line)
        elif re.search(r'\b(?:error|failed)\s*[:!]\s*', low):
            errors.append(line)
        elif re.search(r'\bnan\b', low):
            errors.append(line)
        elif re.fullmatch(r'\s*ERROR\s*', line):
            errors.append(line)
        elif re.search(r'(?:\[ERR\]|\bERR\b).*\bERROR\b', line):
            errors.append(line)
    return list(dict.fromkeys(errors))


def reference_evidence(text):
    out = []
    for line in text.splitlines():
        if re.search(r'no mismatches|no mistmatched detected|no errors detected|'
                     r'\b0\s+(?:codeword type\s+)?mismatches?|\bPASS(?:ED)?\b|comparison passed|refScaler|'
                     r'(?:bit|byte|block) error (?:count|rate)|error count:\s*0|'
                     r'coded_byte_errors=0\s+tx_byte_errors=0|mismatch count|mismatchedcrc tbs\s+0\b', line, re.I):
            out.append(line)
    return list(dict.fromkeys(out))


def case_errors(example, text):
    errors = errors_in(text)
    # The upstream LDPC example has an inverted diagnostic: if(!fail) logs
    # the bare word ERROR. Only waive that exact message when this execution
    # also independently reports zero information/parity errors and passes
    # the explicit reference comparison added by the HIP port.
    if example == 'ldpc_encode' and 'LDPC reference comparison passed:' in text and re.search(
            r'k_error_word_count:\s*0\s+n_error_word_count:\s*0\b', text):
        errors = [line for line in errors if not re.fullmatch(r'\[ERR\]\s+ERROR\s*', line)]
    return errors


def validation_level(case):
    if case['result'] != 'PASS':
        return 'FAILED'
    if case['example'] == 'graphs':
        return 'NO_WORK'
    if case.get('evidence'):
        return 'REFERENCE_EVIDENCE'
    if 'reference checks enabled' in case.get('output', '').lower():
        return 'REFERENCE_CHECK_ENABLED'
    return 'RUN_ONLY'


def metrics(text):
    return list(dict.fromkeys(line for line in text.splitlines() if re.search(
        r'GPU (?:Time|Steady Time)|CPU Time|elapsed time|throughput|(?:time|latency).*usec|'
        r'Average.*(?:us|ms|sec)|\b(?:us|ms)\b.*avg|[0-9].*(?:Gbps|MiB)|Completed.*launch', line, re.I)))


def pusch_times(text):
    normal = re.search(r'GPU Time usec[^\n]*?Run-P2\s+([\d.]+)', text)
    steady = re.search(r'GPU Steady Time[^\n]*?Run-P2\s+([\d.]+)', text)
    return (float(normal[1]) if normal else None, float(steady[1]) if steady else None)


def prepare_case(case, root, logs):
    ex, name = case['example'], case['case']
    slug = re.sub(r'[^A-Za-z0-9_.-]+', '_', name).strip('_') or 'noinput'
    work = logs / 'work' / (ex + '_' + slug)
    work.mkdir(parents=True, exist_ok=True)
    src = root / 'examplesTotal_TV' / ex
    if src.is_dir():
        for p in src.iterdir():
            dest = work / p.name
            if p.is_file() and not dest.exists():
                dest.symlink_to(p)
    note = []
    case['workdir'] = str(work)
    case['input_sha256'] = ''
    if not name.startswith('<'):
        inp = src / name
        if not inp.is_file():
            return None, work, ['MISSING_INPUT: ' + str(inp)]
        case['input_sha256'] = hashlib.sha256(inp.read_bytes()).hexdigest()
        case['input_path'] = str(inp)
    if ex in UNAVAILABLE:
        return None, work, [UNAVAILABLE[ex]]
    target = 'cuphy_hip_' + TARGETS[ex]
    binary = root / 'build_bw100' / target
    if not binary.is_file():
        return None, work, ['UNSUPPORTED: HIP executable missing: ' + str(binary)]
    case['binary_sha256'] = hashlib.sha256(binary.read_bytes()).hexdigest()
    if ex == 'ldpc_encode':
        args = ['-p', name]  # filename contains an embedded space
        note.append('文件名包含空格，作为单个argv传入；检查实际编码输出，而非仅检查rc。')
        note.append('原example存在if(!fail)打印裸ERROR的反向日志；仅在实际输出系统位/校验位错误均为0且reference passed时豁免这条裸ERROR，不豁免其他错误。')
    else:
        args = shlex.split(case['a100_cmd'])[1:]
    if ex in CHANNELS:
        doc = {'cells': 1, 'slots': [{CHANNELS[ex]: [name]}]}
        # JSON is a valid YAML 1.2 document, also accepted by yaml-cpp.
        (work / 'cells_slots.yaml').write_text(json.dumps(doc, indent=2) + '\n')
        note.append('生成单cell/单slot cells_slots.yaml，直接引用同名CUPHY向量；未把FAPI配套文件算作独立算法执行。')
    if ex in {'bfc', 'srs_tx', *CHANNELS}:
        args += ['-d', '0']
        note.append('HIP TV辅助库仅支持零人为GPU延迟，显式设置-d 0。')
    if ex == 'pusch_rx_multi_pipe':
        args += ['-w', '0', '-g', '0']
        note.append('保留-r 10；人为延迟-w 0。同时记录含冷启动均值和排除首轮的9次均值，另补跑1000次。')
    if ex == 'graphs':
        note.append('上游此example的实际Graph工作负载被注释；rc=0仅表示空入口成功，不能证明Graph性能。')
    if ex == 'channel_estimation':
        note.append('按基线-i传入真实HDF5；程序打印插值输出，未内置完整reference比较。')
    if ex == 'cfo_ta_est':
        note.append('沿用A100X默认参数原样尝试；该批向量CFO/TA未启用，失败不可记为算法通过。')
    if ex == 'pucch_F2_front_end':
        note.append('运行独立F2前端入口并保留其原参考阈值；不以完整PUCCH pipeline通过替代本组件判定。')
    return [str(binary), *args], work, note


def execute(cmd, work, log, env, timeout):
    def stop(proc):
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=3)
        except ProcessLookupError:
            proc.wait()
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()

    start = time.monotonic()
    timed_out = False
    with log.open('w') as f:
        proc = subprocess.Popen(cmd, cwd=work, env=env, stdout=f, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            stop(proc)
            rc = 124
        except BaseException:
            stop(proc)
            raise
    return rc, time.monotonic() - start, timed_out, log.read_text(errors='replace')


def write_report(path, meta, cases, supplements):
    counts = collections.Counter(c['result'] for c in cases)
    out = [
        '=' * 72,
        ' 海光BW100 cuPHY examples — A100X基线逐用例对照执行结果',
        f' 生成时间  : {datetime.datetime.now(datetime.timezone.utc).isoformat()}',
        f' GPU       : 物理HCU {meta["device"]}，HIP可见设备0；BW100 gfx936 / Wave64',
        ' 性能策略  : high；结束后恢复原策略auto；无功耗上限修改或超频',
        ' 运行环境  : ' + json.dumps(meta.get('runtime_environment', {}), ensure_ascii=False, sort_keys=True),
        f' 项目      : {meta["root"]}',
        f' Git HEAD  : {meta["head"]}，含已存在的未提交迁移和优化代码',
        f' 参考报告  : {meta["reference"]}',
        f' 参考SHA256: {meta["reference_sha256"]}',
        f' 完整日志  : {meta["logs"]}',
        f' 复现脚本  : {meta["root"]}/cuPHY/hip/run_examples_benchmark.py',
        ' 构建选项  : CUPHY_USE_HIP=ON, CMAKE_BUILD_TYPE=Release, CUPHY_HIP_BENCHMARK_STDIO_LOG=ON',
        ' 说明      : 53类example、210条基线记录逐条列出；每个实际case独立工作目录。',
        '             PASS仅代表无已检测错误；VALIDATION单列是否存在明确参考比较证据。',
        '             无runner、无输入和NVIDIA专用入口单列，未执行项不记为通过。',
        '             人为延迟改为0；API与调度差异保留在NOTE，性能仅作当前配置观察。',
        '             完整日志包含stdout/stderr；示例入口与dataset比较已启用可选stdio日志，设备库保持原构建。',
        '=' * 72, '',
        '--- 设备与软件信息（运行前） ---', meta['hardware'], meta['compiler'],
        'DTK版本文件: ' + meta.get('dtk_version', ''), meta.get('driver', ''),
        '--- 运行前全卡状态 ---', meta['all_devices'], '',
        '--- 测试时设备性能策略/频率 ---', meta.get('hardware_high', ''), '',
    ]
    for c in cases:
        out += ['=' * 72, f'[{c["index"]}/53] example={c["example"]:<25} case={c["case"]}',
                'A100_CMD: ' + c['a100_cmd'], 'A100_RESULT: ' + c['a100_result'],
                'CMD     : ' + (shlex.join(c['command']) if c['command'] else '<not executed>'),
                'ENV     : HIP_VISIBLE_DEVICES=' + str(meta['device']) + ' CUPHY_HIP_BENCHMARK_LOG=1 (ROCR_VISIBLE_DEVICES unset)',
                'WORKDIR : ' + c['workdir'], 'EXIT    : ' + str(c.get('returncode', 'N/A')),
                'RESULT  : ' + c['result'], 'VALIDATION: ' + c['validation'],
                'WALL_S  : ' + str(c.get('wall_seconds', 'N/A')),
                'INPUT_SHA256: ' + c.get('input_sha256', ''),
                'NOTE    : ' + '；'.join(c['notes'])]
        a100_metrics = metrics(c['a100_output'])
        if a100_metrics:
            out += ['--- A100X reference performance ---', *a100_metrics]
        if c.get('errors'):
            out += ['--- error evidence ---', *c['errors'][:30]]
        if c.get('evidence'):
            out += ['--- reference/validation evidence ---', *c['evidence'][:30]]
        out += ['--- performance metrics ---', *(c.get('metrics') or ['<no GPU timing metric emitted>']),
                '--- output (last 15 lines) ---', *c.get('output_tail', []),
                '--- full log: ' + c['log'] + ' ---', '']
    out += ['=' * 72, '执行汇总 (summary)', '=' * 72,
            f'总case记录数: {len(cases)}',
            f'实际执行数   : {sum(bool(c["command"]) for c in cases)}',
            '分项统计     : ' + '  '.join(f'{k}={v}' for k, v in sorted(counts.items())),
            '验证层级     : ' + str(dict(collections.Counter(c['validation'] for c in cases))), '',
            '#    example                       PASS / executed / total   结果']
    by = collections.defaultdict(list)
    for c in cases:
        by[c['example']].append(c)
    for ex, rows in by.items():
        cc = collections.Counter(c['result'] for c in rows)
        out.append(f'{rows[0]["index"]:<4} {ex:<29} {cc["PASS"]:>3} / {sum(bool(c["command"]) for c in rows):>3} / {len(rows):<3} ' + str(dict(cc)))
    out += ['', '未通过/未执行case明细:']
    for c in cases:
        if c['result'] != 'PASS':
            reason = (c.get('errors') or c['notes'] or ['rc=' + str(c.get('returncode'))])[0]
            out.append(f'[{c["index"]:2}] {c["example"]:<28} {c["case"]:<48} {c["result"]}: {reason}')
    out += ['', '=' * 72, 'PUSCH同向量性能对照（GPU event / us）', '=' * 72,
            'case\tA100X_10次RunP2\tBW100_10次RunP2\tBW100排除首轮9次\tBW100补充1000次稳态']
    for c in cases:
        if c['example'] != 'pusch_rx_multi_pipe':
            continue
        a, _ = pusch_times(c['a100_output'])
        b, steady = pusch_times(c.get('output', ''))
        sup = next((x for x in supplements if x['case'] == c['case']), {})
        out.append(f'{c["case"]}\t{a}\t{b}\t{steady}\t{sup.get("steady_us")}')
    out += ['', '短跑包含HIP模块首次初始化，10次普通均值不可直接代表稳态slot时延。',
            '补充1000次结果排除首轮，用于稳定性参考；不与A100X的10次短跑作严格等条件加速比。',
            '人工delay为0，A100X保留了部分delay；不同GPU、频率、SDK和输出校验策略也可能影响时延。', '',
            '--- 补充1000次PUSCH执行 ---']
    for s in supplements:
        out += [s['case'], 'CMD: ' + shlex.join(s['command']),
                'RESULT: ' + s['result'], *s['metrics'], 'LOG: ' + s['log']]
    out += ['', '--- A100X标记PASS但日志出现mismatch或ERROR、需要复核的基线记录 ---']
    for c in cases:
        errs = errors_in(c['a100_output'])
        if c['a100_result'].startswith('PASS') and errs:
            out += [c['example'] + ' ' + c['case'] + ': ' + c['a100_result'], *errs[:5]]
    out += ['', '--- 统计边界 ---',
            '本报告严格沿用A100X的210条记录，不等于398个HDF5均已算法验证。',
            'RUN_ONLY: 程序退出成功，但现有输出无足够的独立参考验证证据。',
            'NO_WORK: 上游graphs例程中的工作负载已注释，不计作Graph算法通过。',
            'REFERENCE_EVIDENCE: 存在程序reference检查证据；不代表日志中未输出的全部中间Tensor均逐项比较。',
            'REFERENCE_CHECK_ENABLED: PDSCH日志及命令确认独立参考检查阶段已启用并成功返回，但成功比较明细在设备库中被抑制。',
            'HDF5 SHA256用于证明本次使用的本地输入；A100X原始HDF5未提供校验和，无法证明两机数据字节完全相同。',
            '未对算法、参考阈值或数据向量做调整；追加入口仅复用既有HIP库与原example源码。',
            '本次未执行项不会借用历史日志或其他验证程序标记为通过。', '',
            '--- 本轮发现与历史结论修正 ---',
            'CFO/TA五个向量：均返回失败，日志明确缺少至少两个时域信道估计，且输入CFO/TA标志关闭。',
            'PUCCH F2独立前端五个向量：按原始数值判据失败；同名A100X组件同样失败。',
            'UCI四个用例：CSI2控制TV7519、deSeg_part2 TV7520/7521、deRm TV7502出现明确mismatch，但进程rc为0。',
            '上述四条UCI记录在A100X报告中被标为PASS(rc0)，本报告按失败计入。',
            '历史BW100报告中相应UCI用例的通过结论也需要更正；历史191个运行覆盖不等于191个严格算法验证通过。',
            'LDPC编码：原example在if(!fail)成功分支打印ERROR。已检查本轮系统位/校验位错误均为0，且显式reference passed，不能因这一条反向日志判失败。',
            'graphs：上游示例主体被注释，属于NO_WORK，未把其零退出码视为Graph算法验证证据。', '']
    path.write_text('\n'.join(out))


def refresh_results(args):
    """Reassess saved actual logs after an audit-rule correction; do not rerun GPU work."""
    meta = json.loads((args.logs / 'environment.json').read_text())
    version_files = [Path('/opt/dtk/.info') / name for name in ('version-dev', 'version-libs', 'rocm_version')]
    if meta.get('dtk_version') == '<not available>':
        meta['dtk_version'] = '; '.join(f'{p.name}={p.read_text().strip()}' for p in version_files if p.is_file())
    (args.logs / 'environment.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    results = json.loads((args.logs / 'results.json').read_text())
    supplements = json.loads((args.logs / 'supplements.json').read_text())
    for c in results:
        if not c['command']:
            continue
        output = Path(c['log']).read_text(errors='replace')
        c['output'] = output
        c['errors'] = case_errors(c['example'], output)
        c['evidence'] = reference_evidence(output)
        c['metrics'] = metrics(output)
        c['result'] = ('TIMEOUT' if c['returncode'] == 124 else
                       'FAIL' if c['returncode'] or c['errors'] else 'PASS')
        c['validation'] = validation_level(c)
        if c['example'] == 'ldpc_encode':
            note = '原源码if(!fail)成功分支打印裸ERROR；本轮系统位/校验位错误均为0且显式reference passed，豁免该反向日志。'
            if note not in c['notes']:
                c['notes'].append(note)
    write_report(args.output, meta, results, supplements)
    (args.logs / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2))
    cols = ['index', 'example', 'case', 'a100_result', 'result', 'validation',
            'returncode', 'wall_seconds', 'input_sha256', 'log']
    lines = ['\t'.join(cols)]
    for c in results:
        lines.append('\t'.join(str(c.get(k, '')).replace('\t', ' ') for k in cols))
    (args.logs / 'results.tsv').write_text('\n'.join(lines) + '\n')
    print('AUDITED SUMMARY', dict(collections.Counter(c['result'] for c in results)))
    print('VALIDATION', dict(collections.Counter(c['validation'] for c in results)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, default=Path('/root/cuPHY-BW100-20261022/A100X-examples-benchmark-result.txt'))
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--device', type=int, default=1)
    p.add_argument('--output', type=Path, default=Path('/root/cuPHY-BW100-20261022/BW100-examples-benchmark-result.txt'))
    p.add_argument('--logs', type=Path, default=Path('/root/cuPHY-BW100-20261022/BW100-cuphy-example-logs-20261019-final'))
    p.add_argument('--timeout', type=int, default=120)
    p.add_argument('--refresh-only', action='store_true', help='Reassess saved actual logs without running GPU work')
    args = p.parse_args()
    if args.refresh_only:
        refresh_results(args)
        return
    args.logs.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for key in ('ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES', 'HSA_CU_MASK', 'ROC_GLOBAL_CU_MASK', 'CUPHY_HIP_LDPC_GENERIC', 'CUPHY_HIP_NATIVE_GRAPH',
                'CUPHY_HIP_LDPC_ALGO', 'CUPHY_HIP_LDPC_EARLY_STOP'):
        env.pop(key, None)
    env['HIP_VISIBLE_DEVICES'] = str(args.device)
    env['CUPHY_HIP_BENCHMARK_LOG'] = '1'
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    cases = reference_cases(args.reference)
    meta = dict(root=str(args.root), reference=str(args.reference), logs=str(args.logs), device=args.device,
                runtime_environment={k: env[k] for k in ('HIP_ENABLE_DEFERRED_LOADING', 'HIP_MODULE_LOADING', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'HSA_CU_MASK', 'ROC_GLOBAL_CU_MASK', 'HIP_GRAPH_ACCUMULATE_DISPATCH', 'HIP_GRAPH_USE_CMD_CACHE', 'HIP_KERNEL_BATCH_CEILING') if k in env},
                head=run_capture(['git', '-C', str(args.root), 'rev-parse', 'HEAD']).strip(),
                reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
                all_devices=run_capture(['hy-smi']),
                hardware=run_capture(['hy-smi', '-d', str(args.device), '--showproductname', '--showbus',
                                      '--showmeminfo', 'vram', '--showperflevel', '--showclocks']),
                compiler=run_capture(['/opt/dtk/llvm/bin/clang++', '--version']),
                driver=run_capture(['hy-smi', '--showdriverversion']),
                dtk_version=Path('/opt/dtk/.info/version').read_text().strip()
                    if Path('/opt/dtk/.info/version').is_file() else '<not available>')
    (args.logs / 'environment.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    results = []
    supplements = []
    try:
        perf = run_capture(['hy-smi', '-d', str(args.device), '--setperflevel', 'high'])
        (args.logs / 'setperf_high.log').write_text(perf)
        meta['hardware_high'] = run_capture(['hy-smi', '-d', str(args.device),
                                              '--showperflevel', '--showclocks'])
        (args.logs / 'environment.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        for n, c in enumerate(cases, 1):
            cmd, work, note = prepare_case(c, args.root, args.logs)
            c['command'], c['notes'] = cmd, note
            log = args.logs / (f'{n:03d}_' + work.name + '.log')
            c['log'] = str(log)
            if cmd is None:
                c['result'] = ('SKIP_NO_TV' if note[0].startswith('SKIP_NO_TV') else
                               'MISSING_INPUT' if note[0].startswith('MISSING_INPUT') else 'UNSUPPORTED')
                c['validation'] = 'NOT_EXECUTED'
                log.write_text('\n'.join(note) + '\n')
            else:
                rc, elapsed, timed_out, output = execute(cmd, work, log, env, args.timeout)
                c.update(returncode=rc, wall_seconds=round(elapsed, 6), output=output,
                         output_tail=output.splitlines()[-15:], errors=case_errors(c['example'], output),
                         evidence=reference_evidence(output), metrics=metrics(output))
                c['result'] = 'TIMEOUT' if timed_out else 'FAIL' if rc or c['errors'] else 'PASS'
                c['validation'] = validation_level(c)
            results.append(c)
            print(f'{n:03d}/{len(cases)} {c["example"]:<28} {c["result"]:<12} {c["case"]}', flush=True)
            (args.logs / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2))
            if n % 10 == 0:
                write_report(args.output, meta, results, supplements)
        # Supplement short baseline runs with a stable PUSCH measurement.
        for c in results:
            if c['example'] != 'pusch_rx_multi_pipe' or not c['command']:
                continue
            cmd = [str(args.root / 'build_bw100/cuphy_hip_pusch_rx_multi'), '-i', c['case'],
                   '-r', '1000', '-m', '0', '-K', '0', '-w', '0', '-g', '0']
            log = args.logs / ('supplement_1000_' + c['case'] + '.log')
            rc, elapsed, timed_out, output = execute(cmd, Path(c['workdir']), log, env, args.timeout)
            _, steady = pusch_times(output)
            row = dict(case=c['case'], command=cmd, log=str(log), returncode=rc,
                       wall_seconds=elapsed, steady_us=steady, metrics=metrics(output),
                       result='PASS' if not rc and not case_errors(c['example'], output) else 'FAIL')
            supplements.append(row)
            print(f'SUPPLEMENT {c["case"]}: {row["result"]}, steady={steady} us', flush=True)
    finally:
        (args.logs / 'restore_perf.log').write_text(run_capture(
            ['hy-smi', '-d', str(args.device), '--setperflevel', 'auto']))
        (args.logs / 'hardware_after.log').write_text(run_capture(['hy-smi']))
        write_report(args.output, meta, results, supplements)
        (args.logs / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2))
        (args.logs / 'supplements.json').write_text(json.dumps(supplements, ensure_ascii=False, indent=2))
        cols = ['index', 'example', 'case', 'a100_result', 'result', 'validation',
                'returncode', 'wall_seconds', 'input_sha256', 'log']
        lines = ['\t'.join(cols)]
        for c in results:
            lines.append('\t'.join(str(c.get(k, '')).replace('\t', ' ') for k in cols))
        (args.logs / 'results.tsv').write_text('\n'.join(lines) + '\n')
        print('SUMMARY', dict(collections.Counter(c['result'] for c in results)), flush=True)
        print('REPORT', args.output, flush=True)


if __name__ == '__main__':
    main()
