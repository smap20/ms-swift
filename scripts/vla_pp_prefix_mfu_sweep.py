#!/usr/bin/env python3
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
LAUNCH = REPO / 'scripts' / 'vla_pp_prefix_mfu_launch.py'
DEFAULT_OUTPUT_ROOT = REPO / 'artifacts' / 'qwen3_vla_32b_prefix_mfu_sweep'
DEFAULT_BATCHES = [64, 128, 256, 512]
DEFAULT_LAYOUTS = ['1x8', '2x4', '4x2', '8x1']


def parse_layout(text: str) -> tuple[int, int]:
    tp, pp = text.lower().split('x', 1)
    return int(tp), int(pp)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def infer_failure_reason(payload: dict) -> str:
    patterns = ('Traceback', 'OutOfMemory', 'CUDA out of memory', 'ValueError', 'RuntimeError', 'ChildFailedError')
    for log_key in ('local_log', 'remote_log'):
        ref = payload.get(log_key, '')
        if not ref:
            continue
        if ':' in ref and not ref.startswith('/'):
            host, path = ref.split(':', 1)
            cmd = ['ssh', host, f"rg -n '{'|'.join(patterns)}' {path} | tail -n 1"]
        else:
            cmd = ['/bin/bash', '-lc', f"rg -n '{'|'.join(patterns)}' {ref} | tail -n 1"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        line = proc.stdout.strip()
        if line:
            return line
    if payload.get('timed_out'):
        return 'timed_out'
    return ''


def render_markdown(report: dict) -> str:
    lines = [
        '# Qwen3-VL-32B Prefix MFU Sweep',
        '',
        f"Date: {report['date']}",
        '',
        '## Setup',
        '',
        f"- Model: `{report['model_dir']}`",
        f"- Nodes: `2 x 8 GPU`",
        f"- Layouts: `{', '.join(report['layouts'])}`",
        f"- Local batch sweep: `{', '.join(str(x) for x in report['batches'])}`",
        f"- Search warmup/measure: `{report['warmup_iters']}/{report['measure_iters']}`",
        '',
        '## Summary',
        '',
    ]

    best = report.get('best_overall')
    if best is None:
        lines.append('- No successful MFU runs were recorded.')
    else:
        lines.extend([
            f"- Best overall MFU: `{best['estimated_mfu'] * 100:.2f}%` at `TP={best['tp_size']}, PP={best['pp_size']}, DP={best['dp_size']}, batch={best['batch_size']}`",
            f"- Throughput at that point: `{best['global_samples_per_second']:.2f}` samples/s, `{best['global_tokens_per_second']:.2f}` tokens/s",
            f"- Peak memory at that point: `{best['peak_memory_gib']:.2f} GiB`",
        ])

    lines.extend([
        '',
        '## Per-Layout Best',
        '',
        '| TP | PP | DP | Best Local Batch | Best MFU | Samples/s | Tokens/s | Peak Mem (GiB) |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for item in report['layout_summaries']:
        if item['best'] is None:
            lines.append(f"| {item['tp_size']} | {item['pp_size']} | {item['dp_size']} | - | fail | - | - | - |")
        else:
            best = item['best']
            lines.append(
                f"| {item['tp_size']} | {item['pp_size']} | {item['dp_size']} | {best['batch_size']} | "
                f"{best['estimated_mfu'] * 100:.2f}% | {best['global_samples_per_second']:.2f} | "
                f"{best['global_tokens_per_second']:.2f} | {best['peak_memory_gib']:.2f} |")

    lines.extend([
        '',
        '## Sweep Results',
        '',
        '| TP | PP | DP | Local Batch | Status | MFU | Samples/s | Peak Mem (GiB) | Note |',
        '| --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- |',
    ])
    for item in report['runs']:
        if item['success']:
            result = item['result']
            lines.append(
                f"| {item['tp_size']} | {item['pp_size']} | {item['dp_size']} | {item['batch_size']} | pass | "
                f"{result['estimated_mfu'] * 100:.2f}% | {result['global_samples_per_second']:.2f} | "
                f"{result['peak_memory_gib']:.2f} |  |")
        else:
            note = item.get('failure_reason', '').replace('|', '/')
            lines.append(
                f"| {item['tp_size']} | {item['pp_size']} | {item['dp_size']} | {item['batch_size']} | fail | - | - | - | {note} |")
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', default='/mnt/starvla_workspace/checkpoints/Qwen3-VL-32B-Instruct')
    parser.add_argument('--layouts', nargs='+', default=DEFAULT_LAYOUTS)
    parser.add_argument('--batches', nargs='+', type=int, default=DEFAULT_BATCHES)
    parser.add_argument('--warmup-iters', type=int, default=1)
    parser.add_argument('--measure-iters', type=int, default=2)
    parser.add_argument('--master-port-base', type=int, default=30100)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--label', default='run')
    parser.add_argument('--remote-host', default='poke-a800-2')
    parser.add_argument('--master-addr', default='172.17.1.17')
    parser.add_argument('--timeout-sec', type=int, default=3600)
    args = parser.parse_args()

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = args.output_root.expanduser().resolve() / f'{args.label}_{timestamp}'
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = []
    port = args.master_port_base
    for layout_text in args.layouts:
        tp_size, pp_size = parse_layout(layout_text)
        if 16 % (tp_size * pp_size) != 0:
            raise ValueError(f'Layout {layout_text} does not divide 16 GPUs cleanly.')
        dp_size = 16 // (tp_size * pp_size)
        for batch_size in sorted(set(args.batches), reverse=True):
            local_root = out_dir / f'tp{tp_size}_pp{pp_size}_dp{dp_size}'
            remote_root = f'/tmp/vla_pp_prefix_mfu_sweep_{timestamp}/tp{tp_size}_pp{pp_size}_dp{dp_size}'
            cmd = [
                sys.executable,
                str(LAUNCH),
                '--model-dir',
                args.model_dir,
                '--batch-size',
                str(batch_size),
                '--tp-size',
                str(tp_size),
                '--pp-size',
                str(pp_size),
                '--warmup-iters',
                str(args.warmup_iters),
                '--measure-iters',
                str(args.measure_iters),
                '--master-port',
                str(port),
                '--local-root',
                str(local_root),
                '--remote-root',
                remote_root,
                '--timeout-sec',
                str(args.timeout_sec),
                '--remote-host',
                args.remote_host,
                '--master-addr',
                args.master_addr,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            report_path = local_root / f'batch_{batch_size:05d}' / 'report.json'
            payload = load_json(report_path)
            payload.update({
                'tp_size': tp_size,
                'pp_size': pp_size,
                'dp_size': dp_size,
                'layout': layout_text,
                'stdout': proc.stdout.strip(),
                'stderr': proc.stderr.strip(),
            })
            if not payload['success']:
                payload['failure_reason'] = infer_failure_reason(payload)
            runs.append(payload)
            port += 1

    layout_summaries = []
    for layout_text in args.layouts:
        tp_size, pp_size = parse_layout(layout_text)
        dp_size = 16 // (tp_size * pp_size)
        layout_runs = [item for item in runs if item['layout'] == layout_text]
        successful = [item['result'] for item in layout_runs if item['success']]
        best = None
        if successful:
            best = max(successful, key=lambda x: x['estimated_mfu'])
        layout_summaries.append({
            'layout': layout_text,
            'tp_size': tp_size,
            'pp_size': pp_size,
            'dp_size': dp_size,
            'best': best,
        })

    all_successful = [item['result'] for item in runs if item['success']]
    best_overall = None
    if all_successful:
        best_overall = max(all_successful, key=lambda x: x['estimated_mfu'])

    report = {
        'date': datetime.now().strftime('%Y-%m-%d'),
        'model_dir': args.model_dir,
        'layouts': args.layouts,
        'batches': sorted(set(args.batches)),
        'warmup_iters': args.warmup_iters,
        'measure_iters': args.measure_iters,
        'runs': runs,
        'layout_summaries': layout_summaries,
        'best_overall': best_overall,
    }
    (out_dir / 'report.json').write_text(json.dumps(report, indent=2))
    (out_dir / 'report.md').write_text(render_markdown(report))
    print(json.dumps({
        'output_dir': str(out_dir),
        'report_json': str(out_dir / 'report.json'),
        'report_md': str(out_dir / 'report.md'),
        'best_overall': best_overall,
    }, indent=2))


if __name__ == '__main__':
    main()
