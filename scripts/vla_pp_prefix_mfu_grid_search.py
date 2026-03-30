#!/usr/bin/env python3
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
LAUNCH = REPO / 'scripts' / 'vla_pp_prefix_mfu_launch.py'
DEFAULT_MODEL_DIR = '/mnt/starvla_workspace/checkpoints/Qwen3-VL-32B-Instruct'
DEFAULT_OUTPUT_ROOT = REPO / 'artifacts' / 'qwen3_vla_32b_prefix_mfu_grid'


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
        '# Qwen3-VL-32B Prefix MFU Grid Search',
        '',
        f"Date: {report['date']}",
        '',
        '## Setup',
        '',
        f"- Model: `{report['model_dir']}`",
        f"- Layout: `TP={report['tp_size']}, PP={report['pp_size']}, DP={report['dp_size']}`",
        f"- Local batches: `{', '.join(str(x) for x in report['batches'])}`",
        f"- Micro batches: `{', '.join(str(x) for x in report['micro_batches'])}`",
        f"- Vision chunk sizes: `{', '.join(str(x) for x in report['vision_chunk_sizes'])}`",
        f"- Warmup / measure iters: `{report['warmup_iters']}/{report['measure_iters']}`",
        '',
        '## Best Overall',
        '',
    ]

    best = report.get('best_overall')
    if best is None:
        lines.append('- No successful runs were recorded.')
    else:
        lines.extend([
            f"- Best MFU: `{best['estimated_mfu'] * 100:.2f}%`",
            f"- Config: `local_batch={best['batch_size']}, micro_batch={best['micro_batch_size']}, vision_chunk={best['vision_chunk_size'] or 0}`",
            f"- Throughput: `{best['global_samples_per_second']:.2f}` samples/s, `{best['global_tokens_per_second']:.2f}` tokens/s",
            f"- Peak memory: `{best['peak_memory_gib']:.2f} GiB`",
            f"- Avg time: `{best['avg_time_s']:.2f}s`",
        ])

    lines.extend([
        '',
        '## Results',
        '',
        '| Local Batch | Micro Batch | Vision Chunk | Status | MFU | Samples/s | Tokens/s | Peak Mem (GiB) | Avg Time (s) | Note |',
        '| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |',
    ])
    for item in report['runs']:
        if item['success']:
            result = item['result']
            lines.append(
                f"| {item['batch_size']} | {item['micro_batch_size']} | {item['vision_chunk_size']} | pass | "
                f"{result['estimated_mfu'] * 100:.2f}% | {result['global_samples_per_second']:.2f} | "
                f"{result['global_tokens_per_second']:.2f} | {result['peak_memory_gib']:.2f} | "
                f"{result['avg_time_s']:.2f} |  |")
        else:
            note = item.get('failure_reason', '').replace('|', '/')
            lines.append(
                f"| {item['batch_size']} | {item['micro_batch_size']} | {item['vision_chunk_size']} | fail | - | - | - | - | - | {note} |")
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', default=DEFAULT_MODEL_DIR)
    parser.add_argument('--tp-size', type=int, default=1)
    parser.add_argument('--pp-size', type=int, default=8)
    parser.add_argument('--batches', nargs='+', type=int, required=True)
    parser.add_argument('--micro-batches', nargs='+', type=int, required=True)
    parser.add_argument('--vision-chunk-sizes', nargs='+', type=int, default=[0])
    parser.add_argument('--warmup-iters', type=int, default=1)
    parser.add_argument('--measure-iters', type=int, default=3)
    parser.add_argument('--master-port-base', type=int, default=30400)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--label', default='run')
    parser.add_argument('--remote-host', default='poke-a800-2')
    parser.add_argument('--master-addr', default='172.17.1.17')
    parser.add_argument('--timeout-sec', type=int, default=5400)
    args = parser.parse_args()

    if 16 % (args.tp_size * args.pp_size) != 0:
        raise ValueError(f'TP={args.tp_size}, PP={args.pp_size} does not divide 16 GPUs cleanly.')
    dp_size = 16 // (args.tp_size * args.pp_size)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = args.output_root.expanduser().resolve() / f'{args.label}_{timestamp}'
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = []
    port = args.master_port_base
    for batch_size in args.batches:
        for micro_batch_size in args.micro_batches:
            if micro_batch_size > batch_size or batch_size % micro_batch_size != 0:
                continue
            for vision_chunk_size in args.vision_chunk_sizes:
                combo_name = f'lb{batch_size:05d}_mb{micro_batch_size:05d}_vc{vision_chunk_size:02d}'
                local_root = out_dir / combo_name
                remote_root = f'/tmp/vla_pp_prefix_mfu_grid_{timestamp}/{combo_name}'
                cmd = [
                    sys.executable,
                    str(LAUNCH),
                    '--model-dir',
                    args.model_dir,
                    '--batch-size',
                    str(batch_size),
                    '--micro-batch-size',
                    str(micro_batch_size),
                    '--vision-chunk-size',
                    str(vision_chunk_size),
                    '--tp-size',
                    str(args.tp_size),
                    '--pp-size',
                    str(args.pp_size),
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
                    'tp_size': args.tp_size,
                    'pp_size': args.pp_size,
                    'dp_size': dp_size,
                    'batch_size': batch_size,
                    'micro_batch_size': micro_batch_size,
                    'vision_chunk_size': vision_chunk_size,
                    'stdout': proc.stdout.strip(),
                    'stderr': proc.stderr.strip(),
                })
                if not payload['success']:
                    payload['failure_reason'] = infer_failure_reason(payload)
                runs.append(payload)
                port += 1

    successful = [item['result'] for item in runs if item['success']]
    best_overall = None
    if successful:
        best_overall = max(successful, key=lambda x: x['estimated_mfu'])

    report = {
        'date': datetime.now().strftime('%Y-%m-%d'),
        'model_dir': args.model_dir,
        'tp_size': args.tp_size,
        'pp_size': args.pp_size,
        'dp_size': dp_size,
        'batches': args.batches,
        'micro_batches': args.micro_batches,
        'vision_chunk_sizes': args.vision_chunk_sizes,
        'warmup_iters': args.warmup_iters,
        'measure_iters': args.measure_iters,
        'runs': runs,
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
