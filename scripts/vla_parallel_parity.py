#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = Path('/mnt/starvla_workspace/checkpoints/Qwen3-VL-4B-Instruct')
DEFAULT_OUTPUT_ROOT = REPO_ROOT / 'artifacts' / 'qwen3_vla_parallel_parity'
_VENV_TORCHRUN = REPO_ROOT / '.venv' / 'bin' / 'torchrun'
DEFAULT_TORCHRUN = (_VENV_TORCHRUN if _VENV_TORCHRUN.exists() else
                    Path(shutil.which('torchrun') or 'torchrun'))
SMOKE_SCRIPT = REPO_ROOT / 'scripts' / 'vla_pp_smoke.py'


def _parse_layout(value: str) -> Tuple[int, int]:
    try:
        tp_size, pp_size = value.lower().split('x', 1)
        tp_size, pp_size = int(tp_size), int(pp_size)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f'Invalid layout `{value}`. Expected the form `TPxPP`, for example `2x2`.') from exc
    if tp_size < 1 or pp_size < 1:
        raise argparse.ArgumentTypeError(f'Invalid layout `{value}`. TP and PP must be >= 1.')
    return tp_size, pp_size


def _tensor_stats(diff: torch.Tensor, ref: torch.Tensor) -> dict:
    diff = diff.float().reshape(-1)
    ref = ref.float().reshape(-1).abs()
    rel = diff / torch.clamp(ref, min=1e-8)
    stats = {
        'mean_abs': float(diff.mean().item()),
        'p95_abs': float(diff.quantile(0.95).item()),
        'p99_abs': float(diff.quantile(0.99).item()),
        'max_abs': float(diff.max().item()),
        'raw_max_rel': float(rel.max().item()),
    }
    for thr in (1e-3, 1e-2, 1e-1, 1.0):
        mask = ref >= thr
        stats[f'max_rel_ref_ge_{thr}'] = float(rel[mask].max().item()) if mask.any() else None
    return stats


def _run_subprocess(cmd: List[str]) -> None:
    print('Running:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=os.environ.copy())


def _resolve_save_dir(args) -> Path:
    if args.save_dir is not None:
        return args.save_dir.expanduser().resolve()
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return args.output_root.expanduser().resolve() / f'{args.label}_{timestamp}'


def _layout_name(tp_size: int, pp_size: int) -> str:
    return f'tp{tp_size}_pp{pp_size}'


def _run_layout(args, save_dir: Path, noise_path: Path, layout: Tuple[int, int], idx: int) -> dict:
    tp_size, pp_size = layout
    layout_name = _layout_name(tp_size, pp_size)
    actions_path = save_dir / f'{layout_name}_actions.pt'
    summary_path = save_dir / f'{layout_name}_summary.json'
    cmd = [
        str(args.torchrun_bin.expanduser()),
        '--standalone',
        '--nproc-per-node',
        str(tp_size * pp_size),
        '--master_port',
        str(args.master_port + idx),
        str(SMOKE_SCRIPT),
        '--model-dir',
        str(args.model_dir.expanduser().resolve()),
        '--tp-size',
        str(tp_size),
        '--pp-size',
        str(pp_size),
        '--torch-dtype',
        args.torch_dtype,
        '--image-size',
        str(args.image_size),
        '--prompt',
        args.prompt,
        '--num-inference-steps',
        str(args.num_inference_steps),
        '--seed',
        str(args.seed),
        '--save-actions-path',
        str(actions_path),
        '--save-summary-path',
        str(summary_path),
    ]
    if idx == 0:
        cmd += ['--save-noise-path', str(noise_path)]
    else:
        cmd += ['--load-noise-path', str(noise_path)]
    _run_subprocess(cmd)
    actions = torch.load(actions_path, map_location='cpu', weights_only=False).float()
    summary = json.loads(summary_path.read_text())
    return {
        'layout': layout_name,
        'tp_size': tp_size,
        'pp_size': pp_size,
        'actions_path': str(actions_path),
        'summary_path': str(summary_path),
        'actions': actions,
        'summary': summary,
    }


def _compare_layouts(results: List[dict], max_abs_threshold: float) -> dict:
    baseline = results[0]
    comparisons = []
    all_pass = True
    for result in results[1:]:
        abs_diff = (result['actions'] - baseline['actions']).abs()
        stats = _tensor_stats(abs_diff, baseline['actions'])
        passed = stats['max_abs'] <= max_abs_threshold
        all_pass = all_pass and passed
        comparisons.append({
            'baseline': baseline['layout'],
            'candidate': result['layout'],
            'shape': list(result['actions'].shape),
            'stats': stats,
            'pass': passed,
        })
    return {
        'baseline': baseline['layout'],
        'comparisons': comparisons,
        'all_pass': all_pass,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Run VLA Megatron parity checks across TP/PP layouts.')
    parser.add_argument('--model-dir', type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--save-dir', type=Path, default=None)
    parser.add_argument('--label', default='qwen3_vla_parallel')
    parser.add_argument('--layouts', nargs='+', type=_parse_layout, default=[(1, 1), (2, 1), (1, 2), (2, 2)])
    parser.add_argument('--torch-dtype', choices=['bfloat16', 'float32'], default='bfloat16')
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--prompt', default='pick up the blue block')
    parser.add_argument('--num-inference-steps', type=int, default=1)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--max-abs-threshold', type=float, default=5e-4)
    parser.add_argument('--torchrun-bin', type=Path, default=DEFAULT_TORCHRUN)
    parser.add_argument('--master-port', type=int, default=29630)
    args = parser.parse_args()

    save_dir = _resolve_save_dir(args)
    save_dir.mkdir(parents=True, exist_ok=True)
    noise_path = save_dir / 'shared_noise.pt'

    results = []
    for idx, layout in enumerate(args.layouts):
        results.append(_run_layout(args, save_dir, noise_path, layout, idx))

    comparison = _compare_layouts(results, args.max_abs_threshold)
    report = {
        'model_dir': str(args.model_dir.expanduser().resolve()),
        'save_dir': str(save_dir),
        'label': args.label,
        'seed': args.seed,
        'prompt': args.prompt,
        'torch_dtype': args.torch_dtype,
        'num_inference_steps': args.num_inference_steps,
        'max_abs_threshold': args.max_abs_threshold,
        'layouts': [{
            'layout': result['layout'],
            'tp_size': result['tp_size'],
            'pp_size': result['pp_size'],
            'actions_shape': list(result['actions'].shape),
            'summary': result['summary'],
        } for result in results],
        'comparison': comparison,
    }
    report_path = save_dir / 'report.json'
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not comparison['all_pass']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
