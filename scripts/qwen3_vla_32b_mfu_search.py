#!/usr/bin/env python3
import argparse
import copy
import json
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image
from transformers import PretrainedConfig


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = Path('/mnt/starvla_workspace/checkpoints/Qwen3-VL-32B-Instruct')
DEFAULT_OUTPUT_ROOT = REPO_ROOT / 'artifacts' / 'qwen3_vla_32b_mfu'
_VENV_PYTHON = REPO_ROOT / '.venv' / 'bin' / 'python'
DEFAULT_PYTHON = _VENV_PYTHON if _VENV_PYTHON.exists() else Path(sys.executable).resolve()
_VENV_TORCHRUN = REPO_ROOT / '.venv' / 'bin' / 'torchrun'
DEFAULT_TORCHRUN = (_VENV_TORCHRUN if _VENV_TORCHRUN.exists() else
                    (DEFAULT_PYTHON.parent / 'torchrun'
                     if (DEFAULT_PYTHON.parent / 'torchrun').exists() else Path(shutil.which('torchrun') or 'torchrun')))

DEVICE_TFLOPS_MAP = {
    'GB200': 2.5e15,
    'B200': 2.25e15,
    'MI300X': 1336e12,
    'H100': 312e12,
    'H800': 312e12,
    'H200': 989e12,
    'A100': 312e12,
    'A800': 312e12,
    'L40S': 362.05e12,
    'L40': 181.05e12,
    'A40': 149.7e12,
    'L20': 119.5e12,
    'H20': 148e12,
    '910B': 354e12,
    'Ascend910': 354e12,
    'RTX 3070 Ti': 21.75e12,
}


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def _resolve_torch_dtype(dtype: str) -> torch.dtype:
    return {'bfloat16': torch.bfloat16, 'float32': torch.float32}[dtype]


def _build_qwen_prompt(processor, num_images: int, prompt: str) -> str:
    image_token = getattr(processor, 'image_token', '<|image_pad|>')
    vision_start_token = getattr(processor, 'vision_start_token', '<|vision_start|>')
    vision_end_token = getattr(processor, 'vision_end_token', '<|vision_end|>')
    return '\n'.join([f'{vision_start_token}{image_token}{vision_end_token}' for _ in range(num_images)] + [prompt])


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _resolve_save_dir(args) -> Path:
    if args.save_dir is not None:
        return args.save_dir.expanduser().resolve()
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return args.output_root.expanduser().resolve() / f'{args.label}_{timestamp}'


def _resolve_peak_flops_per_gpu(device_name: str, explicit_tflops: float | None) -> float:
    if explicit_tflops is not None:
        return explicit_tflops * 1e12
    for key, value in DEVICE_TFLOPS_MAP.items():
        if key in device_name:
            return value
    raise ValueError(f'No TFLOPS mapping for device: {device_name}. Pass --device-tflops explicitly.')


def _estimate_dense_decoder_prefix_flops_per_iter(config_dict: dict, batch_size: int, seq_len: int) -> float:
    text_config = copy.deepcopy(config_dict['text_config'])
    hidden_size = text_config['hidden_size']
    intermediate_size = text_config['intermediate_size']
    num_layers = text_config['num_hidden_layers']
    num_heads = text_config['num_attention_heads']
    num_key_value_heads = text_config.get('num_key_value_heads') or num_heads
    head_dim = text_config.get('head_dim', hidden_size // num_heads)

    q_dim = num_heads * head_dim
    kv_dim = num_key_value_heads * head_dim
    tokens = batch_size * seq_len

    q_proj = 2 * tokens * hidden_size * q_dim
    k_proj = 2 * tokens * hidden_size * kv_dim
    v_proj = 2 * tokens * hidden_size * kv_dim
    o_proj = 2 * tokens * q_dim * hidden_size
    attn_scores = 2 * batch_size * num_heads * seq_len * seq_len * head_dim
    attn_weighted = 2 * batch_size * num_heads * seq_len * seq_len * head_dim
    gate_proj = 2 * tokens * hidden_size * intermediate_size
    up_proj = 2 * tokens * hidden_size * intermediate_size
    down_proj = 2 * tokens * intermediate_size * hidden_size

    per_layer = q_proj + k_proj + v_proj + o_proj + attn_scores + attn_weighted + gate_proj + up_proj + down_proj
    return float(num_layers * per_layer)


def _build_batch(processor, batch_size: int, image_size: int, prompt: str, model_dtype: torch.dtype, device):
    images = [Image.new('RGB', (image_size, image_size), color=(i * 30, i * 20, i * 10)) for i in range(3)]
    inputs = processor(
        images=images,
        text=[_build_qwen_prompt(processor, len(images), prompt)],
        return_tensors='pt',
    )

    input_ids = inputs['input_ids'].repeat(batch_size, 1).to(device=device, dtype=torch.long)
    attention_mask = inputs['attention_mask'].repeat(batch_size, 1).to(device=device, dtype=torch.bool)
    pixel_values = inputs['pixel_values'].repeat(batch_size, *([1] * (inputs['pixel_values'].ndim - 1))).to(
        device=device, dtype=model_dtype)
    image_grid_thw = inputs['image_grid_thw'].repeat(batch_size, 1).to(device=device, dtype=torch.long)
    token_type_ids = inputs.get('mm_token_type_ids')
    if token_type_ids is not None:
        token_type_ids = token_type_ids.repeat(batch_size, 1).to(device=device, dtype=torch.long)

    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'pixel_values': pixel_values,
        'image_grid_thw': image_grid_thw,
        'token_type_ids': token_type_ids,
    }


def _measure_prefix_forward(args) -> dict:
    from swift.megatron.arguments import MegatronArguments
    from swift.megatron.model import get_mcore_model
    from swift.model import get_processor
    from swift.model.models.vla import VLAConfig

    model_dir = str(args.model_dir.expanduser().resolve())
    config_dict = PretrainedConfig.get_config_dict(model_dir)[0]
    hf_config = VLAConfig.from_base_model_config_dict(copy.deepcopy(config_dict), base_model_name_or_path=model_dir)

    _set_seed(args.seed)
    mg_dtype = _resolve_torch_dtype(args.torch_dtype)
    mg_args = MegatronArguments(
        model=model_dir,
        model_type='vla',
        torch_dtype=mg_dtype,
        attention_backend='local',
        padding_free=False,
        use_cpu_initialization=False,
        no_save_optim=True,
        no_save_rng=True,
        no_load_optim=True,
        no_load_rng=True,
        finetune=True,
        micro_batch_size=args.batch_size,
        global_batch_size=args.batch_size,
        tensor_model_parallel_size=args.tp_size,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        sequence_parallel=False,
    )
    mg_model = get_mcore_model(mg_args, hf_config)[0]
    mg_model.eval()
    mg_model.hf_config.vlm_attention_mode = args.vlm_attention_mode

    bridge = mg_args.megatron_model_meta.bridge_cls(mg_args)
    bridge.config = mg_model.config
    bridge._disable_tqdm = True
    bridge.load_weights([mg_model], model_dir)

    processor = get_processor(model_dir, model_type='vla')
    device = torch.device(f'cuda:{mg_args.local_rank}') if torch.cuda.is_available() else torch.device('cpu')
    batch = _build_batch(processor, args.batch_size, args.image_size, args.prompt, mg_dtype, device)
    seq_len = batch['input_ids'].shape[1]

    torch.distributed.barrier()
    for _ in range(args.warmup_iters):
        with torch.no_grad():
            position_ids, _ = mg_model._compute_qwen_position_ids(
                batch['input_ids'],
                batch['image_grid_thw'],
                batch['attention_mask'],
                batch['token_type_ids'],
            )
            prefix_embs, extra = mg_model._embed_prefix(
                batch['input_ids'],
                position_ids,
                batch['pixel_values'],
                batch['image_grid_thw'],
            )
            prefix_attention_mask = mg_model._build_prefix_attention_mask(batch['input_ids'].shape[1], device)
            _ = mg_model._run_decoder(
                mg_model.language_model,
                input_ids=batch['input_ids'],
                position_ids=position_ids,
                attention_mask=prefix_attention_mask,
                decoder_input=prefix_embs,
                inference_context=None,
                extra_block_kwargs=extra,
            )
        torch.cuda.synchronize(device)
        torch.distributed.barrier()

    timings = []
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(args.measure_iters):
        torch.distributed.barrier()
        start = time.perf_counter()
        with torch.no_grad():
            position_ids, _ = mg_model._compute_qwen_position_ids(
                batch['input_ids'],
                batch['image_grid_thw'],
                batch['attention_mask'],
                batch['token_type_ids'],
            )
            prefix_embs, extra = mg_model._embed_prefix(
                batch['input_ids'],
                position_ids,
                batch['pixel_values'],
                batch['image_grid_thw'],
            )
            prefix_attention_mask = mg_model._build_prefix_attention_mask(batch['input_ids'].shape[1], device)
            outputs = mg_model._run_decoder(
                mg_model.language_model,
                input_ids=batch['input_ids'],
                position_ids=position_ids,
                attention_mask=prefix_attention_mask,
                decoder_input=prefix_embs,
                inference_context=None,
                extra_block_kwargs=extra,
            )
        torch.cuda.synchronize(device)
        torch.distributed.barrier()
        end = time.perf_counter()
        timings.append(end - start)

    memory_gib = torch.tensor(torch.cuda.max_memory_reserved(device) / 1024**3, device=device, dtype=torch.float64)
    torch.distributed.all_reduce(memory_gib, op=torch.distributed.ReduceOp.MAX)

    device_name = torch.cuda.get_device_name(device)
    peak_flops_per_gpu = _resolve_peak_flops_per_gpu(device_name, args.device_tflops)
    flops_per_iter = _estimate_dense_decoder_prefix_flops_per_iter(config_dict, args.batch_size, seq_len)
    avg_time = sum(timings) / len(timings)
    world_size = torch.distributed.get_world_size()
    mfu = flops_per_iter / (avg_time * world_size * peak_flops_per_gpu)
    samples_per_second = args.batch_size / avg_time
    tokens_per_second = (args.batch_size * seq_len) / avg_time

    result = {
        'mode': 'prefix_forward',
        'model_dir': model_dir,
        'batch_size': args.batch_size,
        'seq_len': seq_len,
        'tp_size': args.tp_size,
        'torch_dtype': args.torch_dtype,
        'vlm_attention_mode': args.vlm_attention_mode,
        'warmup_iters': args.warmup_iters,
        'measure_iters': args.measure_iters,
        'timings_s': timings,
        'avg_time_s': avg_time,
        'samples_per_second': samples_per_second,
        'tokens_per_second': tokens_per_second,
        'peak_memory_gib': float(memory_gib.item()),
        'device_name': device_name,
        'peak_flops_per_gpu': peak_flops_per_gpu,
        'estimated_flops_per_iter': flops_per_iter,
        'estimated_mfu': mfu,
        'output_shape': list(outputs.shape),
    }

    if torch.distributed.get_rank() == 0:
        _save_json(args.result_file, result)
        print(json.dumps(result, indent=2))
    torch.distributed.barrier()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    return result


def _run_subprocess(cmd, env=None) -> subprocess.CompletedProcess:
    print('Running:', ' '.join(cmd), flush=True)
    return subprocess.run(cmd, check=False, env=env, capture_output=True, text=True)


def _run_worker(args, batch_size: int) -> dict:
    worker_dir = args.save_dir / f'batch_{batch_size:03d}'
    worker_dir.mkdir(parents=True, exist_ok=True)
    result_file = worker_dir / 'result.json'
    common = [
        '--stage',
        'worker',
        '--model-dir',
        str(args.model_dir.expanduser().resolve()),
        '--batch-size',
        str(batch_size),
        '--tp-size',
        str(args.tp_size),
        '--torch-dtype',
        args.torch_dtype,
        '--prompt',
        args.prompt,
        '--image-size',
        str(args.image_size),
        '--seed',
        str(args.seed),
        '--warmup-iters',
        str(args.warmup_iters),
        '--measure-iters',
        str(args.measure_iters),
        '--vlm-attention-mode',
        args.vlm_attention_mode,
        '--result-file',
        str(result_file),
    ]
    if args.device_tflops is not None:
        common += ['--device-tflops', str(args.device_tflops)]
    cmd = [
        str(args.torchrun_bin.expanduser()),
        '--nproc_per_node',
        str(args.tp_size),
        '--master_port',
        str(args.master_port),
        str(Path(__file__).resolve()),
        *common,
    ]
    res = _run_subprocess(cmd, env=os.environ.copy())
    if res.returncode != 0:
        failure = {
            'batch_size': batch_size,
            'success': False,
            'returncode': res.returncode,
            'stdout_tail': res.stdout[-4000:],
            'stderr_tail': res.stderr[-4000:],
        }
        _save_json(worker_dir / 'failure.json', failure)
        return failure
    result = _load_json(result_file)
    result['success'] = True
    return result


def _search(args) -> dict:
    args.save_dir = _resolve_save_dir(args)
    args.save_dir.mkdir(parents=True, exist_ok=True)

    tried: dict[int, dict] = {}
    batch_size = args.min_batch_size
    last_success = None
    first_failure = None

    while batch_size <= args.max_batch_size:
        result = _run_worker(args, batch_size)
        tried[batch_size] = result
        if result.get('success'):
            last_success = batch_size
            batch_size *= 2
        else:
            first_failure = batch_size
            break

    if last_success is None:
        summary = {
            'model_dir': str(args.model_dir.expanduser().resolve()),
            'mode': 'prefix_forward',
            'search': 'binary',
            'min_batch_size': args.min_batch_size,
            'max_batch_size': args.max_batch_size,
            'best_batch_size': None,
            'best_result': None,
            'results': [tried[key] for key in sorted(tried)],
            'all_successful_batch_sizes': [],
        }
        _save_json(args.save_dir / 'summary.json', summary)
        print(json.dumps(summary, indent=2))
        raise SystemExit(1)

    if first_failure is None:
        low = last_success
        high = args.max_batch_size + 1
    else:
        low = last_success
        high = first_failure

    while low + 1 < high:
        mid = (low + high) // 2
        if mid in tried:
            result = tried[mid]
        else:
            result = _run_worker(args, mid)
            tried[mid] = result
        if result.get('success'):
            low = mid
        else:
            high = mid

    successful = [result for _, result in sorted(tried.items()) if result.get('success')]
    successful.sort(key=lambda item: item['estimated_mfu'], reverse=True)
    best = successful[0]

    summary = {
        'model_dir': str(args.model_dir.expanduser().resolve()),
        'mode': 'prefix_forward',
        'search': 'binary',
        'min_batch_size': args.min_batch_size,
        'max_batch_size': args.max_batch_size,
        'largest_stable_batch_size': low,
        'best_batch_size': best['batch_size'],
        'best_result': best,
        'results': [tried[key] for key in sorted(tried)],
        'all_successful_batch_sizes': [
            item['batch_size'] for item in sorted(tried.values(), key=lambda x: x['batch_size']) if item.get('success')
        ],
    }
    _save_json(args.save_dir / 'summary.json', summary)
    print(json.dumps(summary, indent=2))
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Search batch size for 32B Qwen3-VL VLA Megatron prefix MFU.')
    parser.add_argument('--stage', choices=['search', 'worker'], default='search')
    parser.add_argument('--model-dir', type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--save-dir', type=Path, default=None)
    parser.add_argument('--label', default='qwen3_vla_32b_prefix_mfu')
    parser.add_argument('--torchrun-bin', type=Path, default=DEFAULT_TORCHRUN)
    parser.add_argument('--python-bin', type=Path, default=DEFAULT_PYTHON)
    parser.add_argument('--master-port', type=int, default=29638)
    parser.add_argument('--tp-size', type=int, default=8)
    parser.add_argument('--torch-dtype', choices=['bfloat16', 'float32'], default='bfloat16')
    parser.add_argument('--prompt', default='pick up the blue block')
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--warmup-iters', type=int, default=2)
    parser.add_argument('--measure-iters', type=int, default=5)
    parser.add_argument('--vlm-attention-mode', choices=['bidirectional', 'causal'], default='bidirectional')
    parser.add_argument('--min-batch-size', type=int, default=1)
    parser.add_argument('--max-batch-size', type=int, default=32)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--device-tflops', type=float, default=None)
    parser.add_argument('--result-file', type=Path, default=None)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.stage == 'search':
        _search(args)
        return
    if args.result_file is None:
        raise ValueError('--result-file is required for worker stage.')
    if args.batch_size is None:
        raise ValueError('--batch-size is required for worker stage.')
    _measure_prefix_forward(args)


if __name__ == '__main__':
    main()
