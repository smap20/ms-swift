#!/usr/bin/env python3
import argparse
import ctypes
import itertools
import json
import os
import random
import sysconfig
import time
from importlib import metadata
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image
from transformers import AutoConfig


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


def _venv_nvidia_lib_dirs() -> list[Path]:
    nvidia_root = Path(sysconfig.get_paths()['purelib']) / 'nvidia'
    if not nvidia_root.is_dir():
        return []
    return sorted(path for path in nvidia_root.glob('*/lib') if path.is_dir())


def _prime_venv_cuda_runtime() -> None:
    lib_dirs = _venv_nvidia_lib_dirs()
    if lib_dirs:
        prefix = ':'.join(str(path) for path in lib_dirs)
        current = os.environ.get('LD_LIBRARY_PATH')
        os.environ['LD_LIBRARY_PATH'] = f'{prefix}:{current}' if current else prefix

    cudnn_dir = Path(sysconfig.get_paths()['purelib']) / 'nvidia' / 'cudnn' / 'lib'
    if not cudnn_dir.is_dir():
        return
    for name in (
            'libcudnn.so.9',
            'libcudnn_graph.so.9',
            'libcudnn_heuristic.so.9',
            'libcudnn_engines_precompiled.so.9',
            'libcudnn_engines_runtime_compiled.so.9',
            'libcudnn_ops.so.9',
            'libcudnn_cnn.so.9',
            'libcudnn_adv.so.9',
    ):
        lib_path = cudnn_dir / name
        if lib_path.exists():
            ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)


def _configure_te_backend_env(attention_backend: str) -> None:
    backend_to_env = {
        'local': ('0', '0', '0'),
        'flash': ('1', '0', '0'),
        'fused': ('0', '1', '0'),
        'unfused': ('0', '0', '1'),
        'auto': ('1', '1', '1'),
    }
    flash, fused, unfused = backend_to_env[attention_backend]
    os.environ['NVTE_FLASH_ATTN'] = flash
    os.environ['NVTE_FUSED_ATTN'] = fused
    os.environ['NVTE_UNFUSED_ATTN'] = unfused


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


def _resolve_peak_flops_per_gpu(device_name: str, explicit_tflops: float | None) -> float:
    if explicit_tflops is not None:
        return explicit_tflops * 1e12
    for key, value in DEVICE_TFLOPS_MAP.items():
        if key in device_name:
            return value
    raise ValueError(f'No TFLOPS mapping for device: {device_name}. Pass --device-tflops explicitly.')


def _estimate_dense_decoder_prefix_flops_per_iter(config_dict: dict, global_batch_size: int, seq_len: int) -> float:
    text_config = config_dict['text_config']
    hidden_size = text_config['hidden_size']
    intermediate_size = text_config['intermediate_size']
    num_layers = text_config['num_hidden_layers']
    num_heads = text_config['num_attention_heads']
    num_key_value_heads = text_config.get('num_key_value_heads') or num_heads
    head_dim = text_config.get('head_dim', hidden_size // num_heads)

    q_dim = num_heads * head_dim
    kv_dim = num_key_value_heads * head_dim
    tokens = global_batch_size * seq_len

    q_proj = 2 * tokens * hidden_size * q_dim
    k_proj = 2 * tokens * hidden_size * kv_dim
    v_proj = 2 * tokens * hidden_size * kv_dim
    o_proj = 2 * tokens * q_dim * hidden_size
    attn_scores = 2 * global_batch_size * num_heads * seq_len * seq_len * head_dim
    attn_weighted = 2 * global_batch_size * num_heads * seq_len * seq_len * head_dim
    gate_proj = 2 * tokens * hidden_size * intermediate_size
    up_proj = 2 * tokens * hidden_size * intermediate_size
    down_proj = 2 * tokens * intermediate_size * hidden_size

    per_layer = q_proj + k_proj + v_proj + o_proj + attn_scores + attn_weighted + gate_proj + up_proj + down_proj
    return float(num_layers * per_layer)


def _module_name(module) -> str | None:
    if module is None:
        return None
    return f'{module.__class__.__module__}.{module.__class__.__name__}'


def _first_decoder_layer(model):
    decoder = getattr(model, 'decoder', None)
    layers = getattr(decoder, 'layers', None)
    if layers is None or len(layers) == 0:
        return None
    return layers[0]


def _collect_backend_info(model) -> dict:
    info = {
        'attention_backend': model.config.attention_backend.name,
        'normalization': model.config.normalization,
        'transformer_engine_version': None,
    }
    try:
        info['transformer_engine_version'] = metadata.version('transformer-engine')
    except metadata.PackageNotFoundError:
        pass

    layer = _first_decoder_layer(model.language_model)
    if layer is not None:
        self_attention = getattr(layer, 'self_attention', None)
        info['input_norm_cls'] = _module_name(getattr(layer, 'input_layernorm', None))
        info['pre_mlp_norm_cls'] = _module_name(getattr(layer, 'pre_mlp_layernorm', None))
        info['self_attention_cls'] = _module_name(self_attention)
        info['core_attention_cls'] = _module_name(getattr(self_attention, 'core_attention', None))
    return info


def _dist_barrier(local_rank: int) -> None:
    if not dist.is_initialized():
        return
    if torch.cuda.is_available():
        dist.barrier(device_ids=[local_rank])
    else:
        dist.barrier()


def _build_qwen_prompt(processor, num_images: int, text: str) -> str:
    image_slots = [
        f'{processor.vision_start_token}{processor.image_token}{processor.vision_end_token}' for _ in range(num_images)
    ]
    return '\n'.join(image_slots + [text])


def _prepare_single_example(processor, image_size: int, target_seq_len: int, num_images: int) -> dict:
    images = [Image.new('RGB', (image_size, image_size), color=(64 + i * 16, 96 + i * 16, 128 + i * 16))
              for i in range(num_images)]
    text_unit = 'Describe the image in precise detail including objects, layout, color, texture, and spatial relations. '

    def make_inputs(repeats: int):
        prompt = _build_qwen_prompt(processor, num_images, text_unit * repeats)
        return processor(images=images, text=[prompt], return_tensors='pt')

    hi = 1
    inputs = make_inputs(hi)
    while inputs['input_ids'].shape[1] < target_seq_len:
        hi *= 2
        inputs = make_inputs(hi)
    lo = max(1, hi // 2)
    best = inputs
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = make_inputs(mid)
        if candidate['input_ids'].shape[1] < target_seq_len:
            lo = mid + 1
        else:
            best = candidate
            hi = mid - 1
    return best


def _build_repeated_batch(single: dict, batch_size: int, model_dtype: torch.dtype, device: torch.device) -> dict:
    batch = {
        'input_ids': single['input_ids'].repeat(batch_size, 1).to(device=device, dtype=torch.long),
        'attention_mask': single['attention_mask'].repeat(batch_size, 1).to(device=device, dtype=torch.long),
        'mm_token_type_ids': single['mm_token_type_ids'].repeat(batch_size, 1).to(device=device, dtype=torch.long),
        'pixel_values': single['pixel_values'].repeat(batch_size, *([1] * (single['pixel_values'].ndim - 1))).to(
            device=device, dtype=model_dtype),
        'image_grid_thw': single['image_grid_thw'].repeat(batch_size, 1).to(device=device, dtype=torch.long),
    }
    return batch


def _get_vision_position_ids(
    start_position: int,
    grid_thw: torch.Tensor,
    temp_merge_size: int = 1,
    spatial_merge_size: int = 1,
    time_interval: int = 1,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    llm_grid_t = grid_thw[0].item() // temp_merge_size
    llm_grid_h = grid_thw[1].item() // spatial_merge_size
    llm_grid_w = grid_thw[2].item() // spatial_merge_size

    image_seq_length = llm_grid_h * llm_grid_w * llm_grid_t
    position_width = torch.arange(start_position, start_position + llm_grid_w, device=device).repeat(
        llm_grid_h * llm_grid_t)
    position_height = torch.arange(start_position, start_position + llm_grid_h, device=device).repeat_interleave(
        llm_grid_w * llm_grid_t)
    position_temporal = torch.full((image_seq_length,), start_position, device=device, dtype=torch.long)
    position_temporal = position_temporal * time_interval
    return torch.stack([position_temporal, position_height, position_width], dim=0)


def _get_rope_index(config, input_ids, mm_token_type_ids, image_grid_thw=None, video_grid_thw=None, attention_mask=None):
    spatial_merge_size = config.vision_config.spatial_merge_size
    mrope_position_deltas = []
    position_ids = torch.zeros(3, input_ids.shape[0], input_ids.shape[1], dtype=input_ids.dtype, device=input_ids.device)
    grid_iters = {
        1: iter(image_grid_thw) if image_grid_thw is not None else None,
        2: iter(video_grid_thw) if video_grid_thw is not None else None,
    }

    for batch_idx, current_input_ids in enumerate(input_ids):
        input_token_type = mm_token_type_ids[batch_idx]
        if attention_mask is not None:
            keep = attention_mask[batch_idx].bool()
            current_input_ids = current_input_ids[keep]
            input_token_type = input_token_type[keep]

        input_type_group = []
        for key, group in itertools.groupby(enumerate(input_token_type.tolist()), lambda x: x[1]):
            group = list(group)
            start_index = group[0][0]
            end_index = group[-1][0] + 1
            input_type_group.append((key, start_index, end_index))

        current_pos = 0
        llm_pos_ids_list = []
        for modality_type, start_idx, end_idx in input_type_group:
            if modality_type == 0:
                text_len = end_idx - start_idx
                llm_pos_ids_list.append(
                    torch.arange(text_len, device=input_ids.device).view(1, -1).expand(3, -1) + current_pos)
                current_pos += text_len
            else:
                grid_thw = next(grid_iters[modality_type])
                vision_position_ids = _get_vision_position_ids(
                    current_pos, grid_thw, 1, spatial_merge_size, device=input_ids.device)
                llm_pos_ids_list.append(vision_position_ids)
                current_pos += max(grid_thw[1], grid_thw[2]) // spatial_merge_size

        llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
        if attention_mask is not None:
            position_ids[:, batch_idx, attention_mask[batch_idx].bool()] = llm_positions.to(position_ids.device)
        else:
            position_ids[:, batch_idx] = llm_positions.to(position_ids.device)
        mrope_position_deltas.append(llm_positions.max() + 1 - len(current_input_ids))

    mrope_position_deltas = torch.tensor(mrope_position_deltas, device=input_ids.device).unsqueeze(1)
    return position_ids, mrope_position_deltas


def _run_prefix_once(model, input_ids, position_ids, pixel_values, image_grid_thw, mm_token_type_ids):
    extra = {
        'input_ids': input_ids,
        'pixel_values': pixel_values,
        'image_grid_thw': image_grid_thw,
        'mm_token_type_ids': mm_token_type_ids,
    }
    with model._patch_word_embeddings(extra):
        decoder_input = model.language_model.embedding(input_ids=input_ids, position_ids=position_ids)
    decoder_input, rotary_pos_emb, rotary_pos_cos, rotary_pos_sin, sequence_len_offset = model.language_model._preprocess(
        input_ids=input_ids,
        position_ids=position_ids,
        decoder_input=decoder_input,
        inference_context=None,
        packed_seq_params=None,
    )
    return model.language_model.decoder(
        hidden_states=decoder_input,
        attention_mask=None,
        inference_context=None,
        rotary_pos_emb=rotary_pos_emb,
        rotary_pos_cos=rotary_pos_cos,
        rotary_pos_sin=rotary_pos_sin,
        packed_seq_params=None,
        sequence_len_offset=sequence_len_offset,
        visual_pos_masks=extra.get('visual_pos_masks'),
        deepstack_visual_embeds=extra.get('deepstack_visual_embeds'),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', type=Path, default=Path('/mnt/starvla_workspace/checkpoints/Qwen3-VL-4B-Instruct'))
    parser.add_argument('--torch-dtype', choices=['bfloat16', 'float32'], default='bfloat16')
    parser.add_argument('--batch-size', type=int, required=True)
    parser.add_argument('--target-seq-len', type=int, default=2048)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--num-images', type=int, default=1)
    parser.add_argument('--tp-size', type=int, default=1)
    parser.add_argument('--pp-size', type=int, default=1)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--warmup-iters', type=int, default=1)
    parser.add_argument('--measure-iters', type=int, default=2)
    parser.add_argument('--device-tflops', type=float, default=None)
    parser.add_argument('--attention-backend', choices=['flash', 'local', 'unfused', 'fused', 'auto'], default='auto')
    parser.add_argument('--attn-impl', default='flash_attn')
    parser.add_argument('--result-file', type=Path, required=True)
    args = parser.parse_args()

    _prime_venv_cuda_runtime()
    _configure_te_backend_env(args.attention_backend)
    _set_seed(args.seed)

    from swift.megatron.arguments import MegatronArguments
    from swift.megatron.model import get_mcore_model
    from swift.model import get_processor

    dtype = _resolve_torch_dtype(args.torch_dtype)
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', '0')))

    model_dir = str(args.model_dir.expanduser().resolve())
    hf_config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    config_dict = hf_config.to_dict()

    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    data_parallel_size = max(1, world_size // (args.tp_size * args.pp_size))
    global_batch_size = args.batch_size * data_parallel_size

    mg_args = MegatronArguments(
        model=model_dir,
        model_type='qwen3_vl',
        torch_dtype=dtype,
        attention_backend=args.attention_backend,
        attn_impl=args.attn_impl,
        padding_free=False,
        use_cpu_initialization=False,
        no_save_optim=True,
        no_save_rng=True,
        no_load_optim=True,
        no_load_rng=True,
        finetune=True,
        micro_batch_size=args.batch_size,
        global_batch_size=global_batch_size,
        tensor_model_parallel_size=args.tp_size,
        pipeline_model_parallel_size=args.pp_size,
        context_parallel_size=1,
        sequence_parallel=False,
    )
    mg_args.vla_use_optimized_rmsnorm = True
    mg_model = get_mcore_model(mg_args, hf_config)[0]
    mg_model.eval()

    bridge = mg_args.megatron_model_meta.bridge_cls(mg_args)
    bridge.config = mg_model.config
    bridge._disable_tqdm = True
    bridge.load_weights([mg_model], model_dir)

    processor = get_processor(model_dir)
    device = torch.device(f'cuda:{mg_args.local_rank}')
    single = _prepare_single_example(processor, args.image_size, args.target_seq_len, args.num_images)
    batch = _build_repeated_batch(single, args.batch_size, dtype, device)
    seq_len = batch['input_ids'].shape[1]
    position_ids, _ = _get_rope_index(
        hf_config,
        batch['input_ids'],
        batch['mm_token_type_ids'],
        image_grid_thw=batch['image_grid_thw'],
        attention_mask=batch['attention_mask'],
    )

    _dist_barrier(mg_args.local_rank)
    for _ in range(args.warmup_iters):
        with torch.no_grad():
            _run_prefix_once(
                mg_model,
                batch['input_ids'],
                position_ids,
                batch['pixel_values'],
                batch['image_grid_thw'],
                batch['mm_token_type_ids'],
            )
        torch.cuda.synchronize(device)
        _dist_barrier(mg_args.local_rank)

    timings = []
    outputs = None
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(args.measure_iters):
        _dist_barrier(mg_args.local_rank)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.no_grad():
            outputs = _run_prefix_once(
                mg_model,
                batch['input_ids'],
                position_ids,
                batch['pixel_values'],
                batch['image_grid_thw'],
                batch['mm_token_type_ids'],
            )
        torch.cuda.synchronize(device)
        _dist_barrier(mg_args.local_rank)
        end = time.perf_counter()
        timings.append(end - start)

    memory_gib = torch.tensor(torch.cuda.max_memory_reserved(device) / 1024**3, device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(memory_gib, op=dist.ReduceOp.MAX)

    device_name = torch.cuda.get_device_name(device)
    peak_flops_per_gpu = _resolve_peak_flops_per_gpu(device_name, args.device_tflops)
    flops_per_iter = _estimate_dense_decoder_prefix_flops_per_iter(config_dict, global_batch_size, seq_len)
    avg_time = sum(timings) / len(timings)
    global_samples_per_second = global_batch_size / avg_time
    global_tokens_per_second = (global_batch_size * seq_len) / avg_time
    mfu = flops_per_iter / (avg_time * world_size * peak_flops_per_gpu)

    result = {
        'mode': 'qwen3_vl_prefix_forward',
        'model_dir': model_dir,
        'batch_size': args.batch_size,
        'global_batch_size': global_batch_size,
        'seq_len': seq_len,
        'target_seq_len': args.target_seq_len,
        'num_images': args.num_images,
        'tp_size': args.tp_size,
        'pp_size': args.pp_size,
        'dp_size': data_parallel_size,
        'torch_dtype': args.torch_dtype,
        'attention_backend': args.attention_backend,
        'attn_impl': args.attn_impl,
        'warmup_iters': args.warmup_iters,
        'measure_iters': args.measure_iters,
        'timings_s': timings,
        'avg_time_s': avg_time,
        'global_samples_per_second': global_samples_per_second,
        'global_tokens_per_second': global_tokens_per_second,
        'peak_memory_gib': float(memory_gib.item()),
        'device_name': device_name,
        'peak_flops_per_gpu': peak_flops_per_gpu,
        'estimated_flops_per_iter': flops_per_iter,
        'estimated_mfu': mfu,
        'hidden_shape': list(outputs.shape) if outputs is not None else None,
        'backend_info': _collect_backend_info(mg_model),
    }

    if not dist.is_initialized() or dist.get_rank() == 0:
        result_path = args.result_file.expanduser().resolve()
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
