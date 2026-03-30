#!/usr/bin/env python3
import argparse
import ctypes
import copy
import json
import os
import random
import time
from importlib import metadata
from pathlib import Path
import sysconfig

import torch
import torch.distributed as dist
from PIL import Image
from transformers import PretrainedConfig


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
    # Megatron validates these env vars against the selected backend during model construction.
    # Set them explicitly so inherited shell state cannot force illegal combinations.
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
    text_config = copy.deepcopy(config_dict['text_config'])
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


def _build_prompt(processor, num_images: int, prompt: str) -> str:
    image_token = getattr(processor, 'image_token', '<|image_pad|>')
    vision_start_token = getattr(processor, 'vision_start_token', '<|vision_start|>')
    vision_end_token = getattr(processor, 'vision_end_token', '<|vision_end|>')
    return '\n'.join([f'{vision_start_token}{image_token}{vision_end_token}' for _ in range(num_images)] + [prompt])


def _prepare_single_example(processor, image_size: int, prompt: str, target_seq_len: int | None):
    images = [Image.new('RGB', (image_size, image_size), color=(i * 30, i * 20, i * 10)) for i in range(3)]
    if target_seq_len is None:
        return processor(
            images=images,
            text=[_build_prompt(processor, len(images), prompt)],
            return_tensors='pt',
        )

    prompt_unit = prompt if prompt.endswith(' ') else f'{prompt} '

    def make_inputs(repeats: int):
        return processor(
            images=images,
            text=[_build_prompt(processor, len(images), prompt_unit * repeats)],
            return_tensors='pt',
        )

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


def _build_repeated_batch(processor,
                          batch_size: int,
                          image_size: int,
                          prompt: str,
                          model_dtype: torch.dtype,
                          device,
                          target_seq_len: int | None = None):
    inputs = _prepare_single_example(processor, image_size, prompt, target_seq_len)

    batch = {
        'input_ids': inputs['input_ids'].repeat(batch_size, 1).to(device=device, dtype=torch.long),
        'pixel_values': inputs['pixel_values'].repeat(batch_size, *([1] * (inputs['pixel_values'].ndim - 1))).to(
            device=device, dtype=model_dtype),
        'image_grid_thw': inputs['image_grid_thw'].repeat(batch_size, 1).to(device=device, dtype=torch.long),
    }
    token_type_ids = inputs.get('mm_token_type_ids')
    if token_type_ids is not None:
        batch['token_type_ids'] = token_type_ids.repeat(batch_size, 1).to(device=device, dtype=torch.long)
    return batch


def _log_rank(message: str) -> None:
    rank = int(os.environ.get('RANK', '-1'))
    local_rank = int(os.environ.get('LOCAL_RANK', '-1'))
    print(f'[rank{rank}/local{local_rank}] {message}', flush=True)


def _dist_barrier(local_rank: int) -> None:
    if not dist.is_initialized():
        return
    if torch.cuda.is_available():
        dist.barrier(device_ids=[local_rank])
    else:
        dist.barrier()


def _split_batch(batch: dict, micro_batch_size: int) -> list[dict]:
    batch_size = batch['input_ids'].shape[0]
    if batch_size % micro_batch_size != 0:
        raise ValueError(f'batch_size ({batch_size}) must be divisible by micro_batch_size ({micro_batch_size}).')
    image_grid_thw = batch['image_grid_thw']
    if image_grid_thw.shape[0] % batch_size != 0:
        raise ValueError('image_grid_thw rows must divide evenly across batch samples.')
    images_per_sample = image_grid_thw.shape[0] // batch_size
    image_patch_sizes = (image_grid_thw[:, 0] * image_grid_thw[:, 1] * image_grid_thw[:, 2]).tolist()
    patch_offsets = [0]
    for size in image_patch_sizes:
        patch_offsets.append(patch_offsets[-1] + int(size))
    microbatches = []
    for start in range(0, batch_size, micro_batch_size):
        end = start + micro_batch_size
        image_start = start * images_per_sample
        image_end = end * images_per_sample
        patch_start = patch_offsets[image_start]
        patch_end = patch_offsets[image_end]
        micro = {
            'input_ids': batch['input_ids'][start:end].contiguous(),
            'pixel_values': batch['pixel_values'][patch_start:patch_end].contiguous(),
            'image_grid_thw': image_grid_thw[image_start:image_end].contiguous(),
        }
        token_type_ids = batch.get('token_type_ids')
        if token_type_ids is not None:
            micro['token_type_ids'] = token_type_ids[start:end].contiguous()
        microbatches.append(micro)
    return microbatches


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

    language_layer = _first_decoder_layer(model.language_model)
    if language_layer is not None:
        self_attention = getattr(language_layer, 'self_attention', None)
        info['language_model_input_norm_cls'] = _module_name(getattr(language_layer, 'input_layernorm', None))
        info['language_model_pre_mlp_norm_cls'] = _module_name(getattr(language_layer, 'pre_mlp_layernorm', None))
        info['language_model_self_attention_cls'] = _module_name(self_attention)
        info['language_model_core_attention_cls'] = _module_name(getattr(self_attention, 'core_attention', None))

    action_layer = _first_decoder_layer(model.action_expert)
    if action_layer is not None:
        self_attention = getattr(action_layer, 'self_attention', None)
        info['action_expert_input_norm_cls'] = _module_name(getattr(action_layer, 'input_layernorm', None))
        info['action_expert_pre_mlp_norm_cls'] = _module_name(getattr(action_layer, 'pre_mlp_layernorm', None))
        info['action_expert_self_attention_cls'] = _module_name(self_attention)
        info['action_expert_core_attention_cls'] = _module_name(getattr(self_attention, 'core_attention', None))

    return info


def _maybe_install_te_backend_probe() -> None:
    if os.environ.get('VLA_LOG_TE_BACKEND', '0') != '1':
        return
    try:
        from transformer_engine.pytorch.attention.dot_product_attention import utils as te_dpa_utils
    except Exception:
        return
    if getattr(te_dpa_utils.get_attention_backend, '_vla_wrapped', False):
        return

    original_get_attention_backend = te_dpa_utils.get_attention_backend

    def wrapped_get_attention_backend(attention_params=None):
        rank = int(os.environ.get('RANK', '-1'))
        try:
            result = original_get_attention_backend(attention_params)
            if rank == 0:
                from transformer_engine.pytorch.attention.dot_product_attention.utils import (
                    get_cudnn_version, get_device_compute_capability)
                payload = {
                    'env': {
                        'NVTE_FLASH_ATTN': os.getenv('NVTE_FLASH_ATTN'),
                        'NVTE_FUSED_ATTN': os.getenv('NVTE_FUSED_ATTN'),
                        'NVTE_UNFUSED_ATTN': os.getenv('NVTE_UNFUSED_ATTN'),
                        'NVTE_FUSED_ATTN_BACKEND': os.getenv('NVTE_FUSED_ATTN_BACKEND'),
                    },
                    'runtime': {
                        'cuda_current_device': torch.cuda.current_device() if torch.cuda.is_available() else None,
                        'device_name': torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                        'sm': get_device_compute_capability(),
                        'cudnn': get_cudnn_version(),
                    },
                    'attention_params': {k: getattr(attention_params, k) for k in attention_params.__dataclass_fields__},
                    'result': result,
                }
                print(f'[rank{rank}] TE_BACKEND_PROBE {json.dumps(payload, default=str)}', flush=True)
            return result
        except Exception as e:
            if rank == 0:
                from transformer_engine.pytorch.attention.dot_product_attention.utils import (
                    get_cudnn_version, get_device_compute_capability)
                payload = {
                    'env': {
                        'NVTE_FLASH_ATTN': os.getenv('NVTE_FLASH_ATTN'),
                        'NVTE_FUSED_ATTN': os.getenv('NVTE_FUSED_ATTN'),
                        'NVTE_UNFUSED_ATTN': os.getenv('NVTE_UNFUSED_ATTN'),
                        'NVTE_FUSED_ATTN_BACKEND': os.getenv('NVTE_FUSED_ATTN_BACKEND'),
                    },
                    'runtime': {
                        'cuda_current_device': torch.cuda.current_device() if torch.cuda.is_available() else None,
                        'device_name': torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                        'sm': get_device_compute_capability(),
                        'cudnn': get_cudnn_version(),
                    },
                    'attention_params': {k: getattr(attention_params, k) for k in attention_params.__dataclass_fields__},
                    'error': repr(e),
                }
                print(f'[rank{rank}] TE_BACKEND_PROBE {json.dumps(payload, default=str)}', flush=True)
            raise

    wrapped_get_attention_backend._vla_wrapped = True
    te_dpa_utils.get_attention_backend = wrapped_get_attention_backend


def _run_prefix_once(model, input_ids, pixel_values, image_grid_thw, token_type_ids):
    from megatron.core.inference.contexts import StaticInferenceContext

    if model._is_pipeline_first_stage(model.language_model):
        attention_mask_2d = torch.ones_like(input_ids, dtype=torch.bool)
        position_ids, _ = model._compute_qwen_position_ids(
            input_ids,
            image_grid_thw,
            attention_mask_2d,
            token_type_ids,
        )
    else:
        position_ids = torch.empty((3, input_ids.shape[0], input_ids.shape[1]),
                                   device=input_ids.device,
                                   dtype=torch.long)
    position_ids = model._broadcast_pipeline_tensor(position_ids, 0)

    prefix_len = input_ids.shape[1]
    prefix_input = None
    extra_block_kwargs = None
    if model._is_pipeline_first_stage(model.language_model):
        prefix_input, extra_block_kwargs = model._embed_prefix(
            input_ids,
            position_ids,
            pixel_values,
            image_grid_thw,
        )
    extra_block_kwargs = model._broadcast_prefix_block_kwargs(extra_block_kwargs, prefix_len, input_ids.shape[0])
    prefix_attention_mask = model._build_prefix_attention_mask(prefix_len, input_ids.device)
    return model._run_decoder(
        model.language_model,
        input_ids=input_ids,
        position_ids=position_ids,
        attention_mask=prefix_attention_mask,
        decoder_input=prefix_input,
        inference_context=StaticInferenceContext(max_batch_size=input_ids.shape[0], max_sequence_length=prefix_len),
        extra_block_kwargs=extra_block_kwargs,
    )


def _prefix_forward_step(data_iterator, model, checkpoint_activations_microbatch=None):
    del checkpoint_activations_microbatch
    from megatron.core.inference.contexts import StaticInferenceContext

    batch = next(data_iterator)
    input_ids = batch['input_ids']
    image_grid_thw = batch['image_grid_thw']
    token_type_ids = batch.get('token_type_ids')
    batch_size, prefix_len = input_ids.shape
    is_first_stage = model._is_pipeline_first_stage(model.language_model)
    _log_rank(f'forward_step enter first_stage={is_first_stage} batch_size={batch_size} prefix_len={prefix_len}')

    attention_mask_2d = torch.ones_like(input_ids, dtype=torch.bool)
    position_ids, _ = model._compute_qwen_position_ids(
        input_ids,
        image_grid_thw,
        attention_mask_2d,
        token_type_ids,
    )

    if is_first_stage:
        pixel_values = batch['pixel_values']
        _log_rank('forward_step embedding prefix')
        prefix_input, extra_block_kwargs = model._embed_prefix(
            input_ids,
            position_ids,
            pixel_values,
            image_grid_thw,
        )
        model_input_ids = input_ids
    else:
        prefix_input = None
        extra_block_kwargs = None
        model_input_ids = None

    prefix_attention_mask = model._build_prefix_attention_mask(prefix_len, input_ids.device)
    _log_rank('forward_step entering language model')

    language_model = model.language_model
    original_post_process = language_model.post_process
    try:
        if original_post_process:
            language_model.post_process = False
        hidden_states = language_model(
            input_ids=model_input_ids,
            position_ids=position_ids,
            attention_mask=prefix_attention_mask,
            decoder_input=prefix_input,
            inference_context=StaticInferenceContext(max_batch_size=batch_size, max_sequence_length=prefix_len),
            packed_seq_params=None,
            extra_block_kwargs=extra_block_kwargs,
            runtime_gather_output=False,
        )
    finally:
        language_model.post_process = original_post_process
    _log_rank('forward_step finished language model')

    def _loss_func(output_tensor):
        zero = output_tensor.new_zeros(())
        return zero, {'dummy': zero}

    return hidden_states, _loss_func


def _run_prefix_schedule_once(model, microbatches, seq_len: int, micro_batch_size: int):
    from megatron.core.pipeline_parallel import get_forward_backward_func

    forward_backward_func = get_forward_backward_func()
    forward_backward_func(
        forward_step_func=_prefix_forward_step,
        data_iterator=iter(microbatches),
        model=[model],
        num_microbatches=len(microbatches),
        seq_length=seq_len,
        micro_batch_size=micro_batch_size,
        forward_only=True,
    )
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--tp-size', type=int, default=1)
    parser.add_argument('--pp-size', type=int, default=8)
    parser.add_argument('--torch-dtype', choices=['bfloat16', 'float32'], default='bfloat16')
    parser.add_argument('--batch-size', type=int, required=True)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--prompt', default='pick up the blue block')
    parser.add_argument('--target-seq-len', type=int, default=None)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--warmup-iters', type=int, default=1)
    parser.add_argument('--measure-iters', type=int, default=2)
    parser.add_argument('--device-tflops', type=float, default=None)
    parser.add_argument('--micro-batch-size', type=int, default=None)
    parser.add_argument('--vision-chunk-size', type=int, default=0)
    parser.add_argument('--attention-backend', choices=['flash', 'local', 'unfused', 'fused', 'auto'], default='auto')
    parser.add_argument('--attn-impl', default='flash_attn')
    parser.add_argument('--qwen3-vl-rmsnorm-mode', choices=['optimized', 'python'], default='optimized')
    parser.add_argument('--vlm-attention-mode', choices=['causal', 'bidirectional'], default='causal')
    parser.add_argument('--action-route-mode', choices=['expert', 'shared_backbone_mlp'], default='expert')
    parser.add_argument('--decoder-first-pipeline-num-layers', type=int, default=None)
    parser.add_argument('--decoder-last-pipeline-num-layers', type=int, default=None)
    parser.add_argument('--result-file', type=Path, required=True)
    args = parser.parse_args()
    _prime_venv_cuda_runtime()
    _configure_te_backend_env(args.attention_backend)

    from swift.megatron.arguments import MegatronArguments
    from swift.megatron.model import get_mcore_model
    from swift.model import get_processor
    from swift.model.models.vla import VLAConfig

    _set_seed(args.seed)
    _maybe_install_te_backend_probe()
    dtype = _resolve_torch_dtype(args.torch_dtype)
    model_dir = str(args.model_dir.expanduser().resolve())
    config_dict = PretrainedConfig.get_config_dict(model_dir)[0]
    hf_config = VLAConfig.from_base_model_config_dict(copy.deepcopy(config_dict), base_model_name_or_path=model_dir)
    hf_config.vlm_attention_mode = args.vlm_attention_mode
    hf_config.action_route_mode = args.action_route_mode

    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    data_parallel_size = max(1, world_size // (args.tp_size * args.pp_size))
    global_batch_size = args.batch_size * data_parallel_size
    micro_batch_size = args.micro_batch_size or args.batch_size

    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', '0')))

    mg_args = MegatronArguments(
        model=model_dir,
        model_type='vla',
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
        micro_batch_size=micro_batch_size,
        global_batch_size=global_batch_size,
        tensor_model_parallel_size=args.tp_size,
        pipeline_model_parallel_size=args.pp_size,
        decoder_first_pipeline_num_layers=args.decoder_first_pipeline_num_layers,
        decoder_last_pipeline_num_layers=args.decoder_last_pipeline_num_layers,
        context_parallel_size=1,
        sequence_parallel=False,
    )
    mg_args.vla_image_feature_chunk_size = args.vision_chunk_size or None
    mg_args.vla_use_optimized_rmsnorm = args.qwen3_vl_rmsnorm_mode == 'optimized'
    _log_rank('building Megatron model')
    mg_model = get_mcore_model(mg_args, hf_config)[0]
    mg_model.hf_config.vlm_attention_mode = args.vlm_attention_mode
    mg_model.vlm_attention_mode = args.vlm_attention_mode
    mg_model.eval()

    bridge = mg_args.megatron_model_meta.bridge_cls(mg_args)
    bridge.config = mg_model.config
    bridge._disable_tqdm = True
    _log_rank('loading weights')
    bridge.load_weights([mg_model], model_dir)
    backend_info = _collect_backend_info(mg_model)

    processor = get_processor(model_dir, model_type='vla')
    device = torch.device(f'cuda:{mg_args.local_rank}')
    _log_rank(f'building repeated batch on {device}')
    batch = _build_repeated_batch(
        processor,
        args.batch_size,
        args.image_size,
        args.prompt,
        dtype,
        device,
        target_seq_len=args.target_seq_len,
    )
    input_ids = batch['input_ids']
    pixel_values = batch['pixel_values']
    image_grid_thw = batch['image_grid_thw']
    token_type_ids = batch.get('token_type_ids')
    seq_len = input_ids.shape[1]
    microbatches = _split_batch(batch, mg_args.micro_batch_size)
    use_microbatch_schedule = mg_args.num_microbatches > 1

    _log_rank(f'prepared batch seq_len={seq_len} num_microbatches={mg_args.num_microbatches} '
              f'use_microbatch_schedule={use_microbatch_schedule}')
    _log_rank('entering pre-warmup barrier')
    _dist_barrier(mg_args.local_rank)
    _log_rank('passed pre-warmup barrier')
    for _ in range(args.warmup_iters):
        with torch.no_grad():
            if use_microbatch_schedule:
                _log_rank('starting warmup pipeline schedule')
                _run_prefix_schedule_once(mg_model, microbatches, seq_len, mg_args.micro_batch_size)
            else:
                _log_rank('starting warmup direct prefix run')
                _run_prefix_once(mg_model, input_ids, pixel_values, image_grid_thw, token_type_ids)
        torch.cuda.synchronize(device)
        _dist_barrier(mg_args.local_rank)

    timings = []
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(args.measure_iters):
        _dist_barrier(mg_args.local_rank)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.no_grad():
            if use_microbatch_schedule:
                _log_rank('starting measured pipeline schedule')
                outputs = _run_prefix_schedule_once(mg_model, microbatches, seq_len, mg_args.micro_batch_size)
            else:
                _log_rank('starting measured direct prefix run')
                outputs = _run_prefix_once(mg_model, input_ids, pixel_values, image_grid_thw, token_type_ids)
        torch.cuda.synchronize(device)
        _dist_barrier(mg_args.local_rank)
        end = time.perf_counter()
        timings.append(end - start)

    memory_gib = torch.tensor(torch.cuda.max_memory_reserved(device) / 1024**3, device=device, dtype=torch.float64)
    dist.all_reduce(memory_gib, op=dist.ReduceOp.MAX)

    device_name = torch.cuda.get_device_name(device)
    peak_flops_per_gpu = _resolve_peak_flops_per_gpu(device_name, args.device_tflops)
    flops_per_iter = _estimate_dense_decoder_prefix_flops_per_iter(config_dict, global_batch_size, seq_len)
    avg_time = sum(timings) / len(timings)
    mfu = flops_per_iter / (avg_time * world_size * peak_flops_per_gpu)
    global_samples_per_second = global_batch_size / avg_time
    global_tokens_per_second = (global_batch_size * seq_len) / avg_time

    output_shape = None
    if outputs is not None:
        output_shape = list(outputs.shape)

    result = {
        'mode': 'prefix_forward_pp',
        'model_dir': model_dir,
        'batch_size': args.batch_size,
        'micro_batch_size': mg_args.micro_batch_size,
        'global_batch_size': global_batch_size,
        'seq_len': seq_len,
        'target_seq_len': args.target_seq_len,
        'tp_size': args.tp_size,
        'pp_size': args.pp_size,
        'dp_size': data_parallel_size,
        'torch_dtype': args.torch_dtype,
        'vision_chunk_size': args.vision_chunk_size or None,
        'attention_backend': args.attention_backend,
        'attn_impl': args.attn_impl,
        'qwen3_vl_rmsnorm_mode': args.qwen3_vl_rmsnorm_mode,
        'vlm_attention_mode': args.vlm_attention_mode,
        'action_route_mode': args.action_route_mode,
        'decoder_first_pipeline_num_layers': args.decoder_first_pipeline_num_layers,
        'decoder_last_pipeline_num_layers': args.decoder_last_pipeline_num_layers,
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
        'output_shape': output_shape,
        'backend_info': backend_info,
    }

    if dist.get_rank() == 0:
        result_path = args.result_file.expanduser().resolve()
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)

    _dist_barrier(mg_args.local_rank)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
