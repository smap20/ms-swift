#!/usr/bin/env python3
import argparse
from contextlib import nullcontext
import copy
import ctypes
import dataclasses
import json
import math
import os
import random
import sysconfig
import time
from importlib import metadata
from pathlib import Path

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


def _resolve_optimizer_dtype(dtype: str) -> torch.dtype:
    return {
        'fp32': torch.float32,
        'bf16': torch.bfloat16,
        'fp16': torch.float16,
        'fp8': torch.uint8,
    }[dtype]


def _resolve_peak_flops_per_gpu(device_name: str, explicit_tflops: float | None) -> float:
    if explicit_tflops is not None:
        return explicit_tflops * 1e12
    for key, value in DEVICE_TFLOPS_MAP.items():
        if key in device_name:
            return value
    raise ValueError(f'No TFLOPS mapping for device: {device_name}. Pass --device-tflops explicitly.')


def _build_prompt(processor, num_images: int, prompt: str) -> str:
    image_token = getattr(processor, 'image_token', '<|image_pad|>')
    vision_start_token = getattr(processor, 'vision_start_token', '<|vision_start|>')
    vision_end_token = getattr(processor, 'vision_end_token', '<|vision_end|>')
    return '\n'.join([f'{vision_start_token}{image_token}{vision_end_token}' for _ in range(num_images)] + [prompt])


def _prepare_single_example(processor, image_size: int, prompt: str, target_seq_len: int | None) -> dict:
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
            'state': batch['state'][start:end].contiguous(),
            'noise': batch['noise'][start:end].contiguous(),
        }
        token_type_ids = batch.get('token_type_ids')
        if token_type_ids is not None:
            micro['token_type_ids'] = token_type_ids[start:end].contiguous()
        microbatches.append(micro)
    return microbatches


def _dist_barrier(local_rank: int) -> None:
    if not dist.is_initialized():
        return
    if torch.cuda.is_available():
        dist.barrier(device_ids=[local_rank])
    else:
        dist.barrier()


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


def _action_joint_forward_step(data_iterator, model, checkpoint_activations_microbatch=None):
    del checkpoint_activations_microbatch
    from megatron.core.inference.contexts import StaticInferenceContext

    batch = next(data_iterator)
    input_ids = batch['input_ids']
    image_grid_thw = batch['image_grid_thw']
    token_type_ids = batch.get('token_type_ids')
    state = batch['state']
    noise = batch['noise']
    batch_size, prefix_len = input_ids.shape
    suffix_len = model.action_horizon + 1
    total_len = prefix_len + suffix_len
    attention_mask_2d = torch.ones_like(input_ids, dtype=torch.bool)
    position_ids, rope_deltas = model._compute_qwen_position_ids(
        input_ids,
        image_grid_thw,
        attention_mask_2d,
        token_type_ids,
    )

    is_first_stage = model._is_pipeline_first_stage(model.action_expert)
    decoder_input = None
    extra_block_kwargs = None
    model_input_ids = None
    if is_first_stage:
        pixel_values = batch['pixel_values']
        prefix_decoder_input, extra_block_kwargs = model._embed_prefix(
            input_ids,
            position_ids,
            pixel_values,
            image_grid_thw,
        )
        timestep = torch.ones(batch_size, dtype=torch.float32, device=state.device)
        suffix_embs = model._embed_suffix(state, noise, timestep)
        decoder_input = torch.cat([prefix_decoder_input, suffix_embs.transpose(0, 1).contiguous()], dim=0)
        extra_block_kwargs = model._expand_prefix_block_kwargs(extra_block_kwargs, suffix_len, batch_size)
        model_input_ids = input_ids.new_zeros((batch_size, total_len))

    attention_mask = model._build_joint_action_attention_mask(prefix_len, suffix_len, state.device, batch_size)
    suffix_position_ids = model._prepare_qwen_suffix_position_ids(
        prefix_len,
        suffix_len,
        batch_size,
        state.device,
        rope_deltas,
    )
    full_position_ids = torch.cat([position_ids, suffix_position_ids], dim=-1)
    inference_context = StaticInferenceContext(max_batch_size=batch_size, max_sequence_length=total_len)
    inference_context.enable_prefill_mode()

    action_expert = model.action_expert
    original_post_process = action_expert.post_process
    try:
        if original_post_process:
            action_expert.post_process = False
        with model._patch_action_expert_joint_mlp_routing(prefix_len):
            hidden_states = action_expert(
                input_ids=model_input_ids,
                position_ids=full_position_ids,
                attention_mask=attention_mask,
                decoder_input=decoder_input,
                inference_context=inference_context,
                packed_seq_params=None,
                extra_block_kwargs=extra_block_kwargs,
                runtime_gather_output=False,
            )
    finally:
        action_expert.post_process = original_post_process

    def _loss_func(output_tensor):
        if model._is_pipeline_last_stage(model.action_expert):
            suffix_out = output_tensor.transpose(0, 1)[:, -model.action_horizon:]
            projection_bias = None if model.action_out_proj.bias is None else model.action_out_proj.bias.float()
            action_pred = torch.nn.functional.linear(
                suffix_out.float(),
                model.action_out_proj.weight.float(),
                projection_bias,
            )
            loss = action_pred.square().mean()
            detached_loss = loss.detach()
            return loss, {'dummy_loss': detached_loss}
        zero = output_tensor.new_zeros(())
        return zero, {'dummy_loss': zero.detach()}

    return hidden_states, _loss_func


def _run_joint_action_schedule_once(model,
                                    schedule_models,
                                    microbatches,
                                    seq_len: int,
                                    micro_batch_size: int,
                                    *,
                                    forward_only: bool):
    from megatron.core.pipeline_parallel import get_forward_backward_func

    def _forward_step(data_iterator, pp_model, checkpoint_activations_microbatch=None):
        del pp_model
        return _action_joint_forward_step(data_iterator, model, checkpoint_activations_microbatch)

    forward_backward_func = get_forward_backward_func()
    return forward_backward_func(
        forward_step_func=_forward_step,
        data_iterator=iter(microbatches),
        model=schedule_models,
        num_microbatches=len(microbatches),
        seq_length=seq_len,
        micro_batch_size=micro_batch_size,
        forward_only=forward_only,
    )


def _zero_model_grads(model) -> None:
    for param in model.parameters():
        param.grad = None


def _estimate_dense_decoder_prefix_flops(config_dict: dict, batch_size: int, seq_len: int) -> float:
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


def _estimate_dense_decoder_suffix_step_flops(config_dict: dict, batch_size: int, prefix_len: int, suffix_len: int) -> float:
    text_config = copy.deepcopy(config_dict['text_config'])
    hidden_size = text_config['hidden_size']
    intermediate_size = text_config['intermediate_size']
    num_layers = text_config['num_hidden_layers']
    num_heads = text_config['num_attention_heads']
    num_key_value_heads = text_config.get('num_key_value_heads') or num_heads
    head_dim = text_config.get('head_dim', hidden_size // num_heads)

    q_dim = num_heads * head_dim
    kv_dim = num_key_value_heads * head_dim
    total_kv_len = prefix_len + suffix_len
    tokens = batch_size * suffix_len

    q_proj = 2 * tokens * hidden_size * q_dim
    k_proj = 2 * tokens * hidden_size * kv_dim
    v_proj = 2 * tokens * hidden_size * kv_dim
    o_proj = 2 * tokens * q_dim * hidden_size
    attn_scores = 2 * batch_size * num_heads * suffix_len * total_kv_len * head_dim
    attn_weighted = 2 * batch_size * num_heads * suffix_len * total_kv_len * head_dim
    gate_proj = 2 * tokens * hidden_size * intermediate_size
    up_proj = 2 * tokens * hidden_size * intermediate_size
    down_proj = 2 * tokens * intermediate_size * hidden_size

    per_layer = q_proj + k_proj + v_proj + o_proj + attn_scores + attn_weighted + gate_proj + up_proj + down_proj
    return float(num_layers * per_layer)


def _estimate_action_head_flops_per_step(config_dict: dict, batch_size: int, action_horizon: int, action_dim: int,
                                         state_dim: int) -> float:
    hidden_size = copy.deepcopy(config_dict['text_config'])['hidden_size']
    action_tokens = batch_size * action_horizon
    action_in = 2 * action_tokens * action_dim * hidden_size
    state_in = 2 * batch_size * state_dim * hidden_size
    time_mlp_in = 2 * action_tokens * (hidden_size * 2) * hidden_size
    time_mlp_out = 2 * action_tokens * hidden_size * hidden_size
    action_out = 2 * action_tokens * hidden_size * action_dim
    return float(action_in + state_in + time_mlp_in + time_mlp_out + action_out)


def _estimate_action_prediction_flops(config_dict: dict,
                                      batch_size: int,
                                      prefix_len: int,
                                      suffix_len: int,
                                      num_inference_steps: int,
                                      action_horizon: int,
                                      action_dim: int,
                                      state_dim: int,
                                      action_route_mode: str) -> tuple[str, float, float, float, float]:
    action_head_step_flops = _estimate_action_head_flops_per_step(
        config_dict, batch_size, action_horizon, action_dim, state_dim)
    if num_inference_steps == 1 and action_route_mode == 'shared_backbone_mlp':
        joint_decoder_flops = _estimate_dense_decoder_prefix_flops(config_dict, batch_size, prefix_len + suffix_len)
        flops_per_iter = joint_decoder_flops + action_head_step_flops
        return 'joint_prefill_shared_backbone_mlp', joint_decoder_flops, 0.0, action_head_step_flops, flops_per_iter
    prefix_flops = _estimate_dense_decoder_prefix_flops(config_dict, batch_size, prefix_len)
    suffix_step_flops = _estimate_dense_decoder_suffix_step_flops(config_dict, batch_size, prefix_len, suffix_len)
    flops_per_iter = prefix_flops + num_inference_steps * (suffix_step_flops + action_head_step_flops)
    return 'prefix_cache_suffix_decode', prefix_flops, suffix_step_flops, action_head_step_flops, flops_per_iter


def _estimate_schedule_flops(forward_flops_per_iter: float, schedule_mode: str) -> tuple[str, float]:
    if schedule_mode == 'inference':
        return 'forward_only', forward_flops_per_iter
    if schedule_mode == 'train_1f1b':
        # Backward for dense transformer blocks is ~2x forward FLOPs, so
        # forward+backward without optimizer step is approximated as 3x forward.
        return 'train_1f1b_no_optim', 3.0 * forward_flops_per_iter
    if schedule_mode == 'train_1f1b_adamw':
        # AdamW update FLOPs are negligible versus transformer forward/backward at
        # this sequence length, so we still use the standard 3x forward estimate.
        return 'train_1f1b_optimizer_no_optim_flops', 3.0 * forward_flops_per_iter
    raise ValueError(f'Unsupported schedule_mode: {schedule_mode}')


def _build_optimizer_and_scheduler(args, wrapped_models):
    from swift.megatron.utils import get_optimizer_param_scheduler
    from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
    from swift.megatron.utils import get_megatron_lion_optimizer

    optimizer_kind = getattr(args, 'optimizer_kind', 'adam')
    lion_exp_avg_dtype = (
        args.exp_avg_dtype if isinstance(args.exp_avg_dtype, torch.dtype) else _resolve_optimizer_dtype(args.exp_avg_dtype)
    )
    kwargs = {
        f.name: getattr(args, f.name)
        for f in dataclasses.fields(OptimizerConfig) if hasattr(args, f.name) and f.name != 'loss_scale'
    }
    if optimizer_kind == 'lion':
        # Reuse Megatron's distributed-optimizer scaffolding through the Adam path,
        # then swap the inner optimizer to Lion. With distributed Lion we prefer the
        # precision-aware wrapper path so Megatron uses decoupled grads instead of
        # materializing FP32 main grads for the sharded params.
        kwargs['optimizer'] = 'adam'
        if getattr(args, 'use_distributed_optimizer', False):
            kwargs['use_precision_aware_optimizer'] = True
        else:
            kwargs['main_grads_dtype'] = torch.float32
            kwargs['main_params_dtype'] = torch.float32
            kwargs['exp_avg_dtype'] = torch.float32
            kwargs['exp_avg_sq_dtype'] = torch.float32
    config = OptimizerConfig(**kwargs)
    if optimizer_kind == 'lion':
        optimizer = get_megatron_lion_optimizer(
            config,
            wrapped_models,
            exp_avg_dtype_override=lion_exp_avg_dtype,
        )
    else:
        optimizer = get_megatron_optimizer(config, wrapped_models)
    opt_param_scheduler = get_optimizer_param_scheduler(args, optimizer)
    return optimizer, opt_param_scheduler


def _prepare_vit_gradient_checkpointing(model, enabled: bool) -> None:
    if not enabled:
        return
    visual = getattr(model, 'visual', None)
    if visual is None:
        return
    from swift.trainers import dynamic_gradient_checkpointing
    from swift.utils import deep_getattr
    for vision_tower in getattr(visual, '_vision_tower', []):
        module = deep_getattr(visual, vision_tower)
        if module is None:
            continue
        dynamic_gradient_checkpointing(module, False)
        try:
            module.gradient_checkpointing_enable()
            module.enable_input_require_grads()
        except AttributeError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--tp-size', type=int, default=1)
    parser.add_argument('--pp-size', type=int, default=1)
    parser.add_argument('--torch-dtype', choices=['bfloat16', 'float32'], default='bfloat16')
    parser.add_argument('--batch-size', type=int, required=True)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--prompt', default='pick up the blue block')
    parser.add_argument('--target-seq-len', type=int, default=None)
    parser.add_argument('--num-inference-steps', type=int, default=10)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--warmup-iters', type=int, default=1)
    parser.add_argument('--measure-iters', type=int, default=2)
    parser.add_argument('--micro-batch-size', type=int, default=None)
    parser.add_argument('--device-tflops', type=float, default=None)
    parser.add_argument('--attention-backend', choices=['flash', 'local', 'unfused', 'fused', 'auto'], default='auto')
    parser.add_argument('--attn-impl', default='flash_attn')
    parser.add_argument('--qwen3-vl-rmsnorm-mode', choices=['optimized', 'python'], default='optimized')
    parser.add_argument('--vlm-attention-mode', choices=['causal', 'bidirectional'], default='causal')
    parser.add_argument('--action-route-mode', choices=['expert', 'shared_backbone_mlp'], default='expert')
    parser.add_argument('--schedule-mode', choices=['inference', 'train_1f1b', 'train_1f1b_adamw'], default='inference')
    parser.add_argument('--optimizer-kind', choices=['adam', 'lion'], default='adam')
    parser.add_argument('--use-distributed-optimizer', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--use-precision-aware-optimizer', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--main-grads-dtype', choices=['fp32', 'bf16'], default='fp32')
    parser.add_argument('--main-params-dtype', choices=['fp32', 'fp16'], default='fp32')
    parser.add_argument('--exp-avg-dtype', choices=['fp32', 'fp16', 'bf16', 'fp8'], default='fp32')
    parser.add_argument('--exp-avg-sq-dtype', choices=['fp32', 'fp16', 'bf16', 'fp8'], default='fp32')
    parser.add_argument('--overlap-grad-reduce', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--overlap-param-gather', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--vit-gradient-checkpointing', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--recompute-granularity', choices=['selective', 'full', 'none'], default=None)
    parser.add_argument('--recompute-method', choices=['uniform', 'block'], default=None)
    parser.add_argument('--recompute-num-layers', type=int, default=None)
    parser.add_argument('--result-file', type=Path, required=True)
    args = parser.parse_args()

    _prime_venv_cuda_runtime()
    _configure_te_backend_env(args.attention_backend)
    _set_seed(args.seed)

    from swift.megatron.arguments import MegatronArguments
    from swift.megatron.model import get_mcore_model
    from swift.model import get_processor
    from swift.model.models.vla import VLAConfig

    dtype = _resolve_torch_dtype(args.torch_dtype)
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', '0')))

    model_dir = str(args.model_dir.expanduser().resolve())
    config_dict = PretrainedConfig.get_config_dict(model_dir)[0]
    hf_config = VLAConfig.from_base_model_config_dict(copy.deepcopy(config_dict), base_model_name_or_path=model_dir)
    hf_config.vlm_attention_mode = args.vlm_attention_mode
    hf_config.action_route_mode = args.action_route_mode

    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    data_parallel_size = max(1, world_size // (args.tp_size * args.pp_size))
    global_batch_size = args.batch_size * data_parallel_size
    micro_batch_size = args.micro_batch_size or args.batch_size
    train_iters = max(1, args.warmup_iters + args.measure_iters)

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
        optimizer='lion' if args.optimizer_kind == 'lion' else 'adam',
        train_iters=train_iters,
        micro_batch_size=micro_batch_size,
        global_batch_size=global_batch_size,
        tensor_model_parallel_size=args.tp_size,
        pipeline_model_parallel_size=args.pp_size,
        context_parallel_size=1,
        sequence_parallel=False,
    )
    mg_args.optimizer_kind = args.optimizer_kind
    mg_args.vla_use_optimized_rmsnorm = args.qwen3_vl_rmsnorm_mode == 'optimized'
    mg_args.use_distributed_optimizer = args.use_distributed_optimizer
    mg_args.use_precision_aware_optimizer = args.use_precision_aware_optimizer
    mg_args.main_grads_dtype = _resolve_optimizer_dtype(args.main_grads_dtype)
    mg_args.main_params_dtype = _resolve_optimizer_dtype(args.main_params_dtype)
    mg_args.exp_avg_dtype = _resolve_optimizer_dtype(args.exp_avg_dtype)
    mg_args.exp_avg_sq_dtype = _resolve_optimizer_dtype(args.exp_avg_sq_dtype)
    mg_args.overlap_grad_reduce = args.overlap_grad_reduce
    mg_args.overlap_param_gather = args.overlap_param_gather
    if args.recompute_granularity is not None:
        mg_args.recompute_granularity = None if args.recompute_granularity == 'none' else args.recompute_granularity
    if args.recompute_method is not None:
        mg_args.recompute_method = args.recompute_method
    if args.recompute_num_layers is not None:
        mg_args.recompute_num_layers = args.recompute_num_layers
    mg_model = get_mcore_model(mg_args, hf_config)[0]
    mg_model.hf_config.vlm_attention_mode = args.vlm_attention_mode
    mg_model.hf_config.action_route_mode = args.action_route_mode
    mg_model.vlm_attention_mode = args.vlm_attention_mode
    mg_model.action_route_mode = args.action_route_mode
    mg_model._share_action_backbone_modules()
    if args.schedule_mode == 'train_1f1b':
        mg_model.train()
    else:
        mg_model.eval()

    bridge = mg_args.megatron_model_meta.bridge_cls(mg_args)
    bridge.config = mg_model.config
    bridge._disable_tqdm = True
    bridge.load_weights([mg_model], model_dir)
    mg_model._share_action_backbone_modules()
    _prepare_vit_gradient_checkpointing(mg_model, args.vit_gradient_checkpointing)
    schedule_models = [mg_model.action_expert]
    wrapped_models = None
    optimizer = None
    opt_param_scheduler = None

    if args.schedule_mode == 'train_1f1b_adamw':
        from swift.megatron.utils import wrap_model
        wrapped_models = wrap_model(mg_args, [mg_model])
        optimizer, opt_param_scheduler = _build_optimizer_and_scheduler(mg_args, wrapped_models)
        if args.optimizer_kind == 'lion':
            from swift.megatron.utils import initialize_lion_state
            initialize_lion_state(optimizer)
            torch.cuda.synchronize()
            _dist_barrier(mg_args.local_rank)

    processor = get_processor(model_dir, model_type='vla')
    device = torch.device(f'cuda:{mg_args.local_rank}')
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
    state = torch.zeros((args.batch_size, hf_config.state_dim), device=device, dtype=torch.float32)
    noise_shape = (args.batch_size, hf_config.action_horizon, hf_config.action_dim)
    noise = torch.empty(noise_shape, device=device, dtype=torch.float32)
    if not dist.is_initialized() or dist.get_rank() == 0:
        noise.copy_(torch.randn(noise_shape, device=device, dtype=torch.float32))
    if dist.is_initialized():
        dist.broadcast(noise, src=0)
    seq_len = input_ids.shape[1]
    total_seq_len = seq_len + hf_config.action_horizon + 1
    full_batch = {
        'input_ids': input_ids,
        'pixel_values': pixel_values,
        'image_grid_thw': image_grid_thw,
        'state': state,
        'noise': noise,
    }
    if token_type_ids is not None:
        full_batch['token_type_ids'] = token_type_ids
    microbatches = _split_batch(full_batch, mg_args.micro_batch_size)
    use_microbatch_schedule = (
        mg_args.num_microbatches > 1
        and args.num_inference_steps == 1
        and args.action_route_mode == 'shared_backbone_mlp'
        and args.pp_size > 1
    )
    forward_only = args.schedule_mode == 'inference'
    if args.schedule_mode == 'train_1f1b_adamw' and not use_microbatch_schedule:
        raise ValueError('train_1f1b_adamw currently requires the PP microbatch schedule path.')

    _dist_barrier(mg_args.local_rank)
    for _ in range(args.warmup_iters):
        if wrapped_models is not None:
            for wrapped_model in wrapped_models:
                wrapped_model.zero_grad_buffer()
        _zero_model_grads(mg_model)
        if optimizer is not None:
            optimizer.zero_grad()
        with torch.no_grad() if forward_only else nullcontext():
            if use_microbatch_schedule:
                _ = _run_joint_action_schedule_once(
                    mg_model,
                    schedule_models,
                    microbatches,
                    total_seq_len,
                    mg_args.micro_batch_size,
                    forward_only=forward_only,
                )
            else:
                _ = mg_model.sample_actions(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    state=state,
                    token_type_ids=token_type_ids,
                    noise=noise,
                    num_inference_steps=args.num_inference_steps,
                )
        if optimizer is not None:
            update_successful, _, _ = optimizer.step()
            update_successful = bool(update_successful)
            if update_successful:
                opt_param_scheduler.step(increment=mg_args.global_batch_size)
        torch.cuda.synchronize(device)
        _dist_barrier(mg_args.local_rank)

    timings = []
    outputs = None
    update_successes = []
    grad_norms = []
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(args.measure_iters):
        if wrapped_models is not None:
            for wrapped_model in wrapped_models:
                wrapped_model.zero_grad_buffer()
        _zero_model_grads(mg_model)
        if optimizer is not None:
            optimizer.zero_grad()
        _dist_barrier(mg_args.local_rank)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.no_grad() if forward_only else nullcontext():
            if use_microbatch_schedule:
                outputs = _run_joint_action_schedule_once(
                    mg_model,
                    schedule_models,
                    microbatches,
                    total_seq_len,
                    mg_args.micro_batch_size,
                    forward_only=forward_only,
                )
            else:
                outputs = mg_model.sample_actions(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    state=state,
                    token_type_ids=token_type_ids,
                    noise=noise,
                    num_inference_steps=args.num_inference_steps,
                )
        if optimizer is not None:
            from swift.megatron.utils import (logical_and_across_model_parallel_group,
                                              reduce_max_stat_across_model_parallel_group)
            update_successful, grad_norm, _ = optimizer.step()
            update_successful = logical_and_across_model_parallel_group(update_successful)
            grad_norm = reduce_max_stat_across_model_parallel_group(grad_norm)
            if update_successful:
                opt_param_scheduler.step(increment=mg_args.global_batch_size)
            update_successes.append(bool(update_successful))
            grad_norms.append(None if grad_norm is None else float(grad_norm))
        torch.cuda.synchronize(device)
        _dist_barrier(mg_args.local_rank)
        end = time.perf_counter()
        timings.append(end - start)

    memory_gib = torch.tensor(torch.cuda.max_memory_reserved(device) / 1024**3, device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(memory_gib, op=dist.ReduceOp.MAX)

    device_name = torch.cuda.get_device_name(device)
    peak_flops_per_gpu = _resolve_peak_flops_per_gpu(device_name, args.device_tflops)
    suffix_len = hf_config.action_horizon + 1
    flops_mode, prefix_flops, suffix_step_flops, action_head_step_flops, forward_flops_per_iter = _estimate_action_prediction_flops(
        config_dict,
        args.batch_size,
        seq_len,
        suffix_len,
        args.num_inference_steps,
        hf_config.action_horizon,
        hf_config.action_dim,
        hf_config.state_dim,
        args.action_route_mode,
    )
    schedule_flops_mode, flops_per_iter = _estimate_schedule_flops(forward_flops_per_iter, args.schedule_mode)
    avg_time = sum(timings) / len(timings)
    mfu = flops_per_iter / (avg_time * world_size * peak_flops_per_gpu)
    global_samples_per_second = global_batch_size / avg_time
    action_tensor = outputs if isinstance(outputs, torch.Tensor) else None

    result = {
        'mode': 'vla_action_prediction',
        'model_dir': model_dir,
        'batch_size': args.batch_size,
        'global_batch_size': global_batch_size,
        'seq_len': seq_len,
        'target_seq_len': args.target_seq_len,
        'tp_size': args.tp_size,
        'pp_size': args.pp_size,
        'dp_size': data_parallel_size,
        'torch_dtype': args.torch_dtype,
        'attention_backend': args.attention_backend,
        'attn_impl': args.attn_impl,
        'qwen3_vl_rmsnorm_mode': args.qwen3_vl_rmsnorm_mode,
        'vlm_attention_mode': args.vlm_attention_mode,
        'action_route_mode': args.action_route_mode,
        'schedule_mode': args.schedule_mode,
        'num_inference_steps': args.num_inference_steps,
        'warmup_iters': args.warmup_iters,
        'measure_iters': args.measure_iters,
        'micro_batch_size': mg_args.micro_batch_size,
        'num_microbatches': mg_args.num_microbatches,
        'use_microbatch_schedule': use_microbatch_schedule,
        'optimizer': args.optimizer_kind if optimizer is not None else None,
        'use_distributed_optimizer': mg_args.use_distributed_optimizer,
        'overlap_grad_reduce': mg_args.overlap_grad_reduce,
        'overlap_param_gather': mg_args.overlap_param_gather,
        'vit_gradient_checkpointing': args.vit_gradient_checkpointing,
        'recompute_granularity': mg_args.recompute_granularity,
        'recompute_method': mg_args.recompute_method,
        'recompute_num_layers': mg_args.recompute_num_layers,
        'update_successes': update_successes,
        'grad_norms': grad_norms,
        'timings_s': timings,
        'avg_time_s': avg_time,
        'global_samples_per_second': global_samples_per_second,
        'peak_memory_gib': float(memory_gib.item()),
        'device_name': device_name,
        'peak_flops_per_gpu': peak_flops_per_gpu,
        'estimated_flops_mode': flops_mode,
        'estimated_schedule_flops_mode': schedule_flops_mode,
        'estimated_prefix_flops': prefix_flops,
        'estimated_suffix_step_flops': suffix_step_flops,
        'estimated_action_head_step_flops': action_head_step_flops,
        'estimated_forward_flops_per_iter': forward_flops_per_iter,
        'estimated_flops_per_iter': flops_per_iter,
        'estimated_mfu': mfu,
        'actions_shape': list(action_tensor.shape) if action_tensor is not None else None,
        'actions_mean': None if action_tensor is None else float(action_tensor.mean().item()),
        'actions_std': None if action_tensor is None else float(action_tensor.std().item()),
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
