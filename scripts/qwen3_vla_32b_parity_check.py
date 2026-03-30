#!/usr/bin/env python3
import argparse
import copy
import json
import os
import random
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from transformers import PretrainedConfig


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = Path('/mnt/starvla_workspace/checkpoints/Qwen3-VL-32B-Instruct')
DEFAULT_OUTPUT_ROOT = REPO_ROOT / 'artifacts' / 'qwen3_vla_parity_32b'
_VENV_PYTHON = REPO_ROOT / '.venv' / 'bin' / 'python'
DEFAULT_PYTHON = _VENV_PYTHON if _VENV_PYTHON.exists() else Path(sys.executable).resolve()
_VENV_TORCHRUN = REPO_ROOT / '.venv' / 'bin' / 'torchrun'
DEFAULT_TORCHRUN = (_VENV_TORCHRUN if _VENV_TORCHRUN.exists() else
                    (DEFAULT_PYTHON.parent / 'torchrun'
                     if (DEFAULT_PYTHON.parent / 'torchrun').exists() else Path(shutil.which('torchrun') or 'torchrun')))


def _build_qwen_prompt(processor, num_images: int, prompt: str) -> str:
    image_token = getattr(processor, 'image_token', '<|image_pad|>')
    vision_start_token = getattr(processor, 'vision_start_token', '<|vision_start|>')
    vision_end_token = getattr(processor, 'vision_end_token', '<|vision_end|>')
    return '\n'.join([f'{vision_start_token}{image_token}{vision_end_token}' for _ in range(num_images)] + [prompt])


def _save_tensor(path: Path, tensor: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor.detach().cpu(), path)


def _load_tensor(path: Path) -> torch.Tensor:
    return torch.load(path, map_location='cpu', weights_only=False)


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


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _resolve_torch_dtype(dtype: str) -> torch.dtype:
    return {'bfloat16': torch.bfloat16, 'float32': torch.float32}[dtype]


def _build_hf_max_memory(args) -> Optional[dict]:
    if args.hf_device_map != 'auto' or not torch.cuda.is_available():
        return None
    if args.hf_max_memory_gib_per_gpu is None or args.hf_max_memory_gib_per_gpu <= 0:
        return None
    return {idx: f'{args.hf_max_memory_gib_per_gpu}GiB' for idx in range(torch.cuda.device_count())}


def _resolve_save_dir(args) -> Path:
    if args.save_dir is not None:
        return args.save_dir.expanduser().resolve()
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return args.output_root.expanduser().resolve() / f'{args.label}_{timestamp}'


def _first_param_device(module: torch.nn.Module) -> torch.device:
    for param in module.parameters():
        if param.device.type != 'meta':
            return param.device
    for buffer in module.buffers():
        if buffer.device.type != 'meta':
            return buffer.device
    return torch.device('cpu')


def _build_mm_token_type_ids(input_ids: torch.Tensor, processor) -> torch.Tensor:
    token_type_ids = torch.zeros_like(input_ids, dtype=torch.int64)
    image_token_id = getattr(processor, 'image_token_id', None)
    if image_token_id is not None:
        token_type_ids = token_type_ids.masked_fill(input_ids == image_token_id, 1)
    video_token_id = getattr(processor, 'video_token_id', None)
    if video_token_id is not None:
        token_type_ids = token_type_ids.masked_fill(input_ids == video_token_id, 2)
    return token_type_ids


def _prepare_hf_qwen_prefix(
    hf_model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pixel_values: torch.Tensor,
    image_grid_thw: torch.Tensor,
    token_type_ids: torch.Tensor,
) -> dict:
    qwen_model = getattr(hf_model, 'model', hf_model)
    inputs_embeds = hf_model.get_input_embeddings()(input_ids)

    vision_device = _first_param_device(qwen_model.visual)
    image_outputs = hf_model.get_image_features(
        pixel_values=pixel_values.to(device=vision_device),
        image_grid_thw=image_grid_thw.to(device=vision_device, dtype=torch.long),
        return_dict=True,
    )
    image_embeds = torch.cat(list(image_outputs.pooler_output), dim=0).to(device=inputs_embeds.device,
                                                                          dtype=inputs_embeds.dtype)
    image_mask, _ = qwen_model.get_placeholder_mask(
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        image_features=image_embeds,
    )
    inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
    position_ids = qwen_model.compute_3d_position_ids(
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        image_grid_thw=image_grid_thw.to(device=inputs_embeds.device, dtype=torch.long),
        attention_mask=attention_mask.to(device=inputs_embeds.device),
        past_key_values=None,
        mm_token_type_ids=token_type_ids.to(device=inputs_embeds.device, dtype=torch.int64),
    )
    deepstack_visual_embeds = [
        tensor.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype) for tensor in image_outputs.deepstack_features
    ]
    return {
        'inputs_embeds': inputs_embeds,
        'attention_mask': attention_mask.to(device=inputs_embeds.device),
        'position_ids': position_ids,
        'visual_pos_masks': image_mask[..., 0],
        'deepstack_visual_embeds': deepstack_visual_embeds,
        'rope_deltas': getattr(qwen_model, 'rope_deltas', None),
    }


def _hf_action_stage(args, model_dir: str, hf_dtype: torch.dtype, hf_device_map: str, max_memory: Optional[dict],
                     feed: dict, state: torch.Tensor, token_type_ids: torch.Tensor, save_dir: Path) -> None:
    from swift.model import get_model_processor

    action_model_kwargs = {
        'torch_dtype': hf_dtype,
        'device_map': hf_device_map,
    }
    if max_memory is not None:
        action_model_kwargs['max_memory'] = max_memory

    hf_model, _ = get_model_processor(
        model_dir,
        model_type='vla',
        **action_model_kwargs,
    )
    hf_model.eval()
    hf_model.config.vlm_attention_mode = args.vlm_attention_mode
    hf_model._set_qwen_text_is_causal(hf_model.vlm_language_model, args.vlm_attention_mode == 'causal')
    if hasattr(hf_model.vlm_language_model.config, '_attn_implementation'):
        hf_model.vlm_language_model.config._attn_implementation = 'eager'

    device = _first_param_device(hf_model)
    model_dtype = next(hf_model.parameters()).dtype
    model_feed = {
        'input_ids': feed['input_ids'].to(device),
        'attention_mask': feed['attention_mask'].to(device),
        'pixel_values': feed['pixel_values'].to(device=device, dtype=model_dtype),
        'image_grid_thw': feed['image_grid_thw'].to(device=device, dtype=torch.long),
    }
    token_type_ids = token_type_ids.to(device=device, dtype=torch.long)
    model_state = state.to(device=device, dtype=torch.float32)

    torch.manual_seed(args.seed + args.num_inference_steps)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + args.num_inference_steps)
    noise = torch.randn(
        1,
        hf_model.config.action_horizon,
        hf_model.config.action_dim,
        device=device,
        dtype=torch.float32,
    )
    with torch.no_grad():
        hf_actions = hf_model.sample_actions(
            input_ids=model_feed['input_ids'],
            attention_mask=model_feed['attention_mask'],
            pixel_values=model_feed['pixel_values'],
            image_grid_thw=model_feed['image_grid_thw'],
            state=model_state,
            token_type_ids=token_type_ids,
            noise=noise,
            num_inference_steps=args.num_inference_steps,
        ).float()
    _save_tensor(save_dir / 'noise.pt', noise)
    _save_tensor(save_dir / 'hf_actions.pt', hf_actions)


def _hf_stage(args) -> None:
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from swift.model.models.vla import VLAConfig

    save_dir = args.save_dir.expanduser().resolve()
    model_dir = str(args.model_dir.expanduser().resolve())
    save_dir.mkdir(parents=True, exist_ok=True)
    _set_seed(args.seed)
    config_dict = PretrainedConfig.get_config_dict(model_dir)[0]
    vla_config = VLAConfig.from_base_model_config_dict(copy.deepcopy(config_dict), base_model_name_or_path=model_dir)

    hf_dtype = _resolve_torch_dtype(args.torch_dtype)
    hf_device_map = args.hf_device_map
    if hf_device_map == 'cpu' or not torch.cuda.is_available():
        hf_device_map = 'cpu'
    max_memory = _build_hf_max_memory(args)

    model_kwargs = {
        'torch_dtype': hf_dtype,
        'device_map': hf_device_map,
        'low_cpu_mem_usage': True,
        'trust_remote_code': True,
    }
    if max_memory is not None:
        model_kwargs['max_memory'] = max_memory

    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    hf_model = Qwen3VLForConditionalGeneration.from_pretrained(model_dir, **model_kwargs)
    hf_model.eval()
    qwen_model = getattr(hf_model, 'model', hf_model)
    text_model = qwen_model.language_model
    if hasattr(text_model, 'config'):
        text_model.config.is_causal = args.vlm_attention_mode == 'causal'
        if hasattr(text_model.config, '_attn_implementation'):
            text_model.config._attn_implementation = 'eager'

    images = [Image.new('RGB', (args.image_size, args.image_size), color=(i * 30, i * 20, i * 10))
              for i in range(args.num_images)]
    inputs = processor(
        images=images,
        text=[_build_qwen_prompt(processor, len(images), args.prompt)],
        return_tensors='pt',
    )

    text_device = _first_param_device(hf_model.get_input_embeddings())
    model_dtype = next(hf_model.parameters()).dtype
    feed = {
        'input_ids': inputs['input_ids'].to(device=text_device, dtype=torch.long),
        'attention_mask': inputs['attention_mask'].to(device=text_device),
        'pixel_values': inputs['pixel_values'].to(dtype=model_dtype),
        'image_grid_thw': inputs['image_grid_thw'].to(dtype=torch.long),
    }
    token_type_ids = inputs.get('mm_token_type_ids')
    if token_type_ids is not None:
        token_type_ids = token_type_ids.to(device=text_device, dtype=torch.long)
    else:
        token_type_ids = _build_mm_token_type_ids(feed['input_ids'], processor)

    state = torch.zeros(1, vla_config.state_dim, dtype=torch.float32)
    _save_tensor(save_dir / 'input_ids.pt', feed['input_ids'])
    _save_tensor(save_dir / 'attention_mask.pt', feed['attention_mask'])
    _save_tensor(save_dir / 'pixel_values.pt', inputs['pixel_values'].float())
    _save_tensor(save_dir / 'image_grid_thw.pt', feed['image_grid_thw'])
    _save_tensor(save_dir / 'state.pt', state)
    _save_tensor(save_dir / 'token_type_ids.pt', token_type_ids)

    with torch.no_grad():
        hf_prefix = _prepare_hf_qwen_prefix(
            hf_model,
            feed['input_ids'],
            feed['attention_mask'],
            feed['pixel_values'],
            feed['image_grid_thw'],
            token_type_ids,
        )
        hf_out = text_model(
            inputs_embeds=hf_prefix['inputs_embeds'],
            attention_mask=hf_prefix['attention_mask'],
            position_ids=hf_prefix['position_ids'],
            past_key_values=None,
            use_cache=True,
            return_dict=True,
            visual_pos_masks=hf_prefix['visual_pos_masks'],
            deepstack_visual_embeds=hf_prefix['deepstack_visual_embeds'],
        ).last_hidden_state.float()

    _save_tensor(save_dir / 'hf_prefix_output.pt', hf_out)
    _save_tensor(save_dir / 'hf_prefix_inputs_embeds.pt', hf_prefix['inputs_embeds'].float())
    _save_tensor(save_dir / 'hf_position_ids.pt', hf_prefix['position_ids'])

    if args.save_actions:
        _hf_action_stage(args, model_dir, hf_dtype, hf_device_map, max_memory, feed, state, token_type_ids, save_dir)


def _mg_stage(args) -> None:
    from swift.megatron.arguments import MegatronArguments
    from swift.megatron.model import get_mcore_model
    from swift.model.models.vla import VLAConfig

    save_dir = args.save_dir.expanduser().resolve()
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
        micro_batch_size=1,
        global_batch_size=1,
        tensor_model_parallel_size=args.mg_tp_size,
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

    device = torch.device(f'cuda:{mg_args.local_rank}') if torch.cuda.is_available() else torch.device('cpu')
    input_ids = _load_tensor(save_dir / 'input_ids.pt').to(device=device, dtype=torch.long)
    attention_mask = _load_tensor(save_dir / 'attention_mask.pt').to(device=device, dtype=torch.bool)
    pixel_values = _load_tensor(save_dir / 'pixel_values.pt').to(device=device, dtype=mg_dtype)
    image_grid_thw = _load_tensor(save_dir / 'image_grid_thw.pt').to(device=device, dtype=torch.long)
    state = _load_tensor(save_dir / 'state.pt').to(device=device, dtype=torch.float32)

    token_type_path = save_dir / 'token_type_ids.pt'
    token_type_ids = None
    if token_type_path.exists():
        token_type_ids = _load_tensor(token_type_path).to(device=device, dtype=torch.long)

    with torch.no_grad():
        mg_position_ids, mg_rope_deltas = mg_model._compute_qwen_position_ids(
            input_ids,
            image_grid_thw,
            attention_mask,
            token_type_ids,
        )
        mg_prefix_embs, mg_extra = mg_model._embed_prefix(
            input_ids,
            mg_position_ids,
            pixel_values,
            image_grid_thw,
        )
        prefix_attention_mask = mg_model._build_prefix_attention_mask(input_ids.shape[1], device)
        mg_out = mg_model._run_decoder(
            mg_model.language_model,
            input_ids=input_ids,
            position_ids=mg_position_ids,
            attention_mask=prefix_attention_mask,
            decoder_input=mg_prefix_embs,
            inference_context=None,
            extra_block_kwargs=mg_extra,
        ).transpose(0, 1).contiguous().float()

        mg_actions = None
        if args.save_actions:
            noise = _load_tensor(save_dir / 'noise.pt').to(device=device, dtype=torch.float32)
            mg_actions = mg_model.sample_actions(
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                state=state,
                token_type_ids=token_type_ids,
                attention_mask_2d=attention_mask,
                noise=noise,
                num_inference_steps=args.num_inference_steps,
            ).float()

    if torch.distributed.get_rank() == 0:
        _save_tensor(save_dir / 'mg_prefix_output.pt', mg_out)
        _save_tensor(save_dir / 'mg_prefix_inputs_embeds.pt', mg_prefix_embs.transpose(0, 1).contiguous().float())
        _save_tensor(save_dir / 'mg_position_ids.pt', mg_position_ids)
        if mg_rope_deltas is not None:
            _save_tensor(save_dir / 'mg_rope_deltas.pt', mg_rope_deltas)
        if mg_actions is not None:
            _save_tensor(save_dir / 'mg_actions.pt', mg_actions)
    torch.distributed.barrier()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def _compare_stage(args) -> dict:
    save_dir = args.save_dir.expanduser().resolve()
    hf_prefix = _load_tensor(save_dir / 'hf_prefix_output.pt').float()
    mg_prefix = _load_tensor(save_dir / 'mg_prefix_output.pt').float()
    prefix_abs_diff = (mg_prefix - hf_prefix).abs()

    report = {
        'model_dir': str(args.model_dir.expanduser().resolve()),
        'save_dir': str(save_dir),
        'label': args.label,
        'seed': args.seed,
        'prompt': args.prompt,
        'num_images': args.num_images,
        'image_size': args.image_size,
        'torch_dtype': args.torch_dtype,
        'vlm_attention_mode': args.vlm_attention_mode,
        'mg_tp_size': args.mg_tp_size,
        'prefix_shape': list(hf_prefix.shape),
        'prefix_stats': _tensor_stats(prefix_abs_diff, hf_prefix),
        'prefix_pass': None,
        'action_shape': None,
        'action_stats': None,
        'action_pass': None,
    }

    if args.prefix_max_abs_threshold is not None:
        report['prefix_pass'] = report['prefix_stats']['max_abs'] <= args.prefix_max_abs_threshold

    if args.save_actions:
        hf_actions = _load_tensor(save_dir / 'hf_actions.pt').float()
        mg_actions = _load_tensor(save_dir / 'mg_actions.pt').float()
        action_abs_diff = (mg_actions - hf_actions).abs()
        report['action_shape'] = list(hf_actions.shape)
        report['action_stats'] = _tensor_stats(action_abs_diff, hf_actions)
        if args.action_max_abs_threshold is not None:
            report['action_pass'] = report['action_stats']['max_abs'] <= args.action_max_abs_threshold

    pass_values = [value for value in (report['prefix_pass'], report['action_pass']) if value is not None]
    report['all_pass'] = all(pass_values) if pass_values else True

    report_path = save_dir / 'report.json'
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not report['all_pass']:
        raise SystemExit(1)
    return report


def _run_subprocess(cmd, env=None) -> None:
    print('Running:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def _orchestrate(args) -> None:
    save_dir = _resolve_save_dir(args)
    save_dir.mkdir(parents=True, exist_ok=True)
    args.save_dir = save_dir

    common = [
        '--model-dir',
        str(args.model_dir.expanduser().resolve()),
        '--save-dir',
        str(save_dir),
        '--label',
        args.label,
        '--prompt',
        args.prompt,
        '--num-images',
        str(args.num_images),
        '--image-size',
        str(args.image_size),
        '--seed',
        str(args.seed),
        '--torch-dtype',
        args.torch_dtype,
        '--vlm-attention-mode',
        args.vlm_attention_mode,
        '--mg-tp-size',
        str(args.mg_tp_size),
        '--hf-device-map',
        args.hf_device_map,
        '--hf-max-memory-gib-per-gpu',
        str(args.hf_max_memory_gib_per_gpu),
        '--num-inference-steps',
        str(args.num_inference_steps),
    ]
    if args.save_actions:
        common.append('--save-actions')
    if args.prefix_max_abs_threshold is not None:
        common += ['--prefix-max-abs-threshold', str(args.prefix_max_abs_threshold)]
    if args.action_max_abs_threshold is not None:
        common += ['--action-max-abs-threshold', str(args.action_max_abs_threshold)]

    python_cmd = [str(args.python_bin.expanduser()), str(Path(__file__).resolve()), '--stage', 'hf', *common]
    _run_subprocess(python_cmd, env=os.environ.copy())

    torchrun_cmd = [
        str(args.torchrun_bin.expanduser()),
        '--nproc_per_node',
        str(args.mg_tp_size),
        '--master_port',
        str(args.master_port),
        str(Path(__file__).resolve()),
        '--stage',
        'mg',
        *common,
    ]
    _run_subprocess(torchrun_cmd, env=os.environ.copy())

    _compare_stage(args)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Run a staged HF <-> Megatron parity check for Qwen3-VL-32B-backed VLA checkpoints.')
    parser.add_argument('--stage', choices=['hf', 'mg'], default=None)
    parser.add_argument('--model-dir', type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--save-dir', type=Path, default=None)
    parser.add_argument('--label', default='qwen3_vla_32b')
    parser.add_argument('--prompt', default='pick up the blue block')
    parser.add_argument('--num-images', type=int, default=3)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--torch-dtype', choices=['bfloat16', 'float32'], default='bfloat16')
    parser.add_argument('--vlm-attention-mode', choices=['bidirectional', 'causal'], default='bidirectional')
    parser.add_argument('--save-actions', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--num-inference-steps', type=int, default=1)
    parser.add_argument('--mg-tp-size', type=int, default=8)
    parser.add_argument('--hf-device-map', default='auto')
    parser.add_argument('--hf-max-memory-gib-per-gpu', type=int, default=72)
    parser.add_argument('--python-bin', type=Path, default=DEFAULT_PYTHON)
    parser.add_argument('--torchrun-bin', type=Path, default=DEFAULT_TORCHRUN)
    parser.add_argument('--master-port', type=int, default=29618)
    parser.add_argument('--prefix-max-abs-threshold', type=float, default=None)
    parser.add_argument('--action-max-abs-threshold', type=float, default=None)
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.stage is None:
        _orchestrate(args)
    elif args.stage == 'hf':
        _hf_stage(args)
    elif args.stage == 'mg':
        _mg_stage(args)
    else:
        raise ValueError(f'Unsupported stage: {args.stage}')


if __name__ == '__main__':
    main()
