#!/usr/bin/env python3
import argparse
import copy
import json
import os
import random
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image
from transformers import PretrainedConfig


def _build_prompt(processor, num_images: int, prompt: str) -> str:
    image_token = getattr(processor, 'image_token', '<|image_pad|>')
    vision_start_token = getattr(processor, 'vision_start_token', '<|vision_start|>')
    vision_end_token = getattr(processor, 'vision_end_token', '<|vision_end|>')
    return '\n'.join([f'{vision_start_token}{image_token}{vision_end_token}' for _ in range(num_images)] + [prompt])


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _load_noise(path: Path, shape, device: torch.device) -> torch.Tensor:
    noise = torch.load(path, map_location='cpu', weights_only=False)
    if list(noise.shape) != list(shape):
        raise ValueError(f'Noise shape mismatch: expected {list(shape)}, got {list(noise.shape)}')
    return noise.to(device=device, dtype=torch.float32)


def _build_repeated_batch(processor, batch_size: int, image_size: int, prompt: str, model_dtype: torch.dtype, device):
    images = [Image.new('RGB', (image_size, image_size), color=(i * 30, i * 20, i * 10)) for i in range(3)]
    inputs = processor(
        images=images,
        text=[_build_prompt(processor, len(images), prompt)],
        return_tensors='pt',
    )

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--tp-size', type=int, default=1)
    parser.add_argument('--pp-size', type=int, default=2)
    parser.add_argument('--torch-dtype', choices=['bfloat16', 'float32'], default='bfloat16')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--prompt', default='pick up the blue block')
    parser.add_argument('--num-inference-steps', type=int, default=1)
    parser.add_argument('--action-route-mode', choices=['expert', 'shared_backbone_mlp'], default='expert')
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--load-noise-path', type=Path, default=None)
    parser.add_argument('--save-noise-path', type=Path, default=None)
    parser.add_argument('--save-actions-path', type=Path, default=None)
    parser.add_argument('--save-summary-path', type=Path, default=None)
    parser.add_argument('--save-prefix-output-path', type=Path, default=None)
    args = parser.parse_args()

    # Keep math mode and RNG initialization identical across save/load-noise runs.
    _set_seed(args.seed)

    from megatron.core.inference.contexts import StaticInferenceContext
    from swift.megatron.arguments import MegatronArguments
    from swift.megatron.model import get_mcore_model
    from swift.model import get_processor
    from swift.model.models.vla import VLAConfig

    dtype = {'bfloat16': torch.bfloat16, 'float32': torch.float32}[args.torch_dtype]
    model_dir = str(args.model_dir.expanduser().resolve())
    config_dict = PretrainedConfig.get_config_dict(model_dir)[0]
    hf_config = VLAConfig.from_base_model_config_dict(copy.deepcopy(config_dict), base_model_name_or_path=model_dir)
    hf_config.action_route_mode = args.action_route_mode
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    data_parallel_size = max(1, world_size // (args.tp_size * args.pp_size))
    mg_args = MegatronArguments(
        model=model_dir,
        model_type='vla',
        torch_dtype=dtype,
        attention_backend='local',
        padding_free=False,
        use_cpu_initialization=False,
        no_save_optim=True,
        no_save_rng=True,
        no_load_optim=True,
        no_load_rng=True,
        finetune=True,
        micro_batch_size=args.batch_size,
        global_batch_size=args.batch_size * data_parallel_size,
        tensor_model_parallel_size=args.tp_size,
        pipeline_model_parallel_size=args.pp_size,
        context_parallel_size=1,
        sequence_parallel=False,
    )
    mg_model = get_mcore_model(mg_args, hf_config)[0]
    mg_model.eval()

    bridge = mg_args.megatron_model_meta.bridge_cls(mg_args)
    bridge.config = mg_model.config
    bridge._disable_tqdm = True
    bridge.load_weights([mg_model], model_dir)

    local_rank = dist.get_rank()
    language_layers = [layer.layer_number - 1 for layer in mg_model.language_model.decoder.layers]
    action_layers = [layer.layer_number - 1 for layer in mg_model.action_expert.decoder.layers]
    info = {
        'rank': local_rank,
        'language_layers': language_layers,
        'action_layers': action_layers,
        'same_partition': language_layers == action_layers,
        'pre_process': bool(mg_model.pre_process),
        'post_process': bool(mg_model.post_process),
    }
    print(json.dumps(info), flush=True)
    assert language_layers == action_layers, info

    processor = get_processor(model_dir, model_type='vla')
    device = torch.device(f'cuda:{mg_args.local_rank}')
    batch = _build_repeated_batch(processor, args.batch_size, args.image_size, args.prompt, dtype, device)
    input_ids = batch['input_ids']
    pixel_values = batch['pixel_values']
    image_grid_thw = batch['image_grid_thw']
    state = torch.zeros((args.batch_size, hf_config.state_dim), device=device, dtype=torch.float32)
    token_type_ids = batch.get('token_type_ids')

    noise_shape = (args.batch_size, hf_config.action_horizon, hf_config.action_dim)
    if args.load_noise_path is not None:
        noise = _load_noise(args.load_noise_path.expanduser().resolve(), noise_shape, device)
    else:
        noise = torch.empty(noise_shape, device=device, dtype=torch.float32)
        if local_rank == 0:
            noise.copy_(torch.randn(noise_shape, device=device, dtype=torch.float32))
        if dist.is_initialized():
            dist.broadcast(noise, src=0)
    if local_rank == 0 and args.save_noise_path is not None:
        args.save_noise_path.expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        torch.save(noise.detach().cpu(), args.save_noise_path.expanduser().resolve())

    with torch.no_grad():
        actions = mg_model.sample_actions(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            state=state,
            token_type_ids=token_type_ids,
            noise=noise,
            num_inference_steps=args.num_inference_steps,
        )
    summary = {
        'rank': local_rank,
        'seed': args.seed,
        'tp_size': args.tp_size,
        'pp_size': args.pp_size,
        'batch_size': args.batch_size,
        'action_route_mode': args.action_route_mode,
        'actions_shape': list(actions.shape),
        'actions_mean': float(actions.mean().item()),
        'actions_std': float(actions.std().item()),
    }
    print(json.dumps(summary), flush=True)
    if args.save_prefix_output_path is not None:
        pad_token_id = getattr(hf_config, 'pad_token_id', None)
        if pad_token_id is None:
            attention_mask_2d = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask_2d = input_ids.ne(pad_token_id)
        if mg_model._is_pipeline_first_stage(mg_model.language_model):
            position_ids, _ = mg_model._compute_qwen_position_ids(
                input_ids,
                image_grid_thw,
                attention_mask_2d,
                token_type_ids,
            )
        else:
            position_ids = torch.empty((3, input_ids.shape[0], input_ids.shape[1]),
                                       device=input_ids.device,
                                       dtype=torch.long)
        position_ids = mg_model._broadcast_pipeline_tensor(position_ids, 0)
        prefix_len = input_ids.shape[1]
        prefix_input = None
        extra_block_kwargs = None
        if mg_model._is_pipeline_first_stage(mg_model.language_model):
            prefix_input, extra_block_kwargs = mg_model._embed_prefix(
                input_ids,
                position_ids,
                pixel_values,
                image_grid_thw,
            )
        extra_block_kwargs = mg_model._broadcast_prefix_block_kwargs(extra_block_kwargs, prefix_len, input_ids.shape[0])
        prefix_attention_mask = mg_model._build_prefix_attention_mask(prefix_len, input_ids.device)
        prefix_output = mg_model._run_decoder(
            mg_model.language_model,
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=prefix_attention_mask,
            decoder_input=prefix_input,
            inference_context=StaticInferenceContext(max_batch_size=input_ids.shape[0], max_sequence_length=prefix_len),
            extra_block_kwargs=extra_block_kwargs,
        )
        if args.pp_size > 1:
            prefix_output = mg_model._broadcast_optional_pipeline_tensor(prefix_output, args.pp_size - 1)
        if local_rank == 0 and prefix_output is not None:
            args.save_prefix_output_path.expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
            torch.save(prefix_output.transpose(0, 1).contiguous().detach().cpu(),
                       args.save_prefix_output_path.expanduser().resolve())
    if local_rank == 0 and args.save_actions_path is not None:
        args.save_actions_path.expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        torch.save(actions.detach().cpu(), args.save_actions_path.expanduser().resolve())
    if local_rank == 0 and args.save_summary_path is not None:
        args.save_summary_path.expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        args.save_summary_path.expanduser().resolve().write_text(json.dumps(summary, indent=2))
    dist.barrier()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
