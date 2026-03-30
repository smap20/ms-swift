#!/usr/bin/env python3
import argparse
import copy
import json
import random
from pathlib import Path

import torch
import torch.distributed as dist
from megatron.core.utils import WrappedTensor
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


def _save_tensor(path: Path, tensor: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor.detach().cpu().float(), path)


def _run_local_decoder(model, *, input_ids, position_ids, attention_mask, decoder_input, inference_context,
                       extra_block_kwargs=None):
    original_post_process = model.post_process
    try:
        model.post_process = False
        return model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            decoder_input=decoder_input,
            inference_context=inference_context,
            packed_seq_params=None,
            extra_block_kwargs=extra_block_kwargs,
            runtime_gather_output=False,
        )
    finally:
        model.post_process = original_post_process


def _run_full_prefix_with_boundary(language_model, *, input_ids, position_ids, attention_mask, decoder_input,
                                   inference_context, extra_block_kwargs, boundary_layer_idx: int):
    hidden_states, rotary_pos_emb, rotary_pos_cos, rotary_pos_sin, sequence_len_offset = language_model._preprocess(
        input_ids=input_ids,
        position_ids=position_ids,
        decoder_input=decoder_input,
        inference_context=inference_context,
        packed_seq_params=None,
    )
    if isinstance(hidden_states, WrappedTensor):
        hidden_states = hidden_states.unwrap()
    decoder_rotary_pos_emb = rotary_pos_emb
    boundary_output = None
    visual_pos_masks = None if extra_block_kwargs is None else extra_block_kwargs.get('visual_pos_masks')
    deepstack_visual_embeds = None if extra_block_kwargs is None else extra_block_kwargs.get('deepstack_visual_embeds')

    for layer in language_model.decoder.layers:
        hidden_states, _ = layer(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            context=None,
            context_mask=None,
            rotary_pos_emb=decoder_rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            attention_bias=None,
            inference_context=inference_context,
            packed_seq_params=None,
            sequence_len_offset=sequence_len_offset,
        )
        layer_number = layer.layer_number - 1
        if deepstack_visual_embeds is not None and layer_number in range(len(deepstack_visual_embeds)):
            hidden_states = language_model.decoder._deepstack_process(
                hidden_states,
                visual_pos_masks,
                deepstack_visual_embeds[layer_number],
            )
        if layer_number == boundary_layer_idx:
            boundary_output = hidden_states.detach().clone()

    if language_model.decoder.final_layernorm is not None:
        hidden_states = language_model.decoder.final_layernorm(hidden_states)

    if boundary_output is None:
        raise ValueError(f'Failed to capture boundary layer {boundary_layer_idx}.')
    return boundary_output, hidden_states


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--tp-size', type=int, default=1)
    parser.add_argument('--pp-size', type=int, required=True)
    parser.add_argument('--torch-dtype', choices=['bfloat16', 'float32'], default='bfloat16')
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--prompt', default='pick up the blue block')
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()

    from megatron.core.inference.contexts import StaticInferenceContext
    from swift.megatron.arguments import MegatronArguments
    from swift.megatron.model import get_mcore_model
    from swift.model import get_processor
    from swift.model.models.vla import VLAConfig

    _set_seed(args.seed)

    dtype = {'bfloat16': torch.bfloat16, 'float32': torch.float32}[args.torch_dtype]
    model_dir = str(args.model_dir.expanduser().resolve())
    config_dict = PretrainedConfig.get_config_dict(model_dir)[0]
    hf_config = VLAConfig.from_base_model_config_dict(copy.deepcopy(config_dict), base_model_name_or_path=model_dir)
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
        micro_batch_size=1,
        global_batch_size=1,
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

    device = torch.device(f'cuda:{mg_args.local_rank}')
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    processor = get_processor(model_dir, model_type='vla')
    images = [Image.new('RGB', (args.image_size, args.image_size), color=(i * 30, i * 20, i * 10)) for i in range(3)]
    batch = processor(
        images=images,
        text=[_build_prompt(processor, len(images), args.prompt)],
        return_tensors='pt',
    )
    input_ids = batch['input_ids'].to(device=device, dtype=torch.long)
    pixel_values = batch['pixel_values'].to(device=device, dtype=dtype)
    image_grid_thw = batch['image_grid_thw'].to(device=device, dtype=torch.long)
    token_type_ids = batch.get('mm_token_type_ids')
    if token_type_ids is not None:
        token_type_ids = token_type_ids.to(device=device, dtype=torch.long)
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
        position_ids = torch.empty((3, input_ids.shape[0], input_ids.shape[1]), device=device, dtype=torch.long)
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
    inference_context = StaticInferenceContext(max_batch_size=input_ids.shape[0], max_sequence_length=prefix_len)

    language_layers = [layer.layer_number - 1 for layer in mg_model.language_model.decoder.layers]
    summary = {
        'rank': dist.get_rank(),
        'tp_size': args.tp_size,
        'pp_size': args.pp_size,
        'language_layers': language_layers,
        'pre_process': bool(mg_model.language_model.pre_process),
        'post_process': bool(mg_model.language_model.post_process),
    }

    if args.pp_size == 1:
        boundary_layer_idx = mg_model.config.num_layers // 2 - 1
        boundary, final_hidden = _run_full_prefix_with_boundary(
            mg_model.language_model,
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=prefix_attention_mask,
            decoder_input=prefix_input,
            inference_context=inference_context,
            extra_block_kwargs=extra_block_kwargs,
            boundary_layer_idx=boundary_layer_idx,
        )
        _save_tensor(output_dir / 'boundary_rank0.pt', boundary.transpose(0, 1).contiguous())
        _save_tensor(output_dir / 'final_rank0.pt', final_hidden.transpose(0, 1).contiguous())
        summary['boundary_shape'] = list(boundary.shape)
        summary['final_shape'] = list(final_hidden.shape)
    elif args.pp_size == 2:
        if dist.get_rank() == 0:
            local_output = _run_local_decoder(
                mg_model.language_model,
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=prefix_attention_mask,
                decoder_input=prefix_input,
                inference_context=inference_context,
                extra_block_kwargs=extra_block_kwargs,
            )
            _save_tensor(output_dir / 'boundary_rank0.pt', local_output.transpose(0, 1).contiguous())
            summary['boundary_shape'] = list(local_output.shape)
            dist.broadcast(local_output, src=0)
        else:
            boundary = torch.empty((prefix_len, input_ids.shape[0], mg_model.config.hidden_size),
                                   device=device,
                                   dtype=dtype)
            dist.broadcast(boundary, src=0)
            mg_model.language_model.set_input_tensor(boundary)
            final_hidden = _run_local_decoder(
                mg_model.language_model,
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=prefix_attention_mask,
                decoder_input=None,
                inference_context=StaticInferenceContext(
                    max_batch_size=input_ids.shape[0], max_sequence_length=prefix_len),
                extra_block_kwargs=extra_block_kwargs,
            )
            _save_tensor(output_dir / 'final_rank1.pt', final_hidden.transpose(0, 1).contiguous())
            summary['final_shape'] = list(final_hidden.shape)
    else:
        raise NotImplementedError('This debug script only supports PP=1 or PP=2.')

    (output_dir / f'summary_rank{dist.get_rank()}.json').write_text(json.dumps(summary, indent=2))
    dist.barrier()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
