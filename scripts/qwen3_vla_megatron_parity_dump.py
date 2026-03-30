#!/usr/bin/env python3
import argparse
import copy
import json
import os
import random
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image
from transformers import PretrainedConfig

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

from swift.megatron.arguments import MegatronArguments
from swift.megatron.model import get_mcore_model
from swift.model import get_model_processor
from swift.model.models.vla import VLAConfig


class _TensorLoader:

    def __init__(self, tensor):
        self.tensor = tensor

    def load(self):
        return self.tensor


def _build_qwen_prompt(processor, num_images: int, prompt: str) -> str:
    image_token = getattr(processor, 'image_token', '<|image_pad|>')
    vision_start_token = getattr(processor, 'vision_start_token', '<|vision_start|>')
    vision_end_token = getattr(processor, 'vision_end_token', '<|vision_end|>')
    return '\n'.join([f'{vision_start_token}{image_token}{vision_end_token}' for _ in range(num_images)] + [prompt])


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
        if mask.any():
            stats[f'max_rel_ref_ge_{thr}'] = float(rel[mask].max().item())
        else:
            stats[f'max_rel_ref_ge_{thr}'] = None
    return stats


def _save_tensor(path: Path, tensor: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor.detach().cpu().float(), path)


def main():
    parser = argparse.ArgumentParser(description='Dump Qwen3-VL VLA HF/Megatron parity tensors for reuse.')
    parser.add_argument('--model-dir', default='/mnt/starvla_workspace/checkpoints/Qwen3-VL-4B-Instruct')
    parser.add_argument('--output-root', default='artifacts/qwen3_vla_parity')
    parser.add_argument('--label', default='production')
    parser.add_argument('--prompt', default='pick up the blue block')
    parser.add_argument('--num-images', type=int, default=3)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--save-actions', action='store_true')
    parser.add_argument('--num-inference-steps', type=int, default=1)
    args = parser.parse_args()

    seed = args.seed
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    model_dir = str(Path(args.model_dir).resolve())
    output_root = Path(args.output_root).resolve()
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_dir = output_root / f'{args.label}_{timestamp}'
    save_dir.mkdir(parents=True, exist_ok=True)

    config_dict = PretrainedConfig.get_config_dict(model_dir)[0]
    hf_config = VLAConfig.from_base_model_config_dict(copy.deepcopy(config_dict), base_model_name_or_path=model_dir)

    hf_model, processor = get_model_processor(
        model_dir,
        model_type='vla',
        torch_dtype=torch.bfloat16,
        device_map='cuda:0',
    )
    hf_model.eval()
    hf_model.config.vlm_attention_mode = 'bidirectional'
    hf_model._set_qwen_text_is_causal(hf_model.vlm_language_model, False)
    hf_model.vlm_language_model.config._attn_implementation = 'eager'

    images = [Image.new('RGB', (args.image_size, args.image_size), color=(i * 30, i * 20, i * 10))
              for i in range(args.num_images)]
    inputs = processor(
        images=images,
        text=[_build_qwen_prompt(processor, len(images), args.prompt)],
        return_tensors='pt',
    )
    device = next(hf_model.parameters()).device
    feed = {
        'input_ids': inputs['input_ids'].to(device),
        'attention_mask': inputs['attention_mask'].to(device),
        'pixel_values': inputs['pixel_values'].to(device=device, dtype=next(hf_model.parameters()).dtype),
        'image_grid_thw': inputs['image_grid_thw'].to(device),
        'token_type_ids': inputs.get('mm_token_type_ids'),
    }
    if feed['token_type_ids'] is not None:
        feed['token_type_ids'] = feed['token_type_ids'].to(device)
    else:
        del feed['token_type_ids']

    args_mg = MegatronArguments(
        model=model_dir,
        model_type='vla',
        torch_dtype=torch.bfloat16,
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
    )
    mg_model = get_mcore_model(args_mg, hf_config)[0]
    mg_model.eval()
    mg_model.hf_config.vlm_attention_mode = 'bidirectional'

    bridge = args_mg.megatron_model_meta.bridge_cls(args_mg)
    bridge.config = mg_model.config
    bridge._disable_tqdm = True
    state_dict = {k: _TensorLoader(v) for k, v in hf_model.state_dict().items()}
    list(bridge._convert([mg_model], state_dict, '', True, 'Loading: '))
    del state_dict
    mg_model.to(device='cuda:0', dtype=torch.bfloat16)

    with torch.no_grad():
        hf_prefix = hf_model._prepare_qwen_prefix(
            feed['input_ids'],
            feed['attention_mask'],
            feed['pixel_values'],
            feed['image_grid_thw'],
            feed.get('token_type_ids'),
        )
        hf_out = hf_model.vlm_language_model(
            inputs_embeds=hf_prefix['inputs_embeds'],
            attention_mask=hf_prefix['attention_mask'],
            position_ids=hf_prefix['position_ids'],
            past_key_values=None,
            use_cache=True,
            return_dict=True,
            visual_pos_masks=hf_prefix['visual_pos_masks'],
            deepstack_visual_embeds=hf_prefix['deepstack_visual_embeds'],
        ).last_hidden_state.float()

        mg_position_ids, mg_rope_deltas = mg_model._compute_qwen_position_ids(
            feed['input_ids'],
            feed['image_grid_thw'],
            feed['attention_mask'].to(dtype=torch.bool),
            feed.get('token_type_ids'),
        )
        mg_prefix_embs, mg_extra = mg_model._embed_prefix(
            feed['input_ids'],
            mg_position_ids,
            feed['pixel_values'],
            feed['image_grid_thw'],
        )
        mg_prefix_embs = mg_prefix_embs.transpose(0, 1).contiguous()
        prefix_attention_mask = mg_model._build_prefix_attention_mask(feed['input_ids'].shape[1], device)
        mg_out = mg_model._run_decoder(
            mg_model.language_model,
            input_ids=feed['input_ids'],
            position_ids=mg_position_ids,
            attention_mask=prefix_attention_mask,
            decoder_input=mg_prefix_embs.transpose(0, 1).contiguous(),
            inference_context=None,
            extra_block_kwargs=mg_extra,
        ).transpose(0, 1).contiguous().float()

    prefix_abs_diff = (mg_out - hf_out).abs()
    metadata = {
        'label': args.label,
        'model_dir': model_dir,
        'seed': seed,
        'prompt': args.prompt,
        'num_images': args.num_images,
        'image_size': args.image_size,
        'save_dir': str(save_dir),
        'prefix_shape': list(hf_out.shape),
        'prefix_stats': _tensor_stats(prefix_abs_diff, hf_out),
    }

    _save_tensor(save_dir / 'hf_prefix_output.pt', hf_out)
    _save_tensor(save_dir / 'mg_prefix_output.pt', mg_out)
    _save_tensor(save_dir / 'prefix_abs_diff.pt', prefix_abs_diff)
    _save_tensor(save_dir / 'hf_prefix_inputs_embeds.pt', hf_prefix['inputs_embeds'])
    _save_tensor(save_dir / 'mg_prefix_inputs_embeds.pt', mg_prefix_embs)
    _save_tensor(save_dir / 'hf_position_ids.pt', hf_prefix['position_ids'])
    _save_tensor(save_dir / 'mg_position_ids.pt', mg_position_ids)
    if mg_rope_deltas is not None:
        _save_tensor(save_dir / 'mg_rope_deltas.pt', mg_rope_deltas)

    if args.save_actions:
        action_state = torch.zeros(1, hf_model.config.state_dim, device=device, dtype=torch.float32)
        torch.manual_seed(seed + args.num_inference_steps)
        noise = torch.randn(
            1,
            hf_model.config.action_horizon,
            hf_model.config.action_dim,
            device=device,
            dtype=torch.float32,
        )
        with torch.no_grad():
            hf_actions = hf_model.sample_actions(
                input_ids=feed['input_ids'],
                attention_mask=feed['attention_mask'],
                pixel_values=feed['pixel_values'],
                image_grid_thw=feed['image_grid_thw'],
                state=action_state,
                token_type_ids=feed.get('token_type_ids'),
                noise=noise,
                num_inference_steps=args.num_inference_steps,
            ).float()
            mg_actions = mg_model.sample_actions(
                input_ids=feed['input_ids'],
                pixel_values=feed['pixel_values'],
                image_grid_thw=feed['image_grid_thw'],
                state=action_state,
                token_type_ids=feed.get('token_type_ids'),
                attention_mask_2d=feed['attention_mask'].to(dtype=torch.bool),
                noise=noise,
                num_inference_steps=args.num_inference_steps,
            ).float()
        action_abs_diff = (mg_actions - hf_actions).abs()
        metadata['action_shape'] = list(hf_actions.shape)
        metadata['num_inference_steps'] = args.num_inference_steps
        metadata['action_stats'] = _tensor_stats(action_abs_diff, hf_actions)
        _save_tensor(save_dir / 'hf_actions.pt', hf_actions)
        _save_tensor(save_dir / 'mg_actions.pt', mg_actions)
        _save_tensor(save_dir / 'action_abs_diff.pt', action_abs_diff)

    (save_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
