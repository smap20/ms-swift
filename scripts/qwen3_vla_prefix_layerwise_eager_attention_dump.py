#!/usr/bin/env python3
import argparse
import copy
import json
import os
import random
from datetime import datetime
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import PretrainedConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import eager_attention_forward

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
os.environ.setdefault('MASTER_PORT', '29572')
os.environ.setdefault('RANK', '0')
os.environ.setdefault('LOCAL_RANK', '0')
os.environ.setdefault('WORLD_SIZE', '1')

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
    diff = diff.detach().float().reshape(-1)
    ref = ref.detach().float().reshape(-1).abs()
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


def _save_tensor(path: Path, tensor: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor.detach().cpu(), path)


def _to_hf_attention_mask(attention_mask: torch.Tensor | None, device: torch.device) -> torch.Tensor | None:
    if attention_mask is None:
        return None
    if attention_mask.dtype == torch.bool:
        if not bool(attention_mask.any().item()):
            return None
        out = torch.zeros(attention_mask.shape, dtype=torch.float32, device=device)
        out.masked_fill_(attention_mask.to(device=device), torch.finfo(torch.float32).min)
        return out
    if not torch.is_floating_point(attention_mask):
        return attention_mask.to(device=device, dtype=torch.float32)
    attention_mask = attention_mask.to(device=device)
    if attention_mask.numel() == 0 or float(attention_mask.abs().max().item()) == 0.0:
        return None
    return attention_mask.to(dtype=torch.float32)


def _patch_core_attention_with_hf_eager(mg_model, hf_model) -> None:
    mg_layers = mg_model.language_model.decoder.layers
    hf_layers = hf_model.vlm_language_model.layers
    if len(mg_layers) != len(hf_layers):
        raise ValueError(f'Layer count mismatch: megatron={len(mg_layers)}, hf={len(hf_layers)}')

    def _make_forward(hf_attn):

        def forward(self, query, key, value, attention_mask, attn_mask_type=None, attention_bias=None,
                    packed_seq_params=None):
            if attention_bias is not None:
                raise NotImplementedError('This eager-attention parity probe does not support `attention_bias`.')
            if packed_seq_params is not None:
                raise NotImplementedError('This eager-attention parity probe does not support packed sequences.')

            hf_query = query.permute(1, 2, 0, 3).contiguous()
            hf_key = key.permute(1, 2, 0, 3).contiguous()
            hf_value = value.permute(1, 2, 0, 3).contiguous()
            hf_attention_mask = _to_hf_attention_mask(attention_mask, hf_query.device)
            attn_output, _ = eager_attention_forward(
                hf_attn,
                hf_query,
                hf_key,
                hf_value,
                attention_mask=hf_attention_mask,
                scaling=hf_attn.scaling,
                dropout=0.0,
            )
            return attn_output.reshape(attn_output.shape[0], attn_output.shape[1], -1).transpose(0, 1).contiguous()

        return forward

    for mg_layer, hf_layer in zip(mg_layers, hf_layers):
        mg_layer.self_attention.core_attention.forward = MethodType(
            _make_forward(hf_layer.self_attn),
            mg_layer.self_attention.core_attention,
        )


def _patch_manual_separate_qkv(mg_model) -> None:

    def _make_get_query_key_value_tensors(attn):

        def get_query_key_value_tensors(self, hidden_states, key_value_states=None, split_qkv=True):
            assert key_value_states is None
            assert split_qkv, 'manual separate-qkv patch only supports split_qkv=True'

            hidden_states_bsh = hidden_states.transpose(0, 1).contiguous()
            num_query_groups = self.num_query_groups_per_partition
            num_attention_heads = self.num_attention_heads_per_partition
            head_dim = self.hidden_size_per_attention_head
            q_dim = (num_attention_heads // num_query_groups) * head_dim
            k_dim = head_dim
            v_dim = head_dim

            packed_weight = self.linear_qkv.weight.view(num_query_groups, q_dim + k_dim + v_dim, -1)
            q_weight = packed_weight[:, :q_dim, :].reshape(-1, packed_weight.shape[-1]).contiguous()
            k_weight = packed_weight[:, q_dim:q_dim + k_dim, :].reshape(-1, packed_weight.shape[-1]).contiguous()
            v_weight = packed_weight[:, q_dim + k_dim:, :].reshape(-1, packed_weight.shape[-1]).contiguous()

            q_bias = k_bias = v_bias = None
            if getattr(self.linear_qkv, 'bias', None) is not None:
                packed_bias = self.linear_qkv.bias.view(num_query_groups, q_dim + k_dim + v_dim)
                q_bias = packed_bias[:, :q_dim].reshape(-1).contiguous()
                k_bias = packed_bias[:, q_dim:q_dim + k_dim].reshape(-1).contiguous()
                v_bias = packed_bias[:, q_dim + k_dim:].reshape(-1).contiguous()

            query = F.linear(hidden_states_bsh, q_weight, q_bias)
            key = F.linear(hidden_states_bsh, k_weight, k_bias)
            value = F.linear(hidden_states_bsh, v_weight, v_bias)

            query = query.view(query.shape[0], query.shape[1], num_attention_heads, head_dim).transpose(
                0, 1).contiguous()
            key = key.view(key.shape[0], key.shape[1], num_query_groups, head_dim).transpose(0, 1).contiguous()
            value = value.view(value.shape[0], value.shape[1], num_query_groups, head_dim).transpose(
                0, 1).contiguous()

            if self.q_layernorm is not None:
                query = self.q_layernorm(query)
            if self.k_layernorm is not None:
                key = self.k_layernorm(key)
            return query, key, value

        return get_query_key_value_tensors

    for layer in mg_model.language_model.decoder.layers:
        layer.self_attention.get_query_key_value_tensors = MethodType(
            _make_get_query_key_value_tensors(layer.self_attention),
            layer.self_attention,
        )


def _capture_hf_layer_tensors(hf_model, hf_prefix: dict) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
    layer_inputs = {}
    layer_outputs = {}
    handles = []

    for idx, layer in enumerate(hf_model.vlm_language_model.layers):

        def _make_pre_hook(layer_idx: int):

            def pre_hook(_module, inputs):
                layer_inputs[layer_idx] = inputs[0].detach().clone()

            return pre_hook

        def _make_forward_hook(layer_idx: int):

            def forward_hook(_module, _inputs, outputs):
                hidden_states = outputs[0] if isinstance(outputs, tuple) else outputs
                layer_outputs[layer_idx] = hidden_states.detach().clone()

            return forward_hook

        handles.append(layer.register_forward_pre_hook(_make_pre_hook(idx)))
        handles.append(layer.register_forward_hook(_make_forward_hook(idx)))

    with torch.no_grad():
        hf_outputs = hf_model.vlm_language_model(
            inputs_embeds=hf_prefix['inputs_embeds'],
            attention_mask=hf_prefix['attention_mask'],
            position_ids=hf_prefix['position_ids'],
            past_key_values=None,
            use_cache=False,
            return_dict=True,
            output_hidden_states=True,
            visual_pos_masks=hf_prefix['visual_pos_masks'],
            deepstack_visual_embeds=hf_prefix['deepstack_visual_embeds'],
        )

    for handle in handles:
        handle.remove()

    ordered_inputs = [layer_inputs[idx] for idx in range(len(hf_model.vlm_language_model.layers))]
    ordered_outputs = [layer_outputs[idx] for idx in range(len(hf_model.vlm_language_model.layers))]
    return ordered_inputs, ordered_outputs, hf_outputs.last_hidden_state


def main():
    parser = argparse.ArgumentParser(
        description='Dump per-layer HF/Megatron parity for eager-attention VLA decoder ablations.')
    parser.add_argument('--model-dir', default='/mnt/starvla_workspace/checkpoints/Qwen3-VL-4B-Instruct')
    parser.add_argument('--output-root', default='artifacts/qwen3_vla_parity')
    parser.add_argument('--label', default='prefix_fused_qkv_eager_attention_fused_mlp')
    parser.add_argument('--prompt', default='pick up the blue block')
    parser.add_argument('--num-images', type=int, default=3)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--max-layers', type=int, default=None)
    parser.add_argument('--vlm-attention-mode', choices=['bidirectional', 'causal'], default='bidirectional')
    parser.add_argument('--manual-separate-qkv', action='store_true')
    args = parser.parse_args()

    seed = args.seed
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    model_dir = str(Path(args.model_dir).resolve())
    output_root = Path(args.output_root).resolve()
    save_dir = output_root / f'{args.label}_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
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
    hf_model.config.vlm_attention_mode = args.vlm_attention_mode
    hf_model._set_qwen_text_is_causal(hf_model.vlm_language_model, args.vlm_attention_mode == 'causal')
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
    mg_model.hf_config.vlm_attention_mode = args.vlm_attention_mode

    bridge = args_mg.megatron_model_meta.bridge_cls(args_mg)
    bridge.config = mg_model.config
    bridge._disable_tqdm = True
    state_dict = {k: _TensorLoader(v) for k, v in hf_model.state_dict().items()}
    list(bridge._convert([mg_model], state_dict, '', True, 'Loading: '))
    del state_dict
    mg_model.to(device='cuda:0', dtype=torch.bfloat16)
    if args.manual_separate_qkv:
        _patch_manual_separate_qkv(mg_model)
    _patch_core_attention_with_hf_eager(mg_model, hf_model)

    with torch.no_grad():
        hf_prefix = hf_model._prepare_qwen_prefix(
            feed['input_ids'],
            feed['attention_mask'],
            feed['pixel_values'],
            feed['image_grid_thw'],
            feed.get('token_type_ids'),
        )
        hf_layer_inputs, hf_layer_outputs, hf_final_hidden = _capture_hf_layer_tensors(hf_model, hf_prefix)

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
        prefix_attention_mask = mg_model._build_prefix_attention_mask(feed['input_ids'].shape[1], device)
        hidden_states, rotary_pos_emb, rotary_pos_cos, rotary_pos_sin, sequence_len_offset = mg_model.language_model._preprocess(
            input_ids=feed['input_ids'],
            position_ids=mg_position_ids,
            decoder_input=mg_prefix_embs,
            inference_context=None,
            packed_seq_params=None,
        )
        context = None

        num_layers = len(mg_model.language_model.decoder.layers)
        if args.max_layers is not None:
            num_layers = min(num_layers, args.max_layers)

        input_diff = (mg_prefix_embs.transpose(0, 1).contiguous() - hf_prefix['inputs_embeds']).abs()
        metadata = {
            'label': args.label,
            'model_dir': model_dir,
            'seed': seed,
            'prompt': args.prompt,
            'num_images': args.num_images,
            'image_size': args.image_size,
            'vlm_attention_mode': args.vlm_attention_mode,
            'manual_separate_qkv': args.manual_separate_qkv,
            'num_layers_total': len(mg_model.language_model.decoder.layers),
            'num_layers_run': num_layers,
            'save_dir': str(save_dir),
            'input_embed_shape': list(hf_prefix['inputs_embeds'].shape),
            'input_embed_stats': _tensor_stats(input_diff, hf_prefix['inputs_embeds']),
            'layers': [],
        }

        _save_tensor(save_dir / 'hf_inputs_embeds.pt', hf_prefix['inputs_embeds'])
        _save_tensor(save_dir / 'mg_inputs_embeds.pt', mg_prefix_embs.transpose(0, 1).contiguous())
        _save_tensor(save_dir / 'input_embed_abs_diff.pt', input_diff)
        _save_tensor(save_dir / 'hf_position_ids.pt', hf_prefix['position_ids'])
        _save_tensor(save_dir / 'mg_position_ids.pt', mg_position_ids)
        _save_tensor(save_dir / 'prefix_attention_mask.pt', prefix_attention_mask)
        if mg_rope_deltas is not None:
            _save_tensor(save_dir / 'mg_rope_deltas.pt', mg_rope_deltas)

        for idx, layer in enumerate(mg_model.language_model.decoder.layers[:num_layers]):
            mg_layer_input = hidden_states.transpose(0, 1).contiguous()
            hidden_states, context = layer(
                hidden_states=hidden_states,
                attention_mask=prefix_attention_mask,
                context=context,
                context_mask=None,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                attention_bias=None,
                inference_context=None,
                packed_seq_params=None,
                sequence_len_offset=sequence_len_offset,
            )
            mg_pre_deepstack = hidden_states.transpose(0, 1).contiguous()
            hf_pre_deepstack = hf_layer_outputs[idx]
            pre_deepstack_diff = (mg_pre_deepstack - hf_pre_deepstack).abs()
            layer_stats = {
                'layer': idx,
                'input_stats': _tensor_stats(
                    (mg_layer_input - hf_layer_inputs[idx]).abs(),
                    hf_layer_inputs[idx],
                ),
                'pre_deepstack_output_stats': _tensor_stats(pre_deepstack_diff, hf_pre_deepstack),
            }
            _save_tensor(save_dir / f'hf_layer_{idx:02d}_input.pt', hf_layer_inputs[idx])
            _save_tensor(save_dir / f'mg_layer_{idx:02d}_input.pt', mg_layer_input)
            _save_tensor(save_dir / f'hf_layer_{idx:02d}_pre_deepstack.pt', hf_pre_deepstack)
            _save_tensor(save_dir / f'mg_layer_{idx:02d}_pre_deepstack.pt', mg_pre_deepstack)
            _save_tensor(save_dir / f'layer_{idx:02d}_pre_deepstack_abs_diff.pt', pre_deepstack_diff)
            if idx < len(mg_extra['deepstack_visual_embeds']):
                hidden_states = mg_model.language_model.decoder._deepstack_process(
                    hidden_states,
                    mg_extra['visual_pos_masks'],
                    mg_extra['deepstack_visual_embeds'][idx],
                )
                mg_post_deepstack = hidden_states.transpose(0, 1).contiguous()
                if idx + 1 < len(hf_layer_inputs):
                    next_input_diff = (mg_post_deepstack - hf_layer_inputs[idx + 1]).abs()
                    layer_stats['post_deepstack_to_next_input_stats'] = _tensor_stats(
                        next_input_diff,
                        hf_layer_inputs[idx + 1],
                    )
                    _save_tensor(save_dir / f'mg_layer_{idx:02d}_post_deepstack.pt', mg_post_deepstack)
                    _save_tensor(save_dir / f'layer_{idx:02d}_post_deepstack_to_next_input_abs_diff.pt',
                                 next_input_diff)
            else:
                mg_post_deepstack = mg_pre_deepstack
                if idx + 1 < len(hf_layer_inputs):
                    next_input_diff = (mg_post_deepstack - hf_layer_inputs[idx + 1]).abs()
                    layer_stats['post_deepstack_to_next_input_stats'] = _tensor_stats(
                        next_input_diff,
                        hf_layer_inputs[idx + 1],
                    )
            metadata['layers'].append(layer_stats)

        if num_layers == len(mg_model.language_model.decoder.layers):
            final_hidden = mg_model.language_model.decoder.final_layernorm(hidden_states)
            final_hidden = final_hidden.transpose(0, 1).contiguous()
            final_diff = (final_hidden - hf_final_hidden).abs()
            metadata['final_shape'] = list(hf_final_hidden.shape)
            metadata['final_stats'] = _tensor_stats(final_diff, hf_final_hidden)
            _save_tensor(save_dir / 'hf_final_hidden.pt', hf_final_hidden)
            _save_tensor(save_dir / 'mg_final_hidden.pt', final_hidden)
            _save_tensor(save_dir / 'final_abs_diff.pt', final_diff)

    (save_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
