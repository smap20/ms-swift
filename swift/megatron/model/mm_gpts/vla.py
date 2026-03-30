# Copyright (c) ModelScope Contributors. All rights reserved.
import copy
import itertools
import math
import torch
import torch.distributed as dist
from contextlib import contextmanager
from megatron.core import mpu
from megatron.core.inference.contexts import StaticInferenceContext
from megatron.core.tensor_parallel import VocabParallelEmbedding, reduce_scatter_to_sequence_parallel_region
from megatron.core.transformer.attention import Attention
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.module import MegatronModule
from torch import nn
from transformers import AutoProcessor
from transformers import PretrainedConfig
from typing import Optional

from swift.megatron.utils import forward_step_helper, split_cp_inputs, unwrap_model
from swift.model import ModelType
from swift.model.models.vla import create_sinusoidal_pos_embedding, make_att_2d_masks
from swift.utils import SafetensorLazyLoader, get_logger, safe_snapshot_download
from ..gpt_bridge import MultimodalGPTBridge
from ..gpt_model import GPTModel
from ..mm_gpt_model import mcore_013
from ..register import MegatronModelMeta, register_megatron_model
from .qwen3_vl import Qwen3Omni_Vit, Qwen3VLLoader
from .utils import patch_hf_initialize_weight

logger = get_logger()


def _config_get(config_obj, key, default=None):
    if isinstance(config_obj, dict):
        return config_obj.get(key, default)
    return getattr(config_obj, key, default)


def _clone_embedding_config(config):
    cloned = copy.copy(config)
    cloned.args = copy.copy(config.args)
    cloned.args.task_type = 'embedding'
    return cloned


def _patch_attention_mask_type_for_vla():
    if hasattr(Attention, '_swift_vla_origin_adjust_key_value_for_inference'):
        return

    Attention._swift_vla_origin_adjust_key_value_for_inference = Attention._adjust_key_value_for_inference

    def _adjust_key_value_for_inference(self, inference_context, query, key, value, rotary_pos_emb, *args, **kwargs):
        result = Attention._swift_vla_origin_adjust_key_value_for_inference(
            self, inference_context, query, key, value, rotary_pos_emb, *args, **kwargs)
        if inference_context is None or not getattr(inference_context, 'preserve_attention_mask', False):
            return result
        if len(result) == 6:
            query, key, value, rotary_pos_emb, _attn_mask_type, block_table = result
            return query, key, value, rotary_pos_emb, self.attn_mask_type, block_table
        query, key, value, rotary_pos_emb, _attn_mask_type = result
        return query, key, value, rotary_pos_emb, self.attn_mask_type

    Attention._adjust_key_value_for_inference = _adjust_key_value_for_inference


_patch_attention_mask_type_for_vla()


def _set_transformer_attn_mask_type(model: Optional[MegatronModule], attn_mask_type: AttnMaskType) -> None:
    if model is None:
        return
    decoder = getattr(model, 'decoder', None)
    if decoder is None:
        return
    for layer in decoder.layers:
        self_attention = getattr(layer, 'self_attention', None)
        if self_attention is None:
            continue
        self_attention.attn_mask_type = attn_mask_type
        core_attention = getattr(self_attention, 'core_attention', None)
        if core_attention is not None and hasattr(core_attention, 'attn_mask_type'):
            core_attention.attn_mask_type = attn_mask_type
            scale_mask_softmax = getattr(core_attention, 'scale_mask_softmax', None)
            if scale_mask_softmax is not None and hasattr(scale_mask_softmax, 'attn_mask_type'):
                scale_mask_softmax.attn_mask_type = attn_mask_type


class VLAQwen3VL_Vit(nn.Module):
    module_mapping = {'vlm.model.visual': 'visual'}
    _vision_tower = ['visual']
    _aligner = ['visual.merger', 'visual.deepstack_merger_list']

    def __init__(self, config):
        super().__init__()
        from transformers.models.qwen3_vl import Qwen3VLConfig, Qwen3VLForConditionalGeneration

        self.config = config
        self.image_feature_chunk_size = getattr(config.args, 'vla_image_feature_chunk_size', None)
        hf_config = config.hf_config
        base_model_dir = getattr(hf_config, 'base_model_name_or_path', None) or config.args.model_dir
        if base_model_dir is None:
            raise ValueError('Megatron VLA requires `base_model_name_or_path` for the Qwen3-VL processor.')

        with torch.device('meta'), patch_hf_initialize_weight():
            model = Qwen3VLForConditionalGeneration(Qwen3VLConfig.from_dict(copy.deepcopy(hf_config.base_model_config)))

        self.processor = AutoProcessor.from_pretrained(base_model_dir, trust_remote_code=True)
        self.hf_config = model.config
        self.visual = model.model.visual
        self._hf_model = [model]
        self.to_empty(device='cuda')
        self._restore_visual_buffers()

    def _restore_visual_buffers(self):
        rotary = getattr(self.visual, 'rotary_pos_emb', None)
        if rotary is None:
            return
        device = self.visual.pos_embed.weight.device
        inv_freq = 1.0 / (
            rotary.theta**(torch.arange(0, rotary.dim, 2, dtype=torch.float32, device=device) / rotary.dim))
        rotary.inv_freq = inv_freq

    def get_inputs_embeds(self, inputs_embeds, **kwargs):
        pixel_values = kwargs.get('pixel_values')
        image_grid_thw = kwargs.get('image_grid_thw')
        if pixel_values is None or image_grid_thw is None:
            raise ValueError('`pixel_values` and `image_grid_thw` are required for Qwen3-VL-backed VLA inputs.')
        return Qwen3Omni_Vit._get_inputs_embeds(
            self,
            inputs_embeds,
            kwargs,
            self.visual,
            self.processor,
            self.hf_config,
        )


class Qwen3VLVLAModel(MegatronModule):

    def __init__(self, config, transformer_layer_spec, pre_process=True, post_process=True, *_args, **kwargs):
        super().__init__(config)
        self.args = config.args
        self.pre_process = pre_process
        self.post_process = post_process
        self.hf_config = config.hf_config
        if getattr(self.hf_config, 'model_type', None) != 'vla':
            raise ValueError(f'Expected VLA hf_config, got: {getattr(self.hf_config, "model_type", None)}')
        if getattr(self.hf_config, 'base_model_type', None) != 'qwen3_vl':
            raise NotImplementedError('Megatron VLA currently only supports Qwen3-VL-backed checkpoints.')
        if self.args.context_parallel_size > 1:
            raise NotImplementedError('Megatron VLA first version only supports CP=1.')
        if config.sequence_parallel:
            raise NotImplementedError('Megatron VLA first version does not support sequence parallelism.')
        if config.attention_backend.name not in {'local', 'unfused', 'flash', 'auto'}:
            raise NotImplementedError(
                'Megatron VLA currently only supports local/unfused/flash/auto attention backends.')

        base_config = _clone_embedding_config(config)
        expert_config = _clone_embedding_config(config)
        self.language_model = GPTModel(
            base_config, transformer_layer_spec, pre_process=pre_process, post_process=post_process, *_args, **kwargs)
        self.action_expert = GPTModel(
            expert_config, transformer_layer_spec, pre_process=pre_process, post_process=post_process, *_args, **kwargs)
        self.visual = VLAQwen3VL_Vit(config) if pre_process else None

        self.action_dim = self.hf_config.action_dim
        self.action_horizon = self.hf_config.action_horizon
        self.state_dim = self.hf_config.state_dim
        self.num_images = self.hf_config.num_images
        self.vlm_attention_mode = getattr(self.hf_config, 'vlm_attention_mode', 'bidirectional')
        self.action_route_mode = getattr(self.hf_config, 'action_route_mode', 'expert')
        self._pp_runtime_payload = None
        self._refresh_attention_mask_types()

        hidden_size = config.hidden_size
        target_param = next(self.language_model.parameters())
        linear_device = torch.device(torch.cuda.current_device()) if torch.cuda.is_available() else target_param.device
        linear_kwargs = {'device': linear_device, 'dtype': target_param.dtype}
        self.action_in_proj = nn.Linear(self.action_dim, hidden_size, **linear_kwargs)
        self.action_out_proj = nn.Linear(hidden_size, self.action_dim, device=linear_device, dtype=torch.float32)
        self.state_proj = nn.Linear(self.state_dim, hidden_size, **linear_kwargs)
        self.action_time_mlp_in = nn.Linear(hidden_size * 2, hidden_size, **linear_kwargs)
        self.action_time_mlp_out = nn.Linear(hidden_size, hidden_size, **linear_kwargs)
        self._reset_vla_heads_deterministically()

        self.vp_stage = self.language_model.vp_stage
        self.share_embeddings_and_output_weights = False

    def set_input_tensor(self, input_tensor):
        self._pp_runtime_payload = None
        if isinstance(input_tensor, list):
            hidden_tensor = input_tensor[0]
            if hidden_tensor is not None and len(input_tensor) > 1 and input_tensor[1] is not None:
                position_ids = input_tensor[1].to(dtype=torch.long)
                visual_pos_masks = input_tensor[2].to(dtype=torch.bool)
                deepstack_visual_embeds = input_tensor[3] if len(input_tensor) > 3 else None
                if deepstack_visual_embeds is not None and deepstack_visual_embeds.numel() == 0:
                    deepstack_visual_embeds = None
                self._pp_runtime_payload = {
                    'position_ids': position_ids,
                    'extra_block_kwargs': {
                        'visual_pos_masks': visual_pos_masks,
                        'deepstack_visual_embeds': deepstack_visual_embeds,
                    }
                }
            input_tensor = hidden_tensor
        self.language_model.set_input_tensor(input_tensor)

    def get_input_tensor(self):
        return self.language_model.get_input_tensor()

    def get_pp_runtime_payload(self):
        return self._pp_runtime_payload

    def shared_embedding_or_output_weight(self):
        return self.language_model.shared_embedding_or_output_weight()

    def sample_noise(self, shape, device):
        return torch.normal(mean=0.0, std=1.0, size=shape, dtype=torch.float32, device=device)

    @contextmanager
    def _patch_word_embeddings(self, kwargs):
        origin_forward = VocabParallelEmbedding.forward

        def forward(_self, input_):
            reduce_scatter_embeddings = _self.reduce_scatter_embeddings
            _self.reduce_scatter_embeddings = False
            input_ = torch.masked_fill(input_, input_ < 0, 0)
            res = origin_forward(_self, input_)
            _self.reduce_scatter_embeddings = reduce_scatter_embeddings
            packed_seq_params = kwargs.get('packed_seq_params')
            if self.visual is not None:
                res = self.visual.get_inputs_embeds(res, **kwargs)
                kwargs.clear()
                if isinstance(res, dict):
                    inputs_embeds = res.pop('inputs_embeds')
                    kwargs.update(res)
                    res = inputs_embeds
            if self.args.context_parallel_size > 1:
                res = split_cp_inputs(res, getattr(packed_seq_params, 'cu_seqlens_q', None), 1)
            if reduce_scatter_embeddings:
                res = res.transpose(0, 1).contiguous()
                group_kwargs = {'group': _self.tp_group} if mcore_013 else {}
                res = reduce_scatter_to_sequence_parallel_region(res,
                                                                 **group_kwargs) / self.args.tensor_model_parallel_size
            return res

        VocabParallelEmbedding.forward = forward
        try:
            yield
        finally:
            VocabParallelEmbedding.forward = origin_forward

    def _reset_vla_heads_deterministically(self) -> None:
        # Base Qwen3-VL checkpoints do not provide VLA head weights, so keep their
        # initialization independent of TP/PP partitioning.
        seed = int(getattr(self.args, 'seed', 42))
        modules = [
            self.action_in_proj,
            self.action_out_proj,
            self.state_proj,
            self.action_time_mlp_in,
            self.action_time_mlp_out,
        ]
        devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            generator = torch.Generator(device='cpu')
            generator.manual_seed(seed)
            for module in modules:
                weight = torch.empty(module.weight.shape, device='cpu', dtype=torch.float32)
                nn.init.kaiming_uniform_(weight, a=math.sqrt(5), generator=generator)
                module.weight.data.copy_(weight.to(device=module.weight.device, dtype=module.weight.dtype))
                if module.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(weight)
                    bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
                    bias = torch.empty(module.bias.shape, device='cpu', dtype=torch.float32)
                    nn.init.uniform_(bias, -bound, bound, generator=generator)
                    module.bias.data.copy_(bias.to(device=module.bias.device, dtype=module.bias.dtype))

    def _use_shared_action_backbone(self) -> bool:
        return self.action_route_mode == 'shared_backbone_mlp'

    def _share_action_backbone_modules(self) -> None:
        if not self._use_shared_action_backbone():
            return
        for language_layer, action_layer in zip(self.language_model.decoder.layers, self.action_expert.decoder.layers):
            action_layer.self_attention = language_layer.self_attention
            if hasattr(language_layer, 'input_layernorm') and hasattr(action_layer, 'input_layernorm'):
                action_layer.input_layernorm = language_layer.input_layernorm

    def _is_pipeline_first_stage(self, model=None):
        if self.args.pipeline_model_parallel_size == 1:
            return True
        if mcore_013:
            return mpu.is_pipeline_first_stage(ignore_virtual=False, vp_stage=getattr(model, 'vp_stage', None))
        return mpu.is_pipeline_first_stage()

    def _is_pipeline_last_stage(self, model=None):
        if self.args.pipeline_model_parallel_size == 1:
            return True
        if mcore_013:
            return mpu.is_pipeline_last_stage(ignore_virtual=False, vp_stage=getattr(model, 'vp_stage', None))
        return mpu.is_pipeline_last_stage()

    @staticmethod
    def _torch_dtype_from_name(dtype_name: str) -> torch.dtype:
        return getattr(torch, dtype_name)

    def _broadcast_pipeline_tensor(self, tensor, src_stage_idx: int, *, shape=None, dtype=None):
        if self.args.pipeline_model_parallel_size == 1:
            return tensor
        group = mpu.get_pipeline_model_parallel_group()
        src_rank = dist.get_global_rank(group, src_stage_idx)
        if tensor is None:
            assert shape is not None and dtype is not None, 'Need shape/dtype to receive a pipeline broadcast tensor.'
            tensor = torch.empty(shape, device=torch.cuda.current_device(), dtype=dtype)
        elif not tensor.is_contiguous():
            tensor = tensor.contiguous()
        dist.broadcast(tensor, src=src_rank, group=group)
        return tensor

    def _broadcast_optional_pipeline_tensor(self, tensor, src_stage_idx: int):
        if self.args.pipeline_model_parallel_size == 1:
            return tensor
        group = mpu.get_pipeline_model_parallel_group()
        src_rank = dist.get_global_rank(group, src_stage_idx)
        meta = [tensor is not None, tuple(tensor.shape) if tensor is not None else (), tensor.dtype.__str__().split('.')[-1]
                if tensor is not None else '']
        dist.broadcast_object_list(meta, src=src_rank, group=group)
        has_tensor, shape, dtype_name = meta
        if not has_tensor:
            return None
        if tensor is None:
            tensor = torch.empty(shape, device=torch.cuda.current_device(), dtype=self._torch_dtype_from_name(dtype_name))
        elif not tensor.is_contiguous():
            tensor = tensor.contiguous()
        dist.broadcast(tensor, src=src_rank, group=group)
        return tensor

    def _broadcast_prefix_block_kwargs(self, extra_block_kwargs, seq_len: int, batch_size: int):
        if self.args.pipeline_model_parallel_size == 1:
            return extra_block_kwargs
        visual_pos_masks = None if extra_block_kwargs is None else extra_block_kwargs.get('visual_pos_masks')
        deepstack_visual_embeds = None if extra_block_kwargs is None else extra_block_kwargs.get('deepstack_visual_embeds')
        visual_pos_masks = self._broadcast_pipeline_tensor(
            visual_pos_masks, 0, shape=(seq_len, batch_size), dtype=torch.bool)
        deepstack_visual_embeds = self._broadcast_optional_pipeline_tensor(deepstack_visual_embeds, 0)
        res = {'visual_pos_masks': visual_pos_masks}
        if deepstack_visual_embeds is not None:
            res['deepstack_visual_embeds'] = deepstack_visual_embeds
        return res

    def _current_vlm_attention_mode(self) -> str:
        mode = getattr(self.hf_config, 'vlm_attention_mode', self.vlm_attention_mode)
        if mode not in {'bidirectional', 'causal'}:
            raise ValueError(f'Unsupported `vlm_attention_mode`: {mode}')
        self.vlm_attention_mode = mode
        return mode

    def _refresh_attention_mask_types(self) -> None:
        prefix_attn_mask_type = (AttnMaskType.causal
                                 if self._current_vlm_attention_mode() == 'causal' else AttnMaskType.no_mask)
        _set_transformer_attn_mask_type(self.language_model, prefix_attn_mask_type)
        _set_transformer_attn_mask_type(self.action_expert, AttnMaskType.arbitrary)

    def _compute_qwen_position_ids(self, input_ids, image_grid_thw, attention_mask_2d, token_type_ids):
        base_model_config = _config_get(self.hf_config, 'base_model_config')
        vision_config = _config_get(base_model_config, 'vision_config', {})
        spatial_merge_size = int(_config_get(vision_config, 'spatial_merge_size', 1))

        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
            if self.visual is None:
                raise ValueError('`token_type_ids` are required on non-preprocess stages.')
            token_type_ids[input_ids == self.visual.processor.image_token_id] = 1
            token_type_ids[input_ids == self.visual.processor.video_token_id] = 2

        position_ids = torch.zeros(
            3,
            input_ids.shape[0],
            input_ids.shape[1],
            dtype=torch.long,
            device=input_ids.device,
        )
        image_grid_iter = iter(image_grid_thw) if image_grid_thw is not None else None
        rope_deltas = []

        for batch_idx, current_input_ids in enumerate(input_ids):
            current_token_type_ids = token_type_ids[batch_idx]
            if attention_mask_2d is not None:
                valid_mask = attention_mask_2d[batch_idx].bool()
                current_input_ids = current_input_ids[valid_mask]
                current_token_type_ids = current_token_type_ids[valid_mask]
            else:
                valid_mask = None

            token_groups = []
            for modality_type, group in itertools.groupby(
                    enumerate(current_token_type_ids.tolist()), lambda x: x[1]):
                group = list(group)
                token_groups.append((modality_type, group[0][0], group[-1][0] + 1))

            current_pos = 0
            position_chunks = []
            for modality_type, start_idx, end_idx in token_groups:
                if modality_type == 0:
                    text_len = end_idx - start_idx
                    position_chunks.append(
                        torch.arange(text_len, device=input_ids.device).view(1, -1).expand(3, -1) + current_pos)
                    current_pos += text_len
                elif modality_type == 1:
                    if image_grid_iter is None:
                        raise ValueError('`image_grid_thw` is required when image tokens are present.')
                    grid_thw = next(image_grid_iter)
                    llm_grid_t = int(grid_thw[0].item())
                    llm_grid_h = int(grid_thw[1].item()) // spatial_merge_size
                    llm_grid_w = int(grid_thw[2].item()) // spatial_merge_size
                    image_seq_length = llm_grid_t * llm_grid_h * llm_grid_w
                    position_width = torch.arange(
                        current_pos, current_pos + llm_grid_w, device=input_ids.device).repeat(llm_grid_h * llm_grid_t)
                    position_height = torch.arange(
                        current_pos, current_pos + llm_grid_h,
                        device=input_ids.device).repeat_interleave(llm_grid_w * llm_grid_t)
                    position_temporal = torch.full(
                        (image_seq_length,), current_pos, device=input_ids.device, dtype=torch.long)
                    position_chunks.append(torch.stack([position_temporal, position_height, position_width], dim=0))
                    current_pos += max(int(grid_thw[1].item()), int(grid_thw[2].item())) // spatial_merge_size
                elif modality_type == 2:
                    raise NotImplementedError('Megatron VLA does not support video tokens.')
                else:
                    raise ValueError(f'Unsupported multimodal token type: {modality_type}')

            current_position_ids = torch.cat(position_chunks, dim=1).reshape(3, -1)
            if valid_mask is not None:
                position_ids[:, batch_idx, valid_mask] = current_position_ids
            else:
                position_ids[:, batch_idx] = current_position_ids
            rope_deltas.append(current_position_ids.max() + 1 - len(current_input_ids))

        rope_deltas = torch.stack(rope_deltas).unsqueeze(1).to(dtype=torch.long, device=input_ids.device)
        return position_ids, rope_deltas

    def _embed_prefix(self, input_ids, position_ids, pixel_values, image_grid_thw):
        extra_kwargs = {
            'input_ids': input_ids,
            'pixel_values': pixel_values,
            'image_grid_thw': image_grid_thw,
            'packed_seq_params': None,
        }
        with self._patch_word_embeddings(extra_kwargs):
            decoder_input = self.language_model.embedding(input_ids=input_ids, position_ids=position_ids)
        extra_block_kwargs = {}
        visual_pos_masks = extra_kwargs.get('visual_pos_masks')
        deepstack_visual_embeds = extra_kwargs.get('deepstack_visual_embeds')
        if visual_pos_masks is not None:
            extra_block_kwargs['visual_pos_masks'] = visual_pos_masks
        if deepstack_visual_embeds is not None:
            extra_block_kwargs['deepstack_visual_embeds'] = deepstack_visual_embeds
        return decoder_input, extra_block_kwargs

    def _build_prefix_attention_mask(self, seq_len, device):
        self._refresh_attention_mask_types()
        if self.config.attention_backend.name in {'flash', 'auto'}:
            return None
        visible = torch.ones((1, 1, seq_len, seq_len), dtype=torch.bool, device=device)
        if self._current_vlm_attention_mode() == 'causal':
            visible = visible & torch.tril(torch.ones((1, 1, seq_len, seq_len), dtype=torch.bool, device=device))
        return ~visible

    def _build_suffix_attention_mask(self, prefix_len, suffix_len, device, batch_size: int):
        prefix_pad_masks = torch.ones((batch_size, prefix_len), dtype=torch.bool, device=device)
        suffix_pad_masks = torch.ones((batch_size, suffix_len), dtype=torch.bool, device=device)
        suffix_att_masks = torch.tensor(
            [1, 1] + [0] * (self.action_horizon - 1), dtype=torch.int64, device=device)[None, :].expand(
                batch_size, -1)
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        visible = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
        return ~visible[:, None]

    def _build_joint_action_attention_mask(self, prefix_len: int, suffix_len: int, device: torch.device,
                                           batch_size: int):
        total_len = prefix_len + suffix_len
        visible = torch.zeros((batch_size, total_len, total_len), dtype=torch.bool, device=device)
        prefix_visible = torch.ones((batch_size, prefix_len, prefix_len), dtype=torch.bool, device=device)
        if self._current_vlm_attention_mode() == 'causal':
            prefix_visible = prefix_visible & torch.tril(
                torch.ones((1, prefix_len, prefix_len), dtype=torch.bool, device=device))
        visible[:, :prefix_len, :prefix_len] = prefix_visible
        visible[:, prefix_len:, :prefix_len] = True
        suffix_pad_masks = torch.ones((batch_size, suffix_len), dtype=torch.bool, device=device)
        suffix_att_masks = torch.tensor(
            [1, 1] + [0] * (self.action_horizon - 1), dtype=torch.int64, device=device)[None, :].expand(
                batch_size, -1)
        visible[:, prefix_len:, prefix_len:] = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        return ~visible[:, None]

    @staticmethod
    def _prepare_qwen_suffix_position_ids(prefix_len: int, suffix_len: int, batch_size: int, device: torch.device,
                                          rope_deltas: Optional[torch.Tensor]) -> torch.Tensor:
        position_ids = torch.arange(prefix_len, prefix_len + suffix_len, device=device, dtype=torch.long)
        position_ids = position_ids.view(1, 1, -1).expand(3, batch_size, -1)
        if rope_deltas is not None:
            delta = rope_deltas.to(device=device, dtype=torch.long)
            if delta.ndim == 2:
                delta = delta[:, :1]
            elif delta.ndim == 1:
                delta = delta[:, None]
            position_ids = position_ids + delta.view(1, batch_size, 1)
        return position_ids

    def _run_decoder(self, model, input_ids, position_ids, attention_mask, decoder_input, inference_context,
                     extra_block_kwargs=None):
        self._refresh_attention_mask_types()
        original_post_process = model.post_process
        try:
            if original_post_process:
                model.post_process = False
            hidden_states = forward_step_helper(
                self.args,
                model,
                {
                    'input_ids': input_ids,
                    'position_ids': position_ids,
                    'attention_mask': attention_mask,
                    'decoder_input': decoder_input,
                    'inference_context': inference_context,
                    'packed_seq_params': None,
                    'extra_block_kwargs': extra_block_kwargs,
                    'runtime_gather_output': False,
                },
                dtype=torch.float32 if model.config.fp32_residual_connection else model.config.params_dtype,
            )
        finally:
                model.post_process = original_post_process
        return hidden_states

    def _expand_prefix_block_kwargs(self, extra_block_kwargs, suffix_len: int, batch_size: int):
        if extra_block_kwargs is None:
            return None
        res = dict(extra_block_kwargs)
        visual_pos_masks = res.get('visual_pos_masks')
        if visual_pos_masks is not None:
            suffix_visual_pos_masks = torch.zeros((suffix_len, batch_size),
                                                 dtype=torch.bool,
                                                 device=visual_pos_masks.device)
            res['visual_pos_masks'] = torch.cat([visual_pos_masks, suffix_visual_pos_masks], dim=0)
        return res

    def _embed_suffix(self, state, noisy_actions, timestep):
        dtype = self.action_in_proj.weight.dtype
        noisy_actions = noisy_actions.to(dtype=dtype)
        timestep = timestep.to(device=noisy_actions.device, dtype=dtype)
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        action_emb = self.action_in_proj(noisy_actions)
        state = state.to(device=noisy_actions.device, dtype=dtype)
        state_emb = self.state_proj(state)
        time_emb = time_emb[:, None, :].expand(-1, noisy_actions.shape[1], -1)
        action_time_emb = torch.cat([action_emb, time_emb], dim=-1)
        action_time_emb = self.action_time_mlp_out(torch.nn.functional.silu(self.action_time_mlp_in(action_time_emb)))
        return torch.cat([state_emb[:, None, :], action_time_emb], dim=1)

    @contextmanager
    def _patch_action_expert_joint_mlp_routing(self, prefix_len: int):
        if not self._use_shared_action_backbone():
            yield
            return
        original_forwards = []
        try:
            for language_layer, action_layer in zip(self.language_model.decoder.layers, self.action_expert.decoder.layers):
                original_forward = action_layer._forward_mlp

                def joint_forward_mlp(_self,
                                      hidden_states,
                                      inference_context=None,
                                      *,
                                      _prefix_len=prefix_len,
                                      _language_layer=language_layer,
                                      _original_forward=original_forward):
                    if _prefix_len <= 0 or _prefix_len >= hidden_states.shape[0]:
                        return _original_forward(hidden_states, inference_context=inference_context)
                    prefix_hidden_states = hidden_states[:_prefix_len]
                    suffix_hidden_states = hidden_states[_prefix_len:]
                    outputs = []
                    if prefix_hidden_states.shape[0] > 0:
                        outputs.append(_language_layer._forward_mlp(
                            prefix_hidden_states, inference_context=inference_context))
                    if suffix_hidden_states.shape[0] > 0:
                        outputs.append(_original_forward(suffix_hidden_states, inference_context=inference_context))
                    if len(outputs) == 1:
                        return outputs[0]
                    return torch.cat(outputs, dim=0)

                original_forwards.append((action_layer, original_forward))
                action_layer._forward_mlp = joint_forward_mlp.__get__(action_layer, action_layer.__class__)
            yield
        finally:
            for action_layer, original_forward in original_forwards:
                action_layer._forward_mlp = original_forward

    def _sample_actions_single_step_joint(self,
                                          input_ids,
                                          pixel_values,
                                          image_grid_thw,
                                          state,
                                          position_ids,
                                          rope_deltas,
                                          noise):
        prefix_len = input_ids.shape[1]
        batch_size = input_ids.shape[0]
        suffix_len = self.action_horizon + 1
        time = torch.ones(batch_size, dtype=torch.float32, device=state.device)
        decoder_input = None
        extra_block_kwargs = None
        if self._is_pipeline_first_stage(self.action_expert):
            prefix_decoder_input, extra_block_kwargs = self._embed_prefix(input_ids, position_ids, pixel_values, image_grid_thw)
            suffix_embs = self._embed_suffix(state, noise, time)
            decoder_input = torch.cat([prefix_decoder_input, suffix_embs.transpose(0, 1).contiguous()], dim=0)
            extra_block_kwargs = self._expand_prefix_block_kwargs(extra_block_kwargs, suffix_len, batch_size)
        total_len = prefix_len + suffix_len
        extra_block_kwargs = self._broadcast_prefix_block_kwargs(extra_block_kwargs, total_len, batch_size)
        attention_mask = self._build_joint_action_attention_mask(prefix_len, suffix_len, state.device, batch_size)
        suffix_position_ids = self._prepare_qwen_suffix_position_ids(
            prefix_len, suffix_len, batch_size, state.device, rope_deltas)
        full_position_ids = torch.cat([position_ids, suffix_position_ids], dim=-1)
        dummy_ids = input_ids.new_zeros((batch_size, total_len))
        inference_context = StaticInferenceContext(max_batch_size=batch_size, max_sequence_length=total_len)
        inference_context.enable_prefill_mode()
        with self._patch_action_expert_joint_mlp_routing(prefix_len):
            suffix_out = self._run_decoder(
                self.action_expert,
                input_ids=dummy_ids,
                position_ids=full_position_ids,
                attention_mask=attention_mask,
                decoder_input=decoder_input,
                inference_context=inference_context,
                extra_block_kwargs=extra_block_kwargs,
            )
        if self.args.pipeline_model_parallel_size > 1:
            group = mpu.get_pipeline_model_parallel_group()
            src_rank = dist.get_global_rank(group, 0)
            dist.broadcast(self.action_out_proj.weight.data, src=src_rank, group=group)
            if self.action_out_proj.bias is not None:
                dist.broadcast(self.action_out_proj.bias.data, src=src_rank, group=group)
        x_t = noise
        if self._is_pipeline_last_stage(self.action_expert):
            suffix_out = suffix_out.transpose(0, 1)[:, -self.action_horizon:]
            projection_bias = None if self.action_out_proj.bias is None else self.action_out_proj.bias.float()
            v_t = torch.nn.functional.linear(
                suffix_out.float(),
                self.action_out_proj.weight.float(),
                projection_bias,
            )
            x_t = x_t - v_t
        if self.args.pipeline_model_parallel_size > 1:
            x_t = self._broadcast_pipeline_tensor(
                x_t,
                dist.get_world_size(mpu.get_pipeline_model_parallel_group()) - 1,
                shape=x_t.shape,
                dtype=x_t.dtype,
            )
        return x_t

    def _sample_actions_batched(self, input_ids, pixel_values, image_grid_thw, state, position_ids, rope_deltas, noise,
                                num_inference_steps):
        if num_inference_steps == 1 and self._use_shared_action_backbone():
            return self._sample_actions_single_step_joint(
                input_ids,
                pixel_values,
                image_grid_thw,
                state,
                position_ids,
                rope_deltas,
                noise,
            )
        prefix_len = input_ids.shape[1]
        batch_size = input_ids.shape[0]
        decoder_input = None
        extra_block_kwargs = None
        if self._is_pipeline_first_stage(self.language_model):
            decoder_input, extra_block_kwargs = self._embed_prefix(input_ids, position_ids, pixel_values, image_grid_thw)
        extra_block_kwargs = self._broadcast_prefix_block_kwargs(extra_block_kwargs, prefix_len, batch_size)
        inference_context = StaticInferenceContext(
            max_batch_size=batch_size, max_sequence_length=prefix_len + self.action_horizon + 1)
        prefix_attention_mask = self._build_prefix_attention_mask(prefix_len, input_ids.device)
        self._run_decoder(
            self.language_model,
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=prefix_attention_mask,
            decoder_input=decoder_input,
            inference_context=inference_context,
            extra_block_kwargs=extra_block_kwargs,
        )
        dt = torch.tensor(-1.0 / num_inference_steps, dtype=torch.float32, device=state.device)
        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=state.device)
        suffix_len = self.action_horizon + 1
        suffix_attention_mask = self._build_suffix_attention_mask(prefix_len, suffix_len, state.device, batch_size)
        suffix_position_ids = self._prepare_qwen_suffix_position_ids(
            prefix_len, suffix_len, batch_size, state.device, rope_deltas)
        full_position_ids = torch.cat([position_ids, suffix_position_ids], dim=-1)
        dummy_ids = input_ids.new_zeros((batch_size, suffix_len))

        while time >= -dt / 2:
            timestep = time.expand(batch_size)
            suffix_embs = None
            if self._is_pipeline_first_stage(self.action_expert):
                suffix_embs = self._embed_suffix(state, x_t, timestep)
            inference_context.sequence_len_offset = prefix_len
            inference_context.preserve_attention_mask = True
            inference_context.enable_prefill_mode()
            suffix_out = self._run_decoder(
                self.action_expert,
                input_ids=dummy_ids,
                position_ids=full_position_ids,
                attention_mask=suffix_attention_mask,
                decoder_input=None if suffix_embs is None else suffix_embs.transpose(0, 1).contiguous(),
                inference_context=inference_context,
            )
            if self.args.pipeline_model_parallel_size > 1:
                group = mpu.get_pipeline_model_parallel_group()
                src_rank = dist.get_global_rank(group, 0)
                dist.broadcast(self.action_out_proj.weight.data, src=src_rank, group=group)
                if self.action_out_proj.bias is not None:
                    dist.broadcast(self.action_out_proj.bias.data, src=src_rank, group=group)
            if self._is_pipeline_last_stage(self.action_expert):
                suffix_out = suffix_out.transpose(0, 1)[:, 1:]
                projection_bias = None if self.action_out_proj.bias is None else self.action_out_proj.bias.float()
                v_t = torch.nn.functional.linear(
                    suffix_out.float(),
                    self.action_out_proj.weight.float(),
                    projection_bias,
                )
                x_t = x_t + dt * v_t
            if self.args.pipeline_model_parallel_size > 1:
                x_t = self._broadcast_pipeline_tensor(
                    x_t,
                    dist.get_world_size(mpu.get_pipeline_model_parallel_group()) - 1,
                    shape=x_t.shape,
                    dtype=x_t.dtype,
                )
            time = time + dt
        return x_t

    def _sample_actions_single(self, input_ids, pixel_values, image_grid_thw, state, position_ids, rope_deltas, noise,
                               num_inference_steps):
        return self._sample_actions_batched(
            input_ids,
            pixel_values,
            image_grid_thw,
            state,
            position_ids,
            rope_deltas,
            noise,
            num_inference_steps,
        )

    def sample_actions(self,
                       *,
                       input_ids,
                       pixel_values,
                       image_grid_thw,
                       state,
                       position_ids=None,
                       token_type_ids=None,
                       attention_mask_2d=None,
                       noise=None,
                       num_inference_steps=10):
        if attention_mask_2d is None:
            pad_token_id = getattr(self.hf_config, 'pad_token_id', None)
            if pad_token_id is None:
                attention_mask_2d = torch.ones_like(input_ids, dtype=torch.bool)
            else:
                attention_mask_2d = input_ids.ne(pad_token_id)
        else:
            attention_mask_2d = attention_mask_2d.to(device=input_ids.device, dtype=torch.bool)
        if position_ids is None:
            rope_deltas = None
            if self._is_pipeline_first_stage(self.language_model):
                position_ids, rope_deltas = self._compute_qwen_position_ids(
                    input_ids, image_grid_thw, attention_mask_2d, token_type_ids)
            else:
                position_ids = torch.empty((3, input_ids.shape[0], input_ids.shape[1]),
                                           device=input_ids.device,
                                           dtype=torch.long)
            position_ids = self._broadcast_pipeline_tensor(position_ids, 0)
            rope_deltas = self._broadcast_optional_pipeline_tensor(rope_deltas, 0)
        else:
            rope_deltas = None

        batch_size = input_ids.shape[0]
        if noise is None:
            if self.args.pipeline_model_parallel_size > 1 and not self._is_pipeline_first_stage(self.action_expert):
                noise = torch.empty((batch_size, self.action_horizon, self.action_dim),
                                    device=state.device,
                                    dtype=torch.float32)
            else:
                noise = self.sample_noise((batch_size, self.action_horizon, self.action_dim), state.device)
            noise = self._broadcast_pipeline_tensor(noise, 0, shape=noise.shape, dtype=noise.dtype)
        grouped_indices = {}
        sample_image_slices = []
        image_token_start = 0
        for idx in range(batch_size):
            image_grid_start = idx * self.num_images
            image_grid_end = image_grid_start + self.num_images
            sample_image_grid_thw = image_grid_thw[image_grid_start:image_grid_end]
            sample_image_tokens = int(sample_image_grid_thw.prod(dim=-1).sum().item())
            sample_image_slices.append((sample_image_grid_thw, image_token_start, image_token_start + sample_image_tokens))
            image_token_start += sample_image_tokens
            valid_len = int(attention_mask_2d[idx].sum().item())
            grouped_indices.setdefault(valid_len, []).append(idx)
        results = [None] * batch_size
        for group_indices in grouped_indices.values():
            group_masks = [attention_mask_2d[idx] for idx in group_indices]
            group_input_ids = torch.stack([input_ids[idx, sample_mask] for idx, sample_mask in zip(group_indices, group_masks)])
            group_position_ids = torch.stack(
                [position_ids[:, idx, sample_mask] for idx, sample_mask in zip(group_indices, group_masks)], dim=1)
            group_rope_deltas = None if rope_deltas is None else torch.cat([rope_deltas[idx:idx + 1] for idx in group_indices],
                                                                            dim=0)
            group_image_grid_thw = torch.cat([sample_image_slices[idx][0] for idx in group_indices], dim=0)
            group_pixel_values = torch.cat(
                [pixel_values[start:end] for _, start, end in (sample_image_slices[idx] for idx in group_indices)], dim=0)
            group_noise = noise[group_indices]
            group_state = state[group_indices]
            group_results = self._sample_actions_batched(
                group_input_ids,
                group_pixel_values,
                group_image_grid_thw,
                group_state,
                group_position_ids,
                group_rope_deltas,
                group_noise,
                num_inference_steps,
            )
            for sample_idx, sample_result in zip(group_indices, group_results):
                results[sample_idx] = sample_result[None]
        return torch.cat(results, dim=0)

    def forward(self,
                input_ids,
                position_ids=None,
                pixel_values=None,
                image_grid_thw=None,
                state=None,
                token_type_ids=None,
                attention_mask_2d=None,
                actions=None,
                noise=None,
                num_inference_steps=10,
                **_kwargs):
        if actions is not None:
            raise NotImplementedError(
                'Megatron VLA first version supports inference and checkpoint conversion only; '
                'the training forward path is not implemented yet.')
        if pixel_values is None or image_grid_thw is None or state is None:
            raise ValueError('`pixel_values`, `image_grid_thw` and `state` are required for Megatron VLA inference.')
        return self.sample_actions(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            state=state,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
            attention_mask_2d=attention_mask_2d,
            noise=noise,
            num_inference_steps=num_inference_steps,
        )


class VLABridge(MultimodalGPTBridge):
    hf_layers_prefix = 'vlm.model.language_model.layers'
    hf_embed_key = 'vlm.model.language_model.embed_tokens.weight'
    hf_final_layernorm_key = 'vlm.model.language_model.norm.weight'

    @staticmethod
    def _get_local_decoder_layer(decoder, layer_idx: int):
        layers = decoder.layers
        if len(layers) == 0:
            return None
        start_idx = layers[0].layer_number - 1
        if start_idx <= layer_idx < layers[-1].layer_number:
            return layers[layer_idx - start_idx]
        return None

    @staticmethod
    def _is_pp_first_stage(mg_model):
        if mcore_013:
            return mpu.is_pipeline_first_stage(ignore_virtual=False, vp_stage=mg_model.vp_stage)
        return mpu.is_pipeline_first_stage()

    @staticmethod
    def _is_pp_last_stage(mg_model):
        if mcore_013:
            return mpu.is_pipeline_last_stage(ignore_virtual=False, vp_stage=mg_model.vp_stage)
        return mpu.is_pipeline_last_stage()

    @staticmethod
    def _is_base_qwen3_vl_checkpoint(hf_model_dir: str) -> bool:
        config_dict = PretrainedConfig.get_config_dict(hf_model_dir)[0]
        return config_dict.get('model_type') == 'qwen3_vl'

    @staticmethod
    def _build_vla_init_state_dict(base_state_dict):
        init_state_dict = {}
        for key, value in base_state_dict.items():
            if key.startswith('model.'):
                init_state_dict[f'vlm.{key}'] = value
            if key.startswith('model.language_model.layers.'):
                init_state_dict[f'action_expert.{key[len("model.language_model."):]}'] = value
            elif key == 'model.language_model.norm.weight':
                init_state_dict['action_expert.norm.weight'] = value
        return init_state_dict

    def _load_from_base_qwen3_vl(self, mg_models, hf_model_dir: str):
        mg_models = unwrap_model(mg_models)
        self.config = mg_models[0].config
        self._disable_tqdm = False
        hf_model_dir = safe_snapshot_download(hf_model_dir, use_hf=self.args.use_hf, hub_token=self.args.hub_token)
        with torch.no_grad(), SafetensorLazyLoader(hf_model_dir, is_peft_format=False) as loader:
            init_state_dict = self._build_vla_init_state_dict(loader.get_state_dict())
            for mg_model in mg_models:
                if self._is_pp_first_stage(mg_model):
                    self._convert_pre_process(mg_model, init_state_dict, '', True)
                for layer_idx in range(self.config.num_layers):
                    mg_layer = self._get_local_decoder_layer(mg_model.language_model.decoder, layer_idx)
                    if mg_layer is None:
                        continue
                    self._set_layer_state(mg_layer, init_state_dict, f'{self.hf_layers_prefix}.', layer_idx, True)
                if self._is_pp_last_stage(mg_model):
                    self._convert_post_process(mg_model, init_state_dict, '', True)
                self._convert_action_expert(mg_model, init_state_dict, True)
                mg_model._share_action_backbone_modules()

    def _set_vla_heads(self, mg_model, hf_state_dict, to_mcore):
        for key in [
                'action_in_proj.weight',
                'action_in_proj.bias',
                'action_out_proj.weight',
                'action_out_proj.bias',
                'state_proj.weight',
                'state_proj.bias',
                'action_time_mlp_in.weight',
                'action_time_mlp_in.bias',
                'action_time_mlp_out.weight',
                'action_time_mlp_out.bias',
        ]:
            self._set_state_dict(mg_model, key, hf_state_dict, key, to_mcore)

    def _set_layer_attn(self, mg_layer, hf_state_dict, layer_idx: int, to_mcore: bool):
        mg_attn = None if mg_layer is None else mg_layer.self_attention
        if self.config.multi_latent_attention:
            hf_state_dict.update(self._set_mla_attn_state(mg_attn, hf_state_dict, 'self_attn.', layer_idx, to_mcore))
            self._set_state_dict(mg_layer, 'input_layernorm.weight', hf_state_dict, 'input_layernorm.weight', to_mcore)
        else:
            hf_state_dict.update(self._set_attn_state(mg_attn, hf_state_dict, 'self_attn.', layer_idx, to_mcore))
            if mg_layer is not None and hasattr(mg_layer.self_attention.linear_qkv, 'layer_norm_weight'):
                mg_norm_key = 'self_attention.linear_qkv.layer_norm_weight'
            else:
                mg_norm_key = 'input_layernorm.weight'
            self._set_state_dict(mg_layer, mg_norm_key, hf_state_dict, 'input_layernorm.weight', to_mcore)
        return hf_state_dict

    def _set_layer_mlp(self, mg_layer, hf_state_dict, layer_idx: int, to_mcore: bool):
        hf_mlp_prefix = self.get_hf_mlp_prefix(layer_idx)
        hf_mlp = self._get_hf_mlp(layer_idx)
        is_moe = self._is_moe(hf_mlp.state_dict())
        mg_mlp = None if mg_layer is None else mg_layer.mlp
        if is_moe:
            hf_state_dict.update(self._set_moe_state(mg_mlp, hf_state_dict, f'{hf_mlp_prefix}.', layer_idx, to_mcore))
            self._set_state_dict(mg_layer, 'pre_mlp_layernorm.weight', hf_state_dict, 'post_attention_layernorm.weight',
                                 to_mcore)
        else:
            hf_state_dict.update(self._set_mlp_state(mg_mlp, hf_state_dict, f'{hf_mlp_prefix}.', layer_idx, to_mcore))
            if mg_layer is not None and hasattr(mg_layer.mlp.linear_fc1, 'layer_norm_weight'):
                mg_norm_key = 'mlp.linear_fc1.layer_norm_weight'
            else:
                mg_norm_key = 'pre_mlp_layernorm.weight'
            self._set_state_dict(mg_layer, mg_norm_key, hf_state_dict, 'post_attention_layernorm.weight', to_mcore)
        return hf_state_dict

    def _convert_post_process(self, mg_model, hf_state_dict, hf_prefix: str, to_mcore):
        if to_mcore:
            hf_state_dict = self._remove_prefix(hf_state_dict, hf_prefix)
        else:
            hf_state_dict = {}
        self._set_state_dict(
            mg_model.language_model,
            'decoder.final_layernorm.weight',
            hf_state_dict,
            self.hf_final_layernorm_key,
            to_mcore,
        )
        if to_mcore:
            return {}
        return self._add_prefix(hf_state_dict, hf_prefix)

    def _convert_action_expert(self, mg_model, hf_state_dict, to_mcore):
        if to_mcore:
            expert_state_dict = self._remove_prefix(hf_state_dict, 'action_expert.')
            for layer_idx in range(self.config.num_layers):
                mg_layer = self._get_local_decoder_layer(mg_model.action_expert.decoder, layer_idx)
                if mg_layer is None:
                    continue
                self._set_layer_state(mg_layer, expert_state_dict, 'layers.', layer_idx, to_mcore)
            if self._is_pp_last_stage(mg_model):
                self._set_state_dict(
                    mg_model.action_expert.decoder, 'final_layernorm.weight', expert_state_dict, 'norm.weight', to_mcore)
            return {}

        expert_state_dict = {}
        for layer_idx in range(self.config.num_layers):
            expert_state_dict.update(
                self._set_layer_state(
                    None if mg_model is None else self._get_local_decoder_layer(mg_model.action_expert.decoder, layer_idx),
                    expert_state_dict,
                    'layers.',
                    layer_idx,
                    to_mcore,
                ))
        self._set_state_dict(
            mg_model.action_expert.decoder, 'final_layernorm.weight', expert_state_dict, 'norm.weight', to_mcore)
        return self._add_prefix(expert_state_dict, 'action_expert.')

    def _convert(self, mg_models, hf_state_dict, hf_prefix: str, to_mcore: bool, tqdm_desc: str = 'Converting: '):
        mg_model = unwrap_model([next(iter(mg_models))])[0]
        if to_mcore:
            hf_state_dict = self._remove_prefix(hf_state_dict, hf_prefix)
            hf_state_dict = self._convert_hf_state_dict(hf_state_dict, to_mcore)
        else:
            hf_state_dict = {}

        if not to_mcore or self._is_pp_first_stage(mg_model):
            base_res = self._convert_pre_process(mg_model, hf_state_dict, '', to_mcore)
            if to_mcore:
                yield
            else:
                yield from list(self._add_prefix(base_res, hf_prefix).items())
        elif to_mcore:
            yield

        for layer_idx in range(self.config.num_layers):
            mg_layer = self._get_local_decoder_layer(mg_model.language_model.decoder, layer_idx)
            if to_mcore and mg_layer is None:
                yield
                continue
            layer_res = self._set_layer_state(mg_layer, hf_state_dict, f'{self.hf_layers_prefix}.', layer_idx, to_mcore)
            if to_mcore:
                yield
            else:
                yield from list(self._add_prefix(layer_res, hf_prefix).items())

        if not to_mcore or self._is_pp_last_stage(mg_model):
            post_res = self._convert_post_process(mg_model, hf_state_dict, '', to_mcore)
            if to_mcore:
                yield
            else:
                yield from list(self._add_prefix(post_res, hf_prefix).items())
        elif to_mcore:
            yield

        action_res = self._convert_action_expert(mg_model, hf_state_dict, to_mcore)
        if to_mcore:
            yield
        else:
            yield from list(self._add_prefix(action_res, hf_prefix).items())

        head_res = {} if not to_mcore else hf_state_dict
        self._set_vla_heads(mg_model, head_res, to_mcore)
        if to_mcore:
            mg_model._share_action_backbone_modules()
            yield
        else:
            head_res = self._convert_hf_state_dict(head_res, to_mcore)
            yield from list(self._add_prefix(head_res, hf_prefix).items())

    def load_weights(self, mg_models, hf_model_dir: str, is_peft_format: bool = False, adapter_name: str = 'default'):
        if not is_peft_format:
            resolved_dir = safe_snapshot_download(hf_model_dir, use_hf=self.args.use_hf, hub_token=self.args.hub_token)
            if self._is_base_qwen3_vl_checkpoint(resolved_dir):
                self._load_from_base_qwen3_vl(mg_models, resolved_dir)
                return
        return super().load_weights(mg_models, hf_model_dir, is_peft_format=is_peft_format, adapter_name=adapter_name)


class VLALoader(Qwen3VLLoader):
    model_cls = Qwen3VLVLAModel

    def _get_transformer_layer_spec(self):
        if self.config.attention_backend.name == 'local':
            from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
            self.config.persist_layer_norm = False
            return get_gpt_layer_local_spec(
                self.config.num_moe_experts,
                self.args.moe_grouped_gemm,
                self.config.qk_layernorm,
                self.config.multi_latent_attention,
                normalization=self.config.normalization,
                qk_l2_norm=self.config.qk_l2_norm,
            )
        return super()._get_transformer_layer_spec()


register_megatron_model(
    MegatronModelMeta(
        'vla',
        [
            ModelType.vla,
        ],
        bridge_cls=VLABridge,
        visual_cls=VLAQwen3VL_Vit,
        loader=VLALoader,
    ))
