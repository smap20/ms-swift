from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from transformers import PaliGemmaConfig
from transformers.models.gemma.configuration_gemma import GemmaConfig as GemmaTextConfig
from transformers.models.siglip.configuration_siglip import SiglipVisionConfig

from swift.model.models import vla as vla_module
from swift.megatron.model.mm_gpts.qwen3_vl import Qwen3VLLoader, Qwen3VLRMSNorm
from swift.template.constant import MLLMTemplateType
from swift.template.template_inputs import TemplateInputs
from swift.template.template_meta import TemplateMeta
from swift.template.templates.vla import VLATemplate
from swift.model.models.vla import Pi0VLAForActionPrediction, VLAConfig


def _build_tiny_vla_model():
    text_config = GemmaTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=8,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    vision_config = SiglipVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=28,
        patch_size=14,
        num_channels=3,
    )
    paligemma_config = PaliGemmaConfig(
        text_config=text_config.to_dict(),
        vision_config=vision_config.to_dict(),
        projection_dim=32,
        image_token_index=62,
        vocab_size=64,
    )
    config = VLAConfig.from_paligemma_config(
        paligemma_config,
        paligemma_model_name_or_path='dummy',
        action_dim=7,
        action_horizon=5,
        state_dim=7,
        max_token_len=16,
        num_images=3,
        action_expert_hidden_size=32,
        action_expert_intermediate_size=64,
        action_expert_num_hidden_layers=2,
        action_expert_num_attention_heads=4,
        action_expert_num_key_value_heads=4,
        action_expert_head_dim=8,
    )
    return Pi0VLAForActionPrediction(config)


class _FakeQwenCache:

    def __init__(self, seq_len: int):
        self._seq_len = seq_len

    def get_seq_length(self):
        return self._seq_len


class _FakeQwenTextModel(torch.nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = torch.nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.proj = torch.nn.Linear(config.hidden_size, config.hidden_size)
        self.last_is_causal = None

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        return_dict=True,
        visual_pos_masks=None,
        deepstack_visual_embeds=None,
        **kwargs,
    ):
        self.last_is_causal = getattr(self.config, 'is_causal', True)
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = self.proj(inputs_embeds)
        if visual_pos_masks is not None and deepstack_visual_embeds:
            hidden_states = hidden_states.clone()
            hidden_states[visual_pos_masks] = hidden_states[visual_pos_masks] + deepstack_visual_embeds[0].to(
                hidden_states.dtype)
        cache_len = 0 if past_key_values is None else past_key_values.get_seq_length()
        cache = _FakeQwenCache(cache_len + hidden_states.shape[1]) if use_cache else None
        return SimpleNamespace(last_hidden_state=hidden_states, past_key_values=cache)


class _FakeQwenInnerModel(torch.nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.language_model = _FakeQwenTextModel(config.text_config)
        self.rope_deltas = None

    def get_placeholder_mask(self, input_ids, inputs_embeds, image_features=None, video_features=None):
        special_image_mask = input_ids == self.config.image_token_id
        special_image_mask = special_image_mask.unsqueeze(-1).expand_as(inputs_embeds)
        return special_image_mask, None

    def compute_3d_position_ids(
        self,
        input_ids,
        inputs_embeds,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        past_key_values=None,
        mm_token_type_ids=None,
    ):
        batch_size, seq_len = input_ids.shape
        self.rope_deltas = torch.zeros(batch_size, 1, dtype=torch.long, device=input_ids.device)
        return torch.arange(seq_len, device=input_ids.device).view(1, 1, -1).expand(3, batch_size, -1)


class _FakeQwen3VLForConditionalGeneration(torch.nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = _FakeQwenInnerModel(config)
        self.model.language_model.embed_tokens = torch.nn.Embedding(
            config.text_config.vocab_size, config.text_config.hidden_size, config.text_config.pad_token_id)

    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.language_model.embed_tokens = value

    def get_image_features(self, pixel_values, image_grid_thw, return_dict=True, **kwargs):
        hidden_size = self.config.text_config.hidden_size
        split_sizes = (image_grid_thw.prod(dim=-1)).tolist()
        total = sum(split_sizes)
        image_embeds = torch.arange(total * hidden_size, device=pixel_values.device, dtype=torch.float32)
        image_embeds = image_embeds.view(total, hidden_size)
        pooled = list(torch.split(image_embeds, split_sizes, dim=0))
        deepstack = [torch.ones(total, hidden_size, device=pixel_values.device, dtype=torch.float32)]
        return SimpleNamespace(pooler_output=pooled, deepstack_features=deepstack)


class _FakeQwen3VLConfig:
    model_type = 'qwen3_vl'

    def __init__(self, text_config=None, vision_config=None, image_token_id=99, **kwargs):
        self.text_config = text_config
        self.vision_config = vision_config
        self.image_token_id = image_token_id

    @classmethod
    def from_dict(cls, config_dict):
        text_config = SimpleNamespace(**config_dict['text_config'])
        text_config.is_causal = getattr(text_config, 'is_causal', True)
        vision_config = SimpleNamespace(**config_dict['vision_config'])
        return cls(text_config=text_config, vision_config=vision_config, image_token_id=config_dict['image_token_id'])


def _fake_qwen_runtime():
    return {
        'config_cls': _FakeQwen3VLConfig,
        'model_cls': _FakeQwen3VLForConditionalGeneration,
        'text_model_cls': _FakeQwenTextModel,
        'eager_attention_forward': None,
    }


def _build_tiny_qwen_vla_model(monkeypatch, *, vlm_attention_mode: str):
    monkeypatch.setattr(vla_module, '_import_qwen3_vl_classes', _fake_qwen_runtime)
    config = VLAConfig.from_base_model_config_dict(
        {
            'model_type': 'qwen3_vl',
            'image_token_id': 99,
            'vision_config': {
                'spatial_merge_size': 1,
            },
            'text_config': {
                'vocab_size': 256,
                'hidden_size': 32,
                'intermediate_size': 64,
                'num_hidden_layers': 2,
                'num_attention_heads': 4,
                'num_key_value_heads': 4,
                'head_dim': 8,
                'hidden_act': 'silu',
                'pad_token_id': 0,
                'bos_token_id': 1,
                'eos_token_id': 2,
                'rms_norm_eps': 1e-6,
                'attention_bias': False,
                'attention_dropout': 0.0,
            },
        },
        base_model_name_or_path='dummy',
        action_dim=7,
        action_horizon=5,
        state_dim=7,
        max_token_len=24,
        num_images=3,
        vlm_attention_mode=vlm_attention_mode,
        action_expert_hidden_size=32,
        action_expert_intermediate_size=64,
        action_expert_num_hidden_layers=2,
        action_expert_num_attention_heads=4,
        action_expert_num_key_value_heads=4,
        action_expert_head_dim=8,
    )
    return Pi0VLAForActionPrediction(config)


def test_qwen_vla_config_defaults_match_base_text_dims():
    config = VLAConfig.from_base_model_config_dict(
        {
            'model_type': 'qwen3_vl',
            'image_token_id': 99,
            'vision_config': {
                'spatial_merge_size': 1,
            },
            'text_config': {
                'vocab_size': 256,
                'hidden_size': 2560,
                'intermediate_size': 9728,
                'num_hidden_layers': 36,
                'num_attention_heads': 32,
                'num_key_value_heads': 8,
                'head_dim': 128,
                'pad_token_id': 0,
                'bos_token_id': 1,
                'eos_token_id': 2,
                'rms_norm_eps': 1e-6,
                'attention_bias': False,
                'attention_dropout': 0.0,
            },
        },
        base_model_name_or_path='dummy',
    )

    assert config.action_expert_hidden_size == 2560
    assert config.action_expert_intermediate_size == 9728
    assert config.action_expert_num_hidden_layers == 36
    assert config.action_expert_num_attention_heads == 32
    assert config.action_expert_num_key_value_heads == 8
    assert config.action_expert_head_dim == 128


def test_qwen_vla_honors_separate_hidden_and_intermediate_sizes(monkeypatch):
    monkeypatch.setattr(vla_module, '_import_qwen3_vl_classes', _fake_qwen_runtime)
    config = VLAConfig.from_base_model_config_dict(
        {
            'model_type': 'qwen3_vl',
            'image_token_id': 99,
            'vision_config': {
                'spatial_merge_size': 1,
            },
            'text_config': {
                'vocab_size': 256,
                'hidden_size': 32,
                'intermediate_size': 64,
                'num_hidden_layers': 2,
                'num_attention_heads': 4,
                'num_key_value_heads': 4,
                'head_dim': 8,
                'hidden_act': 'silu',
                'pad_token_id': 0,
                'bos_token_id': 1,
                'eos_token_id': 2,
                'rms_norm_eps': 1e-6,
                'attention_bias': False,
                'attention_dropout': 0.0,
            },
        },
        base_model_name_or_path='dummy',
        action_dim=7,
        action_horizon=5,
        state_dim=7,
        max_token_len=24,
        num_images=3,
        action_expert_hidden_size=48,
        action_expert_intermediate_size=96,
        action_expert_num_hidden_layers=2,
        action_expert_num_attention_heads=4,
        action_expert_num_key_value_heads=4,
        action_expert_head_dim=8,
    )
    model = Pi0VLAForActionPrediction(config)

    assert model.action_expert.config.hidden_size == 48
    assert model.action_expert.config.intermediate_size == 96
    assert model.action_in_proj.in_features == 7
    assert model.action_in_proj.out_features == 48
    assert model.action_out_proj.in_features == 48
    assert model.state_proj.out_features == 48
    assert model.action_time_mlp_in.in_features == 96
    assert model.action_time_mlp_in.out_features == 48


def test_qwen_vla_rejects_kv_head_mismatch(monkeypatch):
    monkeypatch.setattr(vla_module, '_import_qwen3_vl_classes', _fake_qwen_runtime)
    config = VLAConfig.from_base_model_config_dict(
        {
            'model_type': 'qwen3_vl',
            'image_token_id': 99,
            'vision_config': {
                'spatial_merge_size': 1,
            },
            'text_config': {
                'vocab_size': 256,
                'hidden_size': 32,
                'intermediate_size': 64,
                'num_hidden_layers': 2,
                'num_attention_heads': 4,
                'num_key_value_heads': 4,
                'head_dim': 8,
                'hidden_act': 'silu',
                'pad_token_id': 0,
                'bos_token_id': 1,
                'eos_token_id': 2,
                'rms_norm_eps': 1e-6,
                'attention_bias': False,
                'attention_dropout': 0.0,
            },
        },
        base_model_name_or_path='dummy',
        action_expert_num_key_value_heads=2,
    )

    with pytest.raises(ValueError, match='KV heads'):
        Pi0VLAForActionPrediction(config)


def test_qwen_vla_shared_backbone_requires_matching_hidden_size(monkeypatch):
    monkeypatch.setattr(vla_module, '_import_qwen3_vl_classes', _fake_qwen_runtime)
    config = VLAConfig.from_base_model_config_dict(
        {
            'model_type': 'qwen3_vl',
            'image_token_id': 99,
            'vision_config': {
                'spatial_merge_size': 1,
            },
            'text_config': {
                'vocab_size': 256,
                'hidden_size': 32,
                'intermediate_size': 64,
                'num_hidden_layers': 2,
                'num_attention_heads': 4,
                'num_key_value_heads': 4,
                'head_dim': 8,
                'hidden_act': 'silu',
                'pad_token_id': 0,
                'bos_token_id': 1,
                'eos_token_id': 2,
                'rms_norm_eps': 1e-6,
                'attention_bias': False,
                'attention_dropout': 0.0,
            },
        },
        base_model_name_or_path='dummy',
        action_route_mode='shared_backbone_mlp',
        action_expert_hidden_size=48,
    )

    with pytest.raises(ValueError, match='shared_backbone_mlp'):
        Pi0VLAForActionPrediction(config)


def test_vla_forward_smoke():
    model = _build_tiny_vla_model()

    batch_size = 2
    input_ids = torch.randint(0, 60, (batch_size, 16))
    attention_mask = torch.ones_like(input_ids)
    pixel_values = torch.randn(batch_size * 3, 3, 28, 28)
    image_masks = torch.tensor([[1, 1, 1], [1, 0, 1]], dtype=torch.bool)
    state = torch.randn(batch_size, 7)
    actions = torch.randn(batch_size, 5, 7)

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        image_masks=image_masks,
        state=state,
        actions=actions,
    )
    assert outputs.loss is not None
    assert outputs.action_flows.shape == (batch_size, 5, 7)

    sampled = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        image_masks=image_masks,
        state=state,
        actions=None,
        num_inference_steps=2,
    )
    assert sampled.actions.shape == (batch_size, 5, 7)


def test_qwen_vla_forward_smoke_bidirectional(monkeypatch):
    model = _build_tiny_qwen_vla_model(monkeypatch, vlm_attention_mode='bidirectional')

    batch_size = 2
    num_image_tokens = 12
    input_ids = torch.randint(3, 50, (batch_size, 16 + num_image_tokens))
    input_ids[:, 2:2 + num_image_tokens] = 99
    attention_mask = torch.ones_like(input_ids)
    token_type_ids = torch.zeros_like(input_ids)
    token_type_ids[:, 2:2 + num_image_tokens] = 1
    pixel_values = torch.randn(batch_size * 3, 3, 8, 8)
    image_grid_thw = torch.tensor([[1, 2, 2]] * (batch_size * 3), dtype=torch.long)
    state = torch.randn(batch_size, 7)
    actions = torch.randn(batch_size, 5, 7)

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        state=state,
        actions=actions,
        token_type_ids=token_type_ids,
    )
    assert outputs.loss is not None
    assert outputs.action_flows.shape == (batch_size, 5, 7)
    assert model.vlm_language_model.last_is_causal is False

    sampled = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        state=state,
        actions=None,
        token_type_ids=token_type_ids,
        num_inference_steps=2,
    )
    assert sampled.actions.shape == (batch_size, 5, 7)


def test_qwen_vla_forward_smoke_causal(monkeypatch):
    model = _build_tiny_qwen_vla_model(monkeypatch, vlm_attention_mode='causal')

    batch_size = 1
    num_image_tokens = 12
    input_ids = torch.randint(3, 50, (batch_size, 16 + num_image_tokens))
    input_ids[:, 2:2 + num_image_tokens] = 99
    attention_mask = torch.ones_like(input_ids)
    token_type_ids = torch.zeros_like(input_ids)
    token_type_ids[:, 2:2 + num_image_tokens] = 1
    pixel_values = torch.randn(3, 3, 8, 8)
    image_grid_thw = torch.tensor([[1, 2, 2], [1, 2, 2], [1, 2, 2]], dtype=torch.long)
    state = torch.randn(batch_size, 7)
    actions = torch.randn(batch_size, 5, 7)

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        state=state,
        actions=actions,
        token_type_ids=token_type_ids,
    )
    assert outputs.loss is not None
    assert model.vlm_language_model.last_is_causal is True


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    eos_token = '</s>'

    def convert_tokens_to_ids(self, token):
        return 99 if token == '<image>' else 1

    def __call__(self, text, add_special_tokens=True, return_attention_mask=False):
        input_ids = [ord(ch) % 50 + 3 for ch in text]
        if add_special_tokens:
            input_ids = [1] + input_ids
        return {'input_ids': input_ids}


class _FakeImageProcessor:
    size = {'height': 28, 'width': 28}

    def __call__(self, images, return_tensors='pt'):
        return {'pixel_values': torch.zeros(len(images), 3, 28, 28)}


class _FakeProcessor:

    def __init__(self):
        self.tokenizer = _FakeTokenizer()
        self.image_processor = _FakeImageProcessor()
        self.model_info = SimpleNamespace(
            config=SimpleNamespace(
                image_keys=['base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb'],
                num_images=3,
                max_token_len=16,
            ),
            task_type='causal_lm',
            max_model_len=128,
            torch_dtype=torch.float32,
        )
        self.model_meta = SimpleNamespace(is_multimodal=True, task_type='causal_lm')


class _FakeQwenProcessor:

    def __init__(self):
        self.image_token = '<|image_pad|>'
        self.vision_start_token = '<|vision_start|>'
        self.vision_end_token = '<|vision_end|>'
        self.image_token_id = 99
        self.tokenizer = _FakeTokenizer()
        self.image_processor = _FakeImageProcessor()
        self.model_info = SimpleNamespace(
            config=SimpleNamespace(
                base_model_type='qwen3_vl',
                image_keys=['base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb'],
                num_images=3,
                max_token_len=64,
            ),
            task_type='causal_lm',
            max_model_len=128,
            torch_dtype=torch.float32,
        )
        self.model_meta = SimpleNamespace(is_multimodal=True, task_type='causal_lm')

    def __call__(self, images, text, return_tensors='pt'):
        input_ids = torch.tensor([[1, 11, 99, 99, 99, 99, 12, 99, 99, 99, 99, 13, 99, 99, 99, 99, 14, 2]])
        mm_token_type_ids = torch.zeros_like(input_ids)
        mm_token_type_ids[input_ids == 99] = 1
        return {
            'input_ids': input_ids,
            'mm_token_type_ids': mm_token_type_ids,
            'pixel_values': torch.zeros(len(images), 3, 28, 28),
            'image_grid_thw': torch.tensor([[1, 2, 2], [1, 2, 2], [1, 2, 2]], dtype=torch.long),
        }


def test_vla_template_smoke():
    template = VLATemplate(
        _FakeProcessor(),
        TemplateMeta(MLLMTemplateType.vla, prefix=[], prompt=['{{QUERY}}\n'], chat_sep=None, suffix=[],
                     template_cls=VLATemplate),
    )
    template.set_mode('train')

    encoded = template.encode(
        TemplateInputs.from_dict({
            'messages': [{
                'role': 'user',
                'content': 'pick up the cube'
            }],
            'state': [0.1, 0.2, 0.3],
            'actions': [[0.0, 0.1, 0.2], [0.3, 0.4, 0.5]],
            'base_0_rgb': Image.new('RGB', (32, 32), color='red'),
            'right_wrist_0_rgb': Image.new('RGB', (32, 32), color='blue'),
        }))

    assert encoded['pixel_values'].shape == (3, 3, 28, 28)
    assert encoded['image_masks'].tolist() == [True, False, True]
    assert encoded['state'].shape == (3, )
    assert encoded['actions'].shape == (2, 3)

    batch = template.data_collator([encoded, encoded])
    assert batch['input_ids'].shape == (2, 16)
    assert batch['pixel_values'].shape == (6, 3, 28, 28)
    assert batch['image_masks'].shape == (2, 3)
    assert batch['state'].shape == (2, 3)
    assert batch['actions'].shape == (2, 2, 3)


def test_qwen_vla_template_smoke():
    template = VLATemplate(
        _FakeQwenProcessor(),
        TemplateMeta(MLLMTemplateType.vla, prefix=[], prompt=['{{QUERY}}\n'], chat_sep=None, suffix=[],
                     template_cls=VLATemplate),
    )
    template.set_mode('train')

    encoded = template.encode(
        TemplateInputs.from_dict({
            'messages': [{
                'role': 'user',
                'content': 'describe the scene'
            }],
            'state': [0.1, 0.2, 0.3],
            'actions': [[0.0, 0.1, 0.2], [0.3, 0.4, 0.5]],
            'base_0_rgb': Image.new('RGB', (32, 32), color='red'),
            'left_wrist_0_rgb': Image.new('RGB', (32, 32), color='green'),
            'right_wrist_0_rgb': Image.new('RGB', (32, 32), color='blue'),
        }))

    assert 'image_grid_thw' in encoded
    assert 'token_type_ids' in encoded
    assert encoded['pixel_values'].shape == (3, 3, 28, 28)

    batch = template.data_collator([encoded.copy(), encoded.copy()])
    assert batch['image_grid_thw'].shape == (6, 3)
    assert batch['token_type_ids'].shape[0] == 2


def test_qwen3_vl_loader_resolve_norm_device_prefers_local_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 3)

    config = SimpleNamespace(use_cpu_initialization=False)
    device = Qwen3VLLoader._resolve_norm_device(config, torch.device('cpu'))
    assert device == torch.device('cuda', 3)

    cpu_init_config = SimpleNamespace(use_cpu_initialization=True)
    assert Qwen3VLLoader._resolve_norm_device(cpu_init_config, torch.device('cpu')) == torch.device('cpu')
    assert Qwen3VLLoader._resolve_norm_device(config, torch.device('cuda', 1)) == torch.device('cuda', 1)


def test_qwen3_vl_rmsnorm_preserves_input_dtype():
    norm = Qwen3VLRMSNorm(SimpleNamespace(), hidden_size=4)
    hidden_states = torch.randn(2, 4, dtype=torch.bfloat16)
    output = norm(hidden_states)
    assert output.dtype == hidden_states.dtype
