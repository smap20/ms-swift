import json
import os
import subprocess
from pathlib import Path

import pytest
import torch
import transformers
from PIL import Image
from transformers import PretrainedConfig

from swift.model import get_model_processor
from swift.model.models.vla import VLAConfig


QWEN3_VL_4B = Path('/mnt/starvla_workspace/checkpoints/Qwen3-VL-4B-Instruct')
QWEN3_VL_32B = Path('/mnt/starvla_workspace/checkpoints/Qwen3-VL-32B-Instruct')
REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_PYTHON = REPO_ROOT / '.venv' / 'bin' / 'python'
SCRIPT_PATH = REPO_ROOT / 'scripts' / 'qwen3_vla_32b_parity_check.py'
PP_PARITY_SCRIPT_PATH = REPO_ROOT / 'scripts' / 'vla_parallel_parity.py'
HAS_QWEN3_VL = hasattr(transformers, 'Qwen3VLConfig') and hasattr(transformers, 'Qwen3VLForConditionalGeneration')


def _build_qwen_prompt(processor, num_images: int, prompt: str) -> str:
    image_token = getattr(processor, 'image_token', '<|image_pad|>')
    vision_start_token = getattr(processor, 'vision_start_token', '<|vision_start|>')
    vision_end_token = getattr(processor, 'vision_end_token', '<|vision_end|>')
    return '\n'.join([f'{vision_start_token}{image_token}{vision_end_token}' for _ in range(num_images)] + [prompt])


@pytest.mark.skipif(not HAS_QWEN3_VL, reason='Current transformers runtime does not provide Qwen3-VL classes.')
@pytest.mark.parametrize('checkpoint_dir', [QWEN3_VL_4B, QWEN3_VL_32B])
def test_qwen3_vla_local_config_and_processor_smoke(checkpoint_dir: Path):
    if not checkpoint_dir.exists():
        pytest.skip(f'Checkpoint directory is not available: {checkpoint_dir}')

    config_dict = PretrainedConfig.get_config_dict(str(checkpoint_dir))[0]
    config = VLAConfig.from_base_model_config_dict(config_dict, base_model_name_or_path=str(checkpoint_dir))
    assert config.base_model_type == 'qwen3_vl'
    assert config.action_expert_hidden_size == config_dict['text_config']['hidden_size']
    assert config.action_expert_intermediate_size == config_dict['text_config']['intermediate_size']

    _, processor = get_model_processor(str(checkpoint_dir), model_type='vla', load_model=False)
    assert processor is not None


@pytest.mark.skipif(not HAS_QWEN3_VL, reason='Current transformers runtime does not provide Qwen3-VL classes.')
def test_qwen3_vla_local_4b_sample_smoke():
    if os.environ.get('RUN_QWEN3_VLA_LOCAL_SMOKE', '0') != '1':
        pytest.skip('Set RUN_QWEN3_VLA_LOCAL_SMOKE=1 to run the local 4B Qwen3-VL VLA smoke test.')
    if not QWEN3_VL_4B.exists():
        pytest.skip(f'Checkpoint directory is not available: {QWEN3_VL_4B}')

    device_map = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model, processor = get_model_processor(
        str(QWEN3_VL_4B),
        model_type='vla',
        torch_dtype=torch_dtype,
        device_map=device_map,
    )
    model.eval()

    images = [Image.new('RGB', (224, 224), color=(i * 40, i * 40, i * 40)) for i in range(3)]
    inputs = processor(images=images, text=[_build_qwen_prompt(processor, len(images), 'pick up the blue block')],
                       return_tensors='pt')

    device = next(model.parameters()).device
    feed = {
        'input_ids': inputs['input_ids'].to(device),
        'attention_mask': inputs['attention_mask'].to(device),
        'pixel_values': inputs['pixel_values'].to(device=device, dtype=next(model.parameters()).dtype),
        'image_grid_thw': inputs['image_grid_thw'].to(device),
        'state': torch.zeros(1, model.config.state_dim, device=device, dtype=torch.float32),
        'num_inference_steps': 1,
    }
    if 'mm_token_type_ids' in inputs:
        feed['token_type_ids'] = inputs['mm_token_type_ids'].to(device)

    for mode in ('bidirectional', 'causal'):
        model.config.vlm_attention_mode = mode
        with torch.no_grad():
            actions = model.sample_actions(**feed)
        assert actions.shape == (1, model.config.action_horizon, model.config.action_dim)


@pytest.mark.skipif(not HAS_QWEN3_VL, reason='Current transformers runtime does not provide Qwen3-VL classes.')
def test_qwen3_vla_local_32b_load_smoke():
    if os.environ.get('RUN_QWEN3_VLA_LOCAL_32B', '0') != '1':
        pytest.skip('Set RUN_QWEN3_VLA_LOCAL_32B=1 to run the local 32B Qwen3-VL VLA load smoke test.')
    if not QWEN3_VL_32B.exists():
        pytest.skip(f'Checkpoint directory is not available: {QWEN3_VL_32B}')

    torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model, _ = get_model_processor(
        str(QWEN3_VL_32B),
        model_type='vla',
        torch_dtype=torch_dtype,
        device_map='auto' if torch.cuda.is_available() else 'cpu',
    )
    model.eval()

    assert model.config.base_model_type == 'qwen3_vl'
    if torch.cuda.is_available():
        assert getattr(model, 'hf_device_map', None)


@pytest.mark.skipif(not HAS_QWEN3_VL, reason='Current transformers runtime does not provide Qwen3-VL classes.')
def test_qwen3_vla_local_32b_prefix_parity_script(tmp_path: Path):
    if os.environ.get('RUN_QWEN3_VLA_32B_PARITY', '0') != '1':
        pytest.skip('Set RUN_QWEN3_VLA_32B_PARITY=1 to run the local 32B Qwen3-VL parity script.')
    if not QWEN3_VL_32B.exists():
        pytest.skip(f'Checkpoint directory is not available: {QWEN3_VL_32B}')
    if not REPO_PYTHON.exists():
        pytest.skip(f'Repo Python runtime is not available: {REPO_PYTHON}')
    if torch.cuda.device_count() < 8:
        pytest.skip('The 32B parity script requires 8 visible CUDA devices.')

    output_root = tmp_path / 'qwen3_vla_32b_parity'
    cmd = [
        str(REPO_PYTHON),
        str(SCRIPT_PATH),
        '--model-dir',
        str(QWEN3_VL_32B),
        '--output-root',
        str(output_root),
        '--label',
        'pytest',
        '--no-save-actions',
        '--mg-tp-size',
        '8',
        '--hf-device-map',
        'auto',
        '--hf-max-memory-gib-per-gpu',
        '72',
        '--torch-dtype',
        'bfloat16',
    ]
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))

    reports = sorted(output_root.glob('pytest_*/report.json'))
    assert reports, f'No report.json produced under {output_root}'
    report = json.loads(reports[-1].read_text())
    assert report['model_dir'] == str(QWEN3_VL_32B)
    assert report['mg_tp_size'] == 8
    assert report['prefix_shape'] == [1, 206, 5120]


@pytest.mark.skipif(not HAS_QWEN3_VL, reason='Current transformers runtime does not provide Qwen3-VL classes.')
def test_qwen3_vla_local_tp_pp_parity_script(tmp_path: Path):
    if os.environ.get('RUN_QWEN3_VLA_PP_PARITY', '0') != '1':
        pytest.skip('Set RUN_QWEN3_VLA_PP_PARITY=1 to run the local TP/PP parity script.')
    if not QWEN3_VL_4B.exists():
        pytest.skip(f'Checkpoint directory is not available: {QWEN3_VL_4B}')
    if not REPO_PYTHON.exists():
        pytest.skip(f'Repo Python runtime is not available: {REPO_PYTHON}')
    if torch.cuda.device_count() < 4:
        pytest.skip('The TP/PP parity script requires 4 visible CUDA devices.')

    output_root = tmp_path / 'qwen3_vla_parallel_parity'
    cmd = [
        str(REPO_PYTHON),
        str(PP_PARITY_SCRIPT_PATH),
        '--model-dir',
        str(QWEN3_VL_4B),
        '--output-root',
        str(output_root),
        '--label',
        'pytest',
        '--layouts',
        '1x1',
        '2x1',
        '1x2',
        '2x2',
        '--torch-dtype',
        'bfloat16',
        '--num-inference-steps',
        '1',
        '--max-abs-threshold',
        '5e-4',
    ]
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))

    reports = sorted(output_root.glob('pytest_*/report.json'))
    assert reports, f'No report.json produced under {output_root}'
    report = json.loads(reports[-1].read_text())
    assert report['model_dir'] == str(QWEN3_VL_4B)
    assert report['comparison']['all_pass'] is True
    assert [layout['layout'] for layout in report['layouts']] == ['tp1_pp1', 'tp2_pp1', 'tp1_pp2', 'tp2_pp2']
