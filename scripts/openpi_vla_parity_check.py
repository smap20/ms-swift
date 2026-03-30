#!/usr/bin/env python3
import argparse
import json
import os
import pathlib
import subprocess
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch

from swift.model.models.vla import Pi0VLAForActionPrediction, VLAConfig, _ensure_openpi_vla_checkpoint


DEFAULT_CHECKPOINT_ROOT = pathlib.Path('/mnt/ms-swift_workspace/models/openpi-assets/checkpoints')
DEFAULT_SAMPLE_ROOT = DEFAULT_CHECKPOINT_ROOT / 'pytorch_inference_samples'
DEFAULT_OPENPI_PYTHON = pathlib.Path('/mnt/ms-swift_workspace/openpi/.venv/bin/python')
DEFAULT_EXPORT_SCRIPT = pathlib.Path('/mnt/ms-swift_workspace/openpi/scripts/export_pytorch_inference_samples.py')


@dataclass(frozen=True)
class ModelSpec:
    name: str
    checkpoint_dir: pathlib.Path
    pytorch_checkpoint_dir: pathlib.Path
    sample_dir: pathlib.Path


def _make_specs(checkpoint_root: pathlib.Path, sample_root: pathlib.Path) -> Dict[str, ModelSpec]:
    return {
        'pi0': ModelSpec(
            name='pi0',
            checkpoint_dir=checkpoint_root / 'pi0_base',
            pytorch_checkpoint_dir=checkpoint_root / 'pi0_base_pytorch',
            sample_dir=sample_root / 'pi0',
        ),
        'pi05': ModelSpec(
            name='pi05',
            checkpoint_dir=checkpoint_root / 'pi05_base',
            pytorch_checkpoint_dir=checkpoint_root / 'pi05_base_pytorch',
            sample_dir=sample_root / 'pi05',
        ),
    }


def _prepare_inputs(sample_dir: pathlib.Path, device: torch.device):
    observation = np.load(sample_dir / 'observation_input.npz')
    noise = np.load(sample_dir / 'noise.npy')
    reference = np.asarray(np.load(sample_dir / 'raw_model_actions.npy'), dtype=np.float32)

    image_keys = ['base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb']
    images = [torch.from_numpy(observation[f'image__{key}']) for key in image_keys]
    pixel_values = torch.stack(images, dim=0).to(device=device, dtype=torch.float32)

    image_masks = torch.tensor(
        [[
            bool(observation['image_mask__base_0_rgb']),
            bool(observation['image_mask__left_wrist_0_rgb']),
            bool(observation['image_mask__right_wrist_0_rgb']),
        ]],
        dtype=torch.bool,
        device=device,
    )
    input_ids = torch.from_numpy(observation['tokenized_prompt']).unsqueeze(0).to(device=device, dtype=torch.long)
    attention_mask = torch.from_numpy(observation['tokenized_prompt_mask']).unsqueeze(0).to(device=device, dtype=torch.bool)
    state = torch.from_numpy(observation['state']).unsqueeze(0).to(device=device, dtype=torch.float32)
    noise = torch.from_numpy(noise).unsqueeze(0).to(device=device, dtype=torch.float32)
    return input_ids, attention_mask, pixel_values, image_masks, state, noise, reference


def _run_openpi_reference(spec: ModelSpec, device: torch.device, num_inference_steps: int) -> np.ndarray:
    from openpi.models import model as _model
    from openpi.models import pi0_config
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    import safetensors.torch

    observation = np.load(spec.sample_dir / 'observation_input.npz')
    noise = np.load(spec.sample_dir / 'noise.npy').astype(np.float32)

    obs_dict = {
        'image': {
            'base_0_rgb': torch.from_numpy(observation['image__base_0_rgb']).unsqueeze(0).to(device=device),
            'left_wrist_0_rgb': torch.from_numpy(observation['image__left_wrist_0_rgb']).unsqueeze(0).to(device=device),
            'right_wrist_0_rgb': torch.from_numpy(observation['image__right_wrist_0_rgb']).unsqueeze(0).to(device=device),
        },
        'image_mask': {
            'base_0_rgb': torch.tensor([bool(observation['image_mask__base_0_rgb'])], device=device),
            'left_wrist_0_rgb': torch.tensor([bool(observation['image_mask__left_wrist_0_rgb'])], device=device),
            'right_wrist_0_rgb': torch.tensor([bool(observation['image_mask__right_wrist_0_rgb'])], device=device),
        },
        'state': torch.from_numpy(observation['state']).unsqueeze(0).to(device=device),
        'tokenized_prompt': torch.from_numpy(observation['tokenized_prompt']).unsqueeze(0).to(device=device, dtype=torch.long),
        'tokenized_prompt_mask': torch.from_numpy(observation['tokenized_prompt_mask']).unsqueeze(0).to(
            device=device, dtype=torch.bool),
    }
    obs = _model.Observation.from_dict(obs_dict)
    noise_t = torch.from_numpy(noise).unsqueeze(0).to(device=device, dtype=torch.float32)

    openpi_model = PI0Pytorch(
        pi0_config.Pi0Config(
            action_horizon=50,
            pi05=(spec.name == 'pi05'),
            pytorch_compile_mode=None,
        )).to(device=device).eval()
    safetensors.torch.load_model(openpi_model, spec.pytorch_checkpoint_dir / 'model.safetensors')
    with torch.no_grad():
        actions = openpi_model.sample_actions(str(device), obs, noise=noise_t, num_steps=num_inference_steps)
    return actions[0].detach().cpu().to(dtype=torch.float32).numpy()


def _regenerate_reference_samples(
    *,
    checkpoint_root: pathlib.Path,
    sample_root: pathlib.Path,
    models: List[str],
    device: str,
    openpi_python: pathlib.Path,
    export_script: pathlib.Path,
) -> None:
    cmd = [
        str(openpi_python),
        str(export_script),
        '--checkpoint-root',
        str(checkpoint_root),
        '--output-root',
        str(sample_root),
        '--device',
        device,
        '--models',
        *models,
    ]
    env = os.environ.copy()
    openpi_src = export_script.parent.parent / 'src'
    pythonpath_items = [str(openpi_src)]
    if env.get('PYTHONPATH'):
        pythonpath_items.append(env['PYTHONPATH'])
    env['PYTHONPATH'] = os.pathsep.join(pythonpath_items)
    subprocess.run(cmd, check=True, env=env)


def _load_model(model_dir: pathlib.Path, device: torch.device, dtype: torch.dtype) -> Pi0VLAForActionPrediction:
    converted_dir = pathlib.Path(_ensure_openpi_vla_checkpoint(str(model_dir)))
    config = VLAConfig.from_pretrained(converted_dir)
    model = Pi0VLAForActionPrediction.from_pretrained(
        converted_dir,
        config=config,
        trust_remote_code=True,
        torch_dtype=dtype,
    )
    if dtype == torch.bfloat16:
        model.apply_openpi_precision_policy(torch.bfloat16)
    else:
        model = model.to(dtype=dtype)
    model = model.to(device=device)
    model.eval()
    return model


def _resolve_runtime_dtype(requested: str, device: torch.device) -> torch.dtype:
    if requested == 'float32':
        return torch.float32
    if requested == 'bfloat16' and device.type == 'cpu':
        return torch.float32
    return torch.bfloat16


def _compare(pred: np.ndarray, ref: np.ndarray, *, atol: float, rtol: float):
    abs_err = np.abs(pred - ref)
    rel_err = abs_err / np.maximum(np.abs(ref), 1e-8)
    return {
        'pass': bool(np.allclose(pred, ref, atol=atol, rtol=rtol)),
        'max_abs': float(abs_err.max()),
        'mean_abs': float(abs_err.mean()),
        'p99_abs': float(np.quantile(abs_err, 0.99)),
        'max_rel': float(rel_err.max()),
        'mean_rel': float(rel_err.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description='Run OpenPI <-> ms-swift VLA parity checks for pi0/pi0.5.')
    parser.add_argument('--checkpoint-root', type=pathlib.Path, default=DEFAULT_CHECKPOINT_ROOT)
    parser.add_argument('--sample-root', type=pathlib.Path, default=DEFAULT_SAMPLE_ROOT)
    parser.add_argument('--models', nargs='+', choices=['pi0', 'pi05'], default=['pi0', 'pi05'])
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--dtype', choices=['bfloat16', 'float32'], default='bfloat16')
    parser.add_argument('--num-inference-steps', type=int, default=10)
    parser.add_argument('--atol', type=float, default=2e-3)
    parser.add_argument('--rtol', type=float, default=2e-3)
    parser.add_argument('--regenerate-reference', action='store_true')
    parser.add_argument('--openpi-python', type=pathlib.Path, default=DEFAULT_OPENPI_PYTHON)
    parser.add_argument('--export-script', type=pathlib.Path, default=DEFAULT_EXPORT_SCRIPT)
    parser.add_argument('--report-path', type=pathlib.Path, default=None)
    args = parser.parse_args()

    checkpoint_root = args.checkpoint_root.expanduser().resolve()
    sample_root = args.sample_root.expanduser().resolve()
    device = torch.device(args.device)
    runtime_dtype = _resolve_runtime_dtype(args.dtype, device)

    if args.regenerate_reference:
        _regenerate_reference_samples(
            checkpoint_root=checkpoint_root,
            sample_root=sample_root,
            models=args.models,
            device=args.device,
            openpi_python=args.openpi_python.expanduser(),
            export_script=args.export_script.expanduser(),
        )

    specs = _make_specs(checkpoint_root, sample_root)
    report = {
        'device': args.device,
        'dtype': str(runtime_dtype),
        'num_inference_steps': args.num_inference_steps,
        'atol': args.atol,
        'rtol': args.rtol,
        'models': {},
    }

    all_pass = True
    for model_name in args.models:
        spec = specs[model_name]
        model = _load_model(spec.checkpoint_dir, device=device, dtype=runtime_dtype)
        input_ids, attention_mask, pixel_values, image_masks, state, noise, reference_file = _prepare_inputs(
            spec.sample_dir, device)
        reference_openpi = _run_openpi_reference(spec, device=device, num_inference_steps=args.num_inference_steps)
        with torch.no_grad():
            pred = model.sample_actions(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_masks=image_masks,
                state=state,
                noise=noise,
                num_inference_steps=args.num_inference_steps,
            )
        pred = pred[0].detach().cpu().to(dtype=torch.float32).numpy()
        result = _compare(pred, reference_openpi, atol=args.atol, rtol=args.rtol)
        result['export_file_vs_openpi'] = _compare(reference_file, reference_openpi, atol=args.atol, rtol=args.rtol)
        report['models'][model_name] = result
        all_pass = all_pass and result['pass']

    report['all_pass'] = all_pass
    text = json.dumps(report, indent=2)
    print(text)
    if args.report_path is not None:
        args.report_path.expanduser().resolve().write_text(text)
    if not all_pass:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
