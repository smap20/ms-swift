import os
import subprocess
from pathlib import Path

import pytest
import torch


CHECKPOINT_ROOT = Path('/mnt/ms-swift_workspace/models/openpi-assets/checkpoints')
OPENPI_PYTHON = Path('/mnt/ms-swift_workspace/openpi/.venv/bin/python')
SCRIPT_PATH = Path(__file__).resolve().parents[2] / 'scripts' / 'openpi_vla_parity_check.py'
REPO_ROOT = Path(__file__).resolve().parents[2]
OPENPI_SRC = Path('/mnt/ms-swift_workspace/openpi/src')


@pytest.mark.skipif(not CHECKPOINT_ROOT.exists(), reason='OpenPI checkpoints are not available.')
@pytest.mark.skipif(not OPENPI_PYTHON.exists(), reason='openpi/.venv Python runtime is not available.')
def test_vla_openpi_parity():
    if os.environ.get('RUN_OPENPI_VLA_PARITY', '0') != '1':
        pytest.skip('Set RUN_OPENPI_VLA_PARITY=1 to run this integration parity test.')

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    cmd = [
        str(OPENPI_PYTHON),
        str(SCRIPT_PATH),
        '--checkpoint-root',
        str(CHECKPOINT_ROOT),
        '--sample-root',
        str(CHECKPOINT_ROOT / 'pytorch_inference_samples'),
        '--models',
        'pi0',
        'pi05',
        '--device',
        device,
        '--dtype',
        'bfloat16',
    ]
    env = os.environ.copy()
    pythonpath_items = [str(REPO_ROOT), str(OPENPI_SRC)]
    if env.get('PYTHONPATH'):
        pythonpath_items.append(env['PYTHONPATH'])
    env['PYTHONPATH'] = os.pathsep.join(pythonpath_items)
    subprocess.run(cmd, check=True, env=env)
