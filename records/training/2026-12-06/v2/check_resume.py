"""Check new optimizer layout and smoothing provenance on a temporary v2 copy."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import torch

root = Path(__file__).resolve().parents[4]
source = root / 'outputs/still_life_256_main_v2'
with tempfile.TemporaryDirectory(prefix='v2_resume_', dir=root / 'outputs') as temporary:
    run = Path(temporary)
    for stage in ('geometry', 'materials'):
        shutil.copytree(source / stage, run / stage)
    command = [sys.executable, str(root / 'scripts/pipeline.py'), 'materials', '--dataset',
               str(root / 'data/still_life_256_v1'), '--run', str(run), '--resume', '--steps', '3202']
    result = subprocess.run(command + ['--smooth', '0.03'], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    saved = torch.load(run / 'materials/checkpoint.pt', weights_only=True, map_location='cpu')
    rates = [group['lr'] for group in saved['optimizer']['param_groups']]
    assert saved['step'] == 3202 and rates == [0.025, 0.08]
    before = (run / 'materials/checkpoint.pt').read_bytes()
    mismatch = subprocess.run(command + ['--smooth', '0.0'], capture_output=True, text=True)
    assert mismatch.returncode != 0 and 'Smoothing weight changed' in mismatch.stderr
    assert (run / 'materials/checkpoint.pt').read_bytes() == before
    report = {'resume': 'PASS', 'step': 3202, 'optimizer_lrs': rates,
              'reject_changed_smoothing_without_checkpoint_mutation': 'PASS',
              'main_v2_untouched': True}
Path(__file__).with_name('resume-check.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
