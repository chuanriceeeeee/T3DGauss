"""Exercise real optimizer checkpoint restoration without altering the main run."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[1]
report={}
for stage in ('geometry','materials'):
    with tempfile.TemporaryDirectory(prefix='resume_',dir=ROOT/'outputs') as temp:
        run=Path(temp)
        shutil.copytree(ROOT/'outputs/pipeline_smoke/geometry',run/'geometry')
        if stage=='materials':shutil.copytree(ROOT/'outputs/pipeline_smoke/materials',run/'materials')
        previous=json.loads((run/stage/'run.json').read_text())
        step=previous.get('steps',previous['args']['steps'])+2
        result=subprocess.run([sys.executable,str(ROOT/'scripts/pipeline.py'),stage,
            '--dataset',str(ROOT/'data/sphere_smoke_v1'),'--run',str(run),'--resume','--steps',str(step)],
            capture_output=True,text=True)
        if result.returncode:raise RuntimeError(result.stdout+result.stderr)
        updated=json.loads((run/stage/'run.json').read_text())
        assert updated['history'][-1]['step']==step
        if stage=='materials':
            sys.path.insert(0,str(ROOT))
            from t3dgs.asset import load_asset
            load_asset(run/'asset')
        report[stage]={'status':'PASS','resumed_to_step':step}
path=ROOT/'outputs/environment/pipeline-resume.json'
path.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
