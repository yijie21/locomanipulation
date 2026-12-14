from pathlib import Path
import os,json,hashlib
HOME=Path(__file__).resolve().parent
CONFIG=json.loads((HOME/'base.json').read_text())
CHECKPOINT=Path(CONFIG['checkpoint'])
COSMOS=Path(CONFIG['cosmos'])
def prepare_base():
 from eval.sync_eval_mujoco_gr00t.checkpoint import validate,prepare
 os.environ['XDG_CACHE_HOME']=str(CHECKPOINT.parent/'runtime')
 contract=validate(CHECKPOINT)
 assert contract['embodiment']==CONFIG['embodiment']
 assert json.loads((CHECKPOINT/'embodiment_id.json').read_text())[CONFIG['embodiment']]==CONFIG['slot']
 assert (CHECKPOINT/'SHA256SUMS').read_bytes()==(HOME/'SHA256SUMS').read_bytes()
 path=prepare(CHECKPOINT,COSMOS)
 print('OFFICIAL_BASE',path,contract,flush=True)
 return path
if __name__=='__main__':
 path=prepare_base()
 (HOME/'runtime.json').write_text(json.dumps(dict(**CONFIG,runtime=str(path)),indent=2))
