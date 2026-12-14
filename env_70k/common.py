import os,sys,hashlib,json,pickle,time,random,copy,socket
from pathlib import Path
from base import CONFIG,prepare_base
import g1_sonic_config
import agent_guided_36tasks_runner as v
import torch,numpy as np,mujoco as mj
from e01 import seed
from eval.sync_eval_mujoco_gr00t.scoring import checker_for
jobs=json.loads(Path('jobs.json').read_text())
ck=v.MVP/'checkpoints'
spec=mj.mjtState.mjSTATE_INTEGRATION
def sha(b): return hashlib.sha256(b).hexdigest()
def integration(e):
 a=np.empty(mj.mj_stateSize(e.mjModel,spec))
 mj.mj_getState(e.mjModel,e.mjData,a,spec)
 return a
def statehash(e):
 s=e.take_snapshot()
 return sha(integration(e).tobytes()+pickle.dumps(vars(s),protocol=4))
def init(model=CONFIG['policy']):
 global policy
 assert torch.cuda.device_count()==1
 torch.manual_seed(123)
 manifold=v.build_or_load_sonic_manifold(ck/'sonic_manifold_basis.npz')
 assert model==CONFIG['policy']
 policy=v.Gr00tPolicy(embodiment_tag=v.EmbodimentTag.UNITREE_G1_SONIC,model_path=str(prepare_base()),device='cuda:0')
 assert policy.embodiment_tag.value==CONFIG['embodiment']
 steerer=v.Gr00tFlowSteerer(policy,manifold=manifold)
 keys=policy.modality_configs['action'].modality_keys
 assert list(keys)==['motion_token','left_hand_close','right_hand_close']
 x=np.random.default_rng(13).uniform(-1,1,(1,40,steerer.ah.action_dim)).astype('f')
 ref=policy.processor.decode_action(x,policy.embodiment_tag)
 y=np.concatenate([ref[k] for k in keys],-1)
 delta=float(abs(steerer.decode_normalized_torch(torch.tensor(x,device='cuda'),False).cpu().numpy()-y).max())
 print('decode',model,keys,delta,'versions',torch.__version__,mj.__version__,flush=True)
 assert delta<1e-5
 return steerer,manifold
def noise(s,j,q,count,stream='base'):
 return torch.stack([torch.randn((s.ah.config.action_horizon,s.ah.action_dim),generator=torch.Generator().manual_seed(seed(j['policy_seed'],j['scene_uid'],stream,q,k))) for k in range(count)])
def make_env(j):
 e=v.LocoMan36TasksEnv(j['task_id'],scene_idx=j['scene_idx'],split='train_raw',render_dual=False)
 assert sha(e.xml_path.read_bytes())==j['xml_hash'] and e.spec['timeout_s']==j['timeout_s']
 return e
def reset(e,j):
 random.seed(j['policy_seed']);np.random.seed(j['policy_seed']);torch.manual_seed(j['policy_seed'])
 return e.reset(stance_offset_xy_yaw=j['stance_offset'] if j['suite']=='perturbed' else None,settle_ticks=30)
class Judge:
 def __init__(self,e):
  self.checker=checker_for(e.task_id)(e.mjModel,hold_seconds=0.)
  self.falls=0
  self.stop=None
  self.update(e)
 def update(self,e):
  if self.stop: return
  d=e.mjData
  r=self.r=self.checker.evaluate(d,e.step_50hz*.02)
  if not e.step_50hz:return
  fell=not getattr(self.checker,'handles_fall_detection',False) and (d.xpos[e._pelvis_id,2]<.4 or d.xmat[e._pelvis_id,8]<.25)
  self.falls=self.falls+1 if fell else 0
  if r.get('failure'): self.stop='task_failure'
  elif r['success']: self.stop='success'
  elif self.falls>=25:self.stop='robot_fell'
  elif e.step_50hz>=e.spec['max_steps_50hz']:self.stop='timeout'
 def summary(self):
  return dict(official_score=self.r['score'],official_max=self.r['max_score'],official_success=self.stop=='success',official_stop=self.stop,stages=self.r['step_results'],initial_goal=self.r['initial_goal_satisfied'])
def dump(path,obj):
 p=Path(path)
 tmp=p.with_suffix('.tmp')
 tmp.write_text(json.dumps(obj,ensure_ascii=False,default=lambda x:x.item(),allow_nan=False))
 tmp.replace(p)
