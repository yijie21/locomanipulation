from common import *
# Import the evaluation-only copy without re-wrapping ORT constructor.
import onnxruntime
onnxruntime.InferenceSession.__init__=v._orig_ort_init
import paired_runner
import e01,traceback
from collections import defaultdict
model=CONFIG['policy']
rank=int(sys.argv[1])
tag=f'{model}_{rank}'
device=os.environ['CUDA_VISIBLE_DEVICES']
host=socket.gethostname()
start=time.time()
out=Path('e1e')
out.mkdir(exist_ok=True)
reference=Path(CONFIG['reference'])
def log(event,**kw):
 with open(f'logs/{tag}.jsonl','a') as f:
  print(json.dumps(dict(time=time.time(),event=event,host=host,gpu=device,**kw)),file=f)
protocol=sha(b''.join(Path(p).read_bytes() for p in ['SHA256SUMS','base.json','base.py','official.commit','jobs.json','common.py','paired_runner.py','worker.py']))
class Samples:
 def __init__(self,e,j):
  self.e=e;self.j=j;self.queries=[];self.overrides=[];self.chunks=[];self.q=0;self.extra=0
 def queried(self):return self.q>self.e.step_50hz//10
 def sample_flow_chunks(self,obs,**kw):
  t=self.e.step_50hz
  n=kw['num_particles']
  if n==6:
   stream,q='tangent',self.extra
   self.extra+=1
  else:
   stream,q='base',self.q
   assert t==10*q,(t,q)
   self.q+=1
  st=time.perf_counter()
  x=noise(steerer,self.j,q,n,stream)
  chunks,info=steerer.sample_flow_chunks(obs,init_noise=x,**kw)
  dur=time.perf_counter()-st
  if stream=='base':self.last=info['best_chunk']
  assert np.isfinite(chunks).all()
  self.chunks.append(info['best_chunk'])
  self.queries.append(dict(step=t,candidates=n,stream=stream,index=q,scale=kw.get('flow_guidance_scale',0.),chosen=info['best_idx'],latency_s=dur,noise=sha(x[0].numpy().tobytes())))
  return chunks,info

def episode(j):
 assert model==j['policy']
 st=time.time()
 e=make_env(j)
 sampler=Samples(e,j)
 stats={};actions=[];states=[]
 native_step=e.step
 def on_reset(**kw):
  nonlocal judge
  obs=reset_original(**kw)
  h=statehash(e)
  group=j['job']//8*8
  raw=obs['_raw_ego_rgb']
  if j['pilot']:
   assert json.loads(Path(f'e0/{group}.json').read_text())['initial']==h
   rgb=np.load(f'e0/{group}.npz')['rgb']
  else:
   # Reuse the matching A–D first frame only.
   path=Path(f'initial/{group}_{h}.npy')
   assert path.is_file(),path
   rgb=np.load(path)
  diff=np.abs(raw.astype(float)-rgb)
  stats.update(initial_state_hash=h,image_hash=sha(rgb.tobytes()),raw_image_hash=sha(raw.tobytes()),image_mae=float(diff.mean()),image_max=int(diff.max()))
  assert raw.shape==rgb.shape==(376,672,3) and rgb.dtype==np.uint8 and rgb.std()>1
  obs['_raw_ego_rgb']=rgb.copy()
  obs['video']['head_camera_left']=obs['_raw_ego_rgb'][None,None]
  judge=Judge(e)
  states.append(integration(e))
  assert sha(obs['video']['head_camera_left'].tobytes())==stats['image_hash']
  return obs
 def on_step(a,render_obs):
  obs,info,done,reason=native_step(a,render_obs)
  judge.update(e)
  actions.append(a.copy());states.append(integration(e))
  if done and 'legacy_outcome' not in stats:
   stats.update(legacy_outcome=reason,legacy_step=e.step_50hz)
  if judge.stop and 'official_step' not in stats:stats['official_step']=e.step_50hz
  # Independently latch each result. Continue after a success to avoid censoring the other score.
  stop=('legacy_outcome' in stats and judge.stop is not None) or reason=='fall_down'
  return obs,info,stop,reason
 judge=None
 reset_original=e.reset
 e.reset=on_reset;e.step=on_step
 random.seed(j['policy_seed']);np.random.seed(j['policy_seed']);torch.manual_seed(j['policy_seed'])
 guided=j['critic']=='r3_critic'
 res=paired_runner.run_single_episode_36(env=e,steerer=sampler,manifold=manifold,
   mode='online_manifold_vphi' if guided else 'baseline',stance_offset=j['stance_offset'] if j['suite']=='perturbed' else None,
   pert_seed=j['stance_seed'],critic=critic if guided else None)
 assert len(actions)==e.step_50hz and sampler.q==(len(actions)+9)//10 and np.isfinite(states).all()
 qs=sampler.queries
 for iv in res['interventions']:iv['end_exclusive']=min(len(actions),iv['end_exclusive'])
 np.savez(out/f"{j['job']}.npz",integration=states,actions=actions,selected_chunks=sampler.chunks,**{f'override_{k}':a for k,a in enumerate(sampler.overrides)})
 stats.update(judge.summary())
 if not judge.stop:stats['official_stop']='v5_fall_cutoff'
 stats.update(status='complete',run=Path.cwd().name,protocol_hash=protocol,host=host,gpu=device,worker=tag,
  config_hash=sha((protocol+j['arm']).encode()),noise_stream_hash=sha(str((j['policy_seed'],j['scene_uid'],'base',protocol)).encode()),
  success=stats['legacy_outcome']=='success',legacy_success=stats['legacy_outcome']=='success',
  fall=res['outcome']=='fall_down',steps=e.step_50hz,physics_steps=e.step_50hz*e.substeps_50hz,warmup_steps=30*e.substeps_50hz,
  queries=qs,first_guidance_step=0 if guided else None,first_nonanchor=next((q['step'] for q in qs if q['chosen'] and q['stream']=='base'),None),
  interventions=res['interventions'],inference_s=sum(x['latency_s'] for x in qs),start=st,end=time.time(),wall_s=time.time()-st)
 ref=json.loads((reference/'e1'/f"{j['job']}.json").read_text())
 for key in ('initial_state_hash','image_hash'):
  assert stats[key]==ref[key],(key,j['job'])
 for q,r in zip(qs,ref['queries']):
  assert q['noise']==r['noise'] and q['step']==r['step']
 assert all(q['candidates']==1 and q['stream']=='base' for q in qs)
 stats['reference_protocol_hash']=ref['protocol_hash']
 stats['reference_arm']='A'
 stats['model_revision']=CONFIG['revision']
 dump(out/f"{j['job']}.json",dict(**j,**stats))
 log('complete',job=j['job'],wall_s=stats['wall_s'])
 print('DONE',j['job'],j['arm'],j['task_id'],stats['legacy_outcome'],stats['official_stop'],round(stats['wall_s'],1),flush=True)
 e.reset=reset_original;e.step=native_step
 e.close()

def run():
 global steerer,manifold,critic
 log('load',protocol=protocol)
 steerer,manifold=init()
 critic=None
 assert 0<=rank<8
 # Rotate tasks and replicates so each task spans ranks.
 for slot in range(5):
  for k in range(4):
   task=(rank+2*k+slot)%8
   rep=k
   idx=128*slot+16*task+4*rep
   j=dict(jobs[idx],arm='E',policy=model,critic='off')
   if (out/f'{idx}.json').exists():
    assert json.loads((out/f'{idx}.json').read_text())['protocol_hash']==protocol
    continue
   for attempt in range(2):
    log('start',job=idx,attempt=attempt)
    try:
     episode(j);break
    except Exception:
     log('exception',job=idx,detail=traceback.format_exc())
     traceback.print_exc()
     if attempt: raise
     torch.cuda.empty_cache()
  if slot==0:
   deadline=time.time()+900
   while not all((out/f'{i}.json').exists() for i in range(0,128,4)):
    if time.time()>deadline:raise TimeoutError('incomplete pilot')
    time.sleep(4)
   log('pilot_validated')
 log('complete_worker')
try:run()
finally:
 import locoman_36tasks_env
 locoman_36tasks_env._cleanup_cached_renderers_36()
 log('exit')
