from common import *
import locoman_36tasks_env as envmod
from base import CONFIG
def check():
 s,_=init()
 j=jobs[0];e=make_env(j)
 obs=reset(e,j)
 h=statehash(e)
 ref=json.loads(Path('e0/0.json').read_text())
 assert ref['initial']==h
 rgb=np.load('e0/0.npz')['rgb']
 obs['video']['head_camera_left']=rgb[None,None];obs['_raw_ego_rgb']=rgb
 x=noise(s,j,0,1)
 features=s.encode_obs_once(obs)
 idx=int(features['embodiment_id'].reshape(-1)[0].item())
 assert idx==CONFIG['slot'],idx
 a,_=s.sample_flow_chunks(obs,num_particles=1,init_noise=x,apply_fsq=False)
 assert a.shape==(1,40,66) and np.isfinite(a).all()
 for act in a[0,:10]:
  _,_,done,status=e.step(act,False)
  assert not done
 assert np.isfinite(integration(e)).all()
 # Verify the native policy's public inference path independently.
 obs=e.get_gr00t_obs()
 decoded,_=s.policy.get_action({k:obs[k] for k in ['video','state','language']})
 b=np.concatenate([decoded[k] for k in ['motion_token','left_hand_close','right_hand_close']],axis=-1)
 assert b.shape==a.shape and np.isfinite(b).all()
 result=dict(host=socket.gethostname(),model=CONFIG['policy'],revision=CONFIG['revision'],slot=idx,task=j['task_id'],state_hash=h,steps=e.step_50hz,action_shape=list(a.shape),native_shape=list(b.shape),query_hash=sha(x[0].numpy().tobytes()),output_hash=sha(a.tobytes()),finite=True)
 print('VERIFIED',result,flush=True)
 dump('smoke.json',result)
try:check()
finally:envmod._cleanup_cached_renderers_36()
