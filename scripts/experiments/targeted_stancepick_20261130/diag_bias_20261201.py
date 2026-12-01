import json, sys, os, glob, numpy as np
O='/workspace/code/locomanipulation-selfwm/outputs/'
RUNS={'walk':O+'targeted_20261130/test_dex1/{t}/{t}_{a}.jsonl',
      'stand_old':O+'targeted_20261130/test_stance/scalebfm/{t}/{t}_{a}.jsonl',
      'stand_new':O+'targeted_stancepick_20261130/test/{t}/{t}_{a}.jsonl'}
def rot6_to_R(r):
    a=np.array(r[:3]);b=np.array(r[3:]); a/=np.linalg.norm(a); b=b-a*(a@b); b/=np.linalg.norm(b); return np.c_[a,b,np.cross(a,b)]
for task in ['PianoPress','ButtonPress','ShelfPick']:
  for name,pat in RUNS.items():
    p=pat.format(t=task,a='RDT')
    rows=[json.loads(l) for l in open(p)]
    out={'htip':[],'h13':[],'hp':[]}; frac=[]; succ=[]; att=[]
    for r in rows:
        e=next((s for s in r['stages'] if s['stage']=='entry'),None)
        c=e and e.get('correct')
        if not c or 'land_htip' not in c: continue
        for k in out: out[k].append(np.subtract(c['land_'+k],c['pred_'+k])*100)
        att.append(c.get('pred_att_deg',np.nan))
        pr=r.get('press') or {}
        frac.append(pr['frac'][pr['target']] if pr.get('frac') else np.nan); succ.append(bool(r.get('success_45')))
    s=f"{task:11s} {name:9s}"
    for k,v in out.items():
        v=np.array(v); s+=f" | {k} land-pred med {np.median(v,0).round(2)}"
    s+=f" | att med {np.nanmedian(att):.1f}deg"
    if task!='ShelfPick':
        frac=np.array(frac); succ=np.array(succ); s+=f" | key frac med {np.nanmedian(frac):.2f} (succ {succ.sum()})"
    print(s)
