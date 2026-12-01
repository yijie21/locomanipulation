import json, sys, numpy as np
O='/workspace/code/locomanipulation-selfwm/outputs/'
RUNS={'walk':O+'targeted_20261130/test_dex1/{t}/{t}_{a}.jsonl',
      'stand_old':O+'targeted_20261130/test_stance/scalebfm/{t}_{a}.jsonl',
      'stand_new':O+'targeted_stancepick_20261130/test/{t}/{t}_{a}.jsonl'}
import glob, os
def load(path):
    if not os.path.exists(path):
        c=glob.glob(os.path.dirname(path)+'/**/'+os.path.basename(path),recursive=True)
        if not c: return None
        path=c[0]
    return [json.loads(l) for l in open(path)]
task=sys.argv[1] if len(sys.argv)>1 else 'PianoPress'
for arm in ['A','RDT']:
  for name,pat in RUNS.items():
    rows=load(pat.format(t=task,a=arm))
    if rows is None: print(name,arm,'missing',pat.format(t=task,a=arm)); continue
    succ=sum(bool(r.get('success_45')) for r in rows)
    ent=[next((s for s in r['stages'] if s['stage']=='entry'),None) for r in rows]
    dep=np.array([e['tip_depth_cm'] if e and e.get('tip_depth_cm') is not None else np.nan for e in ent])
    lat=np.array([e['tip_lat_cm'] if e and e.get('tip_lat_cm') is not None else np.nan for e in ent])
    line=f"{task:11s} {arm:3s} {name:9s} n{len(rows)} succ {succ:2d} | entry tip depth med {np.nanmedian(dep):+.2f} lat med {np.nanmedian(lat):.2f}"
    if arm=='RDT':
        pe=[];d=[];w=[]
        for e in ent:
            c=e and e.get('correct')
            if not c or 'pred_htip' not in c: continue
            pe.append(c['pred_err_tip_cm']); d.append(np.subtract(c['land_htip'],c['pred_htip'])*100)
            x0=c.get('x0'); w.append(x0[204] if isinstance(x0,list) and len(x0)>204 else np.nan)
        d=np.array(d)
        line+=f" | model tip err med {np.median(pe):.2f} mean {np.mean(pe):.2f}; land-pred med xyz {np.median(d,0).round(2)} | walked flag {np.nanmean(w):.2f}"
    print(line)
