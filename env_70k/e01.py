"""E0 historical integrity checks and E1 matched evaluation analysis. No simulator calls."""
import argparse, csv, hashlib, json, random, math
from pathlib import Path
from collections import Counter, defaultdict
from itertools import product
from statistics import mean

TASKS = ['Lower-Body-Control/task6','Upper-Body-Manipulation/task4',
         'Whole-Body-Coordination/task2','Whole-Body-Coordination/task5',
         'Bimanual-Coordination/task4','Bimanual-Coordination/task6',
         'Postural-Adaptation/task6','Long-Horizon-Execution/task2']
ARMS = {'A':('r0_base','off'),'B':('r0_base','r3_critic'),
        'C':('r3_vla','off'),'D':('r3_vla','r3_critic')}
SUITES = ['nominal','perturbed']

def require(test,msg):
    if not test: raise ValueError(msg)

def seed(*parts):
    return int(hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:8],16) % (2**31)

def save(path, rows):
    with path.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def matrix(n=5):
    jobs=[]
    for slot,t,s,k in product(range(n),TASKS,SUITES,range(2)):
        pair=f'{t}@{slot}-{s}-{k}'
        for arm,(policy,critic) in ARMS.items():
            jobs.append(dict(pair_id=pair,arm=arm,policy=policy,critic=critic,
                       task_id=t,dev_slot=slot,suite=s,noise_rep=k,
                       stance_seed=seed('stance',t,slot),policy_seed=seed('policy',pair),
                       pilot=int(slot==0)))
    return jobs

def estimate(data,weights,subset='all'):
    # Cluster by task and physical scene, retaining all matched replicates and suites.
    g=defaultdict(lambda:defaultdict(list))
    counts=Counter()
    for (t,i,s,k),outputs in data.items():
        if subset!='all' and subset!=s: continue
        g[t][i].append(sum(v*int(outputs[a]) for a,v in weights.items()))
        if len(weights)==2:
            b,a=sorted(weights,key=weights.get)
            counts[str(int(outputs[b]))+str(int(outputs[a]))]+=1
    clusters=[[mean(x) for x in by_scene.values()] for by_scene in g.values()]
    require(clusters,'no data')
    rng=random.Random(20261212)
    boots=sorted(100*sum(sum(rng.choices(c,k=len(c)))/len(c) for c in clusters)/len(clusters)
                 for _ in range(10000))
    return dict(suite=subset,matched=sum(len(a) for b in g.values() for a in b.values()),
                scenes=sum(map(len,clusters)),delta_pp=round(100*mean(map(mean,clusters)),3),
                lo95=round(boots[249],3),hi95=round(boots[9749],3),
                gain=counts['01'] if counts else '',lost=counts['10'] if counts else '',
                both_success=counts['11'] if counts else '',both_fail=counts['00'] if counts else '')

def offline(root,out):
    summary=root/'locoman_36tasks_3round_summary.json'
    x=read(summary)
    checks=[summary,root/'LocoMan_RSI_experiment_plan_v1.md']
    rounds=[]
    for rnd,e in x['official_blind_evaluations'].items():
        per=e['per_task']
        require(len(per)==36 and all(v['total']==20 and v['id_total']==v['ood_total']==10
                     and v['succ']==v['id_succ']+v['ood_succ'] for v in per.values()),rnd)
        for metric in ['total','succ','id_succ','ood_succ','falls']:
            for cat,c in e['per_category'].items():
                require(sum(v[metric] for t,v in per.items() if t.split('/')[0]==cat)==c[metric],cat)
            require(sum(v[metric] for v in per.values())==e['overall'][metric],metric)
        rounds.append(dict(round=rnd,**{k:sum(per[t][k] for t in TASKS)
                       for k in ['total','succ','id_succ','ood_succ','falls']}))
    save(out/'historical_eight_tasks.csv',rounds)
    print('Existing 36-task aggregates checked:',rounds)
    folder=root/'locoman_scriptfree_coevolution_showcase'
    measures=[]
    for rr in (1,2):
        paired=defaultdict(dict)
        offsets={}
        for arm,name in [('B',f'base_plus_vphi_r{rr}'),('C',f'round{rr}_vla_only'),('D',f'round{rr}_coevolved_full')]:
            p=folder/(name+'_metrics.json')
            checks.append(p)
            for r in read(p):
                key=(r['task_id'],r['scene_idx'],r['suite'],r['pert_seed'])
                require(arm not in paired[key],'duplicate')
                require(r['num_interventions']==len(r['interventions']) and
                        r['steps_50hz']/50==r['sim_time_s'],'invalid historical log')
                require(type(r['success']) is bool and r['success']==(r['outcome']=='success'),'outcome')
                require(offsets.setdefault(key,r['stance_offset'])==r['stance_offset'],'mismatched offset')
                paired[key][arm]=r['success']
        require(len(paired)==40 and all(set(v)==set('BCD') for v in paired.values()),'missing data')
        require(all({k[2] for k in paired if k[:2]==pair}==set(SUITES)
                   for pair in {k[:2] for k in paired}),'suite gap')
        for a in ['C','B']:
            for s in ['all']+SUITES:
                measures.append(dict(historical_round=rr,contrast='D-'+a,**estimate(paired,{'D':1,a:-1},s)))
    save(out/'historical_paired.csv',measures)
    save(out/'input_checksums.csv',[dict(file=str(p.relative_to(root)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in checks])
    jobs=matrix()
    require(len(jobs)==640 and len({j['pair_id'] for j in jobs})==160,'matrix')
    require(len({j['policy_seed'] for j in jobs})==160 and
            all(sum(j['pilot'] for j in jobs if j['arm']==a)==32 for a in ARMS),'pilot')
    save(out/'unbound_e1.csv',jobs)
    print('Unbound slots only:',len(jobs),'pilot:',sum(j['pilot'] for j in jobs))

def validate(rows,n=5):
    expected={(j['pair_id'],j['arm']):j for j in matrix(n)}
    states,scenes,offsets,paired={},{},{},defaultdict(dict)
    for r in rows:
        key=(r['pair_id'],r['arm'])
        require(key in expected,'unexpected or duplicate '+str(key))
        j=expected.pop(key)
        for field in j:
            require(r[field]==j[field],field+' mismatch')
        require(r['split']=='train_raw' and r['interaction_heldout'] is True and
                r['official_overlap'] is False,'split')
        require(type(r['success']) is bool and r['status']=='complete','result')
        t,i,s,k=j['task_id'],j['dev_slot'],j['suite'],j['noise_rep']
        require(isinstance(r['scene_uid'],str) and r['scene_uid'] and
                scenes.setdefault((t,i),r['scene_uid'])==r['scene_uid'],'scene')
        off=r['stance_offset']
        require(len(off)==3 and all(math.isfinite(x) for x in off) and
                (any(off)==(s=='perturbed')) and offsets.setdefault((t,i,s),off)==off,'stance')
        sig=(r['initial_state_hash'],r['protocol_hash'],r['noise_stream_hash'])
        require(all(isinstance(x,str) and x for x in sig) and
                states.setdefault(j['pair_id'],sig)==sig,'pair mismatch')
        paired[(t,i,s,k)][j['arm']]=r['success']
    require(not expected,f'{len(expected)} missing jobs')
    require(len({(t,v) for (t,i),v in scenes.items()})==len(scenes),'reused scene')
    require(len({sig[1] for sig in states.values()})==1,'protocol changed')
    return paired

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--results',type=Path,help='Validated E1 JSON lines, one object per job')
    p.add_argument('--pilot',action='store_true')
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if not args.results:
        offline(args.root,args.out)
        return
    paired=validate([json.loads(line) for line in args.results.read_text().splitlines() if line.strip()],
                    1 if args.pilot else 5)
    contrasts={'C-A':{'C':1,'A':-1},'D-C':{'D':1,'C':-1},'B-A':{'B':1,'A':-1},
               'D-C-B+A':{'D':1,'C':-1,'B':-1,'A':1}}
    results=[dict(contrast=label,**estimate(paired,w,s)) for label,w in contrasts.items()
             for s in ['all']+SUITES]
    save(args.out/('pilot.csv' if args.pilot else 'e1.csv'),results)
    save(args.out/('pilot_rates.csv' if args.pilot else 'e1_rates.csv'),
         [dict(task=t,suite=s,arm=a,success=sum(v[a] for k,v in paired.items() if k[0]==t and k[2]==s),
               total=sum(k[0]==t and k[2]==s for k in paired))
          for t,s,a in product(TASKS,SUITES,ARMS)])
if __name__=='__main__': main()
