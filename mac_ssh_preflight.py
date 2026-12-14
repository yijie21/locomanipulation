"""Mac-side E0 inventory. Standard OpenSSH only, no remote daemon or uploads.
Usage: python3 mac_ssh_preflight.py
The inventory and selected v5 project files stay under mac_runs/ on the Mac.
No training, GPU allocation or remote file writes.
"""
import datetime, hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
HOSTS = {"4090a": "1,2,3", "4090b": "0,1"}
FILES = ("agent_guided_36tasks_runner.py", "locoman_36tasks_env.py",
         "viability_critic_36tasks.py", "episode_rescue_agent_36tasks.py",
         "merge_and_train_36tasks.py", "train_disjoint_scenes_36tasks.json",
         "task_index_map_36tasks.json")
SSH = ["/usr/bin/ssh","-T","-oBatchMode=yes","-oStrictHostKeyChecking=yes",
       "-oConnectTimeout=8","-oClearAllForwardings=yes","-oForwardAgent=no"]
REMOTE = r"""
from pathlib import Path
import sys, os, json, hashlib, shutil, socket, subprocess
root=Path('/wuji-vefps-D/wuji-il/yijie/locoman_mvp')
source=root/'code_v5_36tasks'
files=json.loads(sys.argv[1])
report={'machine':socket.gethostname(),'files':{},'paths':{},'issues':[],
        'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES')}
def probe(*cmd):
    try:
        p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                         timeout=15,universal_newlines=True)
        if p.returncode: report['issues'].append(cmd[1]+' returned '+str(p.returncode))
        return p.stdout.splitlines()
    except Exception as exc:
        report['issues'].append(str(exc))
        return []
report['gpus']=probe('nvidia-smi','--query-gpu=index,uuid,pci.bus_id,name,memory.used,memory.total,utilization.gpu','--format=csv')
report['processes']=probe('nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv')
for path in [root/'LocoMan_fast',root.parent/'code/HUMANO/.venv/bin/python']+[
    root/'checkpoints'/x for x in ('base_36tasks_r0_ckpt6400','vla_36tasks_r3_prox47','vphi_36tasks_r3.pt')]:
    report['paths'][str(path)]=path.exists()
    if not path.exists(): report['issues'].append('Missing '+str(path))
for name in files:
    p=source/name
    try:
        if not p.is_file() or p.stat().st_size>12*1024**2: raise ValueError('missing or oversize')
        b=p.read_bytes()
        txt=b.decode('utf8')
        if name.endswith('.py'): compile(txt,name,'exec')
        else: json.loads(txt)
        report['files'][name]={'sha256':hashlib.sha256(b).hexdigest()}
        if sys.argv[2]=='copy': report['files'][name]['text']=txt
    except Exception as exc:
        report['issues'].append(name+' '+str(exc))
print('RSI_REPORT '+json.dumps(report,ensure_ascii=True))
"""

def ssh_probe(host,copy):
    import shlex
    gpus=HOSTS[host]
    env=subprocess.run(SSH+['-G',host],check=True,stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE,text=True,timeout=10)
    effective=dict(line.split(' ',1) for line in env.stdout.splitlines() if ' ' in line)
    prefix = "RSI_" + host.upper()
    if (effective["hostname"], effective["port"]) != (os.environ[prefix + "_HOST"], os.environ[prefix + "_PORT"]):
        raise ValueError('SSH alias target changed; check before connecting')
    cmd=('CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES='+gpus+
         ' python3 -B - '+shlex.quote(json.dumps(FILES))+' '+('copy' if copy else 'verify'))
    p=subprocess.run(SSH+[host,cmd],input=REMOTE,text=True,
                     stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=65)
    if p.returncode:
        raise RuntimeError(p.stderr.strip()[-850:] or 'SSH exit '+str(p.returncode))
    lines=[x[11:] for x in p.stdout.splitlines() if x.startswith('RSI_REPORT ')]
    if len(lines)!=1: raise ValueError('Missing or ambiguous inventory')
    return json.loads(lines[0])

def run(out,probe=ssh_probe):
    first=None
    ok=True
    for host in HOSTS:
        try:
            report=probe(host,first is None)
            entries=report['files']
            if set(entries)-set(FILES): raise ValueError('Unexpected filename')
            hashes={n:x['sha256'] for n,x in entries.items()}
            if first is None:
                texts={n:x.pop('text').encode('utf8') for n,x in entries.items()}
                for n,b in texts.items():
                    if hashlib.sha256(b).hexdigest()!=hashes[n]: raise ValueError('Hash mismatch '+n)
                folder=out/('code_v5_36tasks_'+host)
                folder.mkdir()
                for n,b in texts.items(): (folder/n).write_bytes(b)
                if set(entries)==set(FILES): first=hashes
            elif first!=hashes:
                report['issues'].append('Hosts have different inputs. Check before running.')
            if set(entries)!=set(FILES): report['issues'].append('Incomplete v5 inventory')
            print(host,report['machine'],*report['gpus'],sep='\n')
        except Exception as exc:
            report={'issues':[str(exc)]}
        (out/(host+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        if report['issues']:
            ok=False
            print(host,*report['issues'],sep='\n',file=sys.stderr)
    return 0 if ok else 1

if __name__=='__main__':
    os.umask(0o077)
    base=BASE/'mac_runs'
    base.mkdir(exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix=datetime.datetime.now().strftime('%Y%m%d-%H%M%S-'),dir=base))
    print('Mac output:',out,flush=True)
    sys.exit(run(out))
