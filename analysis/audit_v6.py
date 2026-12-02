import argparse, zipfile, io, json, csv, hashlib
from collections import defaultdict
import numpy as np

def metric(y,p,floor):
 d=((y-y.mean())**2).sum(); m=np.abs(y)>floor
 return {'rmse':float(np.sqrt(np.mean((y-p)**2))), 'r2':float(1-((y-p)**2).sum()/d) if d>0 else float('nan'), 'sign':float(np.mean(np.sign(y[m])==np.sign(p[m]))) if m.any() else float('nan')}

def main(path):
 z=zipfile.ZipFile(path); cfg=json.loads(z.read('config.json')); archived=list(csv.DictReader(io.StringIO(z.read('metrics.csv').decode()))); bykey={(r['model'],int(r['seed']),r['task'],r['scope'],int(r['size']),float(r['scale']),r['metric'],r['method']):r for r in archived}; found={}; data_check=[]; revisions=defaultdict(set); errors=[]
 for model in cfg['MODELS']:
  for seed in cfg['SEEDS']:
   folder=model.replace('/','_')+'_'+str(seed)+'/'; data=json.loads(z.read(folder+'data.json')); meta=json.loads(z.read(folder+'model.json')); revisions[model].add(str(meta['revision']))
   for task,ds in data.items():
    ids={k:[v['id'] for v in ds[k]] for k in ['train','cal','test']}; overlap=len(set(ids['train']) & set(ids['test'])); counts={k:len(v) for k,v in ids.items()}; data_check.append(dict(model=model,seed=seed,task=task,counts=counts,train_test_id_overlap=overlap))
   for task in cfg['DIAG_TASKS']:
    a=np.load(io.BytesIO(z.read(folder+task+'.npz')),allow_pickle=False); idx=a['primary_idx']
    for si,s in enumerate(a['scales']):
     for k,m in enumerate(['nll','logit_margin']):
      y=a['truth'][si,idx,:,k]
      vals={'zero':np.zeros_like(y),'central':a['pair_pred'][si,idx,:,k],'central_half_h':s*s*a['qhalf'][idx,:,k]}
      for method,p in vals.items(): found[(model,seed,task,'pair',2,float(s),m,method)]=metric(y,p,cfg['SIGN_FLOOR'])
      for size in sorted(set(a['multi_size'])):
       ix=a['multi_size']==size;y=a['multi_truth'][si,ix,:,k]
       vals={'zero':np.zeros_like(y),'central_pair_sum':a['multi_pred'][si,ix,:,k],'measured_pair_sum':a['multi_pair_sum'][si,ix,:,k]}
       for method,p in vals.items():found[(model,seed,task,'multi',int(size),float(s),m,method)]=metric(y,p,cfg['SIGN_FLOOR'])
 diffs={k:0.0 for k in ['r2','sign','rmse']}
 for key,m in found.items():
  if key not in bykey:errors.append('missing archive row '+str(key));continue
  for field,value in m.items():
   old=float(bykey[key][field]);
   if np.isnan(value) and np.isnan(old):continue
   diffs[field]=max(diffs[field],abs(value-old))
 if set(found)!=set(bykey):errors.append(f'key mismatch calculated={len(found)} archived={len(bykey)}')
 gates=[]
 for model in cfg['MODELS']:
  seedvals=[]
  for seed in cfg['SEEDS']:
   x=[found[(model,seed,t,'pair',2,0.5,'nll','central')] for t in cfg['DIAG_TASKS']];seedvals.append({k:float(np.mean([v[k] for v in x])) for k in ['r2','sign']})
  r=float(np.mean([v['r2'] for v in seedvals]));sg=float(np.mean([v['sign'] for v in seedvals]));gates.append(dict(model=model,r2=r,sign=sg,passed=r>=cfg['REF_GATE_R2'] and sg>=cfg['REF_GATE_SIGN'],seed_values=seedvals))
 saved=list(csv.DictReader(io.StringIO(z.read('primary_gate.csv').decode())))
 for a in gates:
  b=next(r for r in saved if r['model']==a['model'])
  for k in ['r2','sign']:
   if not np.isclose(a[k],float(b[k]),atol=1e-12): errors.append('gate mismatch '+a['model']+' '+k)
  if a['passed']!=(b['gate_pass']=='True'):errors.append('gate flag mismatch '+a['model'])
 output=dict(archive_sha256=hashlib.sha256(open(path,'rb').read()).hexdigest(),rows_recomputed=len(found),rows_archived=len(archived),max_absolute_differences=diffs,gates=gates,overall_gate_pass=all(v['passed'] for v in gates),train_test_id_overlap_total=sum(v['train_test_id_overlap'] for v in data_check),data_checks=data_check,revisions={k:sorted(v) for k,v in revisions.items()},errors=errors,limits=['Recomputes metrics from saved arrays; does not rerun model inference or independently verify dataset contents.','Split ID checks do not establish absence of duplicates by text, cross-task overlap, or pretraining exposure.','The reported gate is descriptive and uses only three seeds per model.'])
 print(json.dumps(output,indent=2));
 if errors or any(v>1e-10 for v in diffs.values()):raise SystemExit(1)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('archive');main(p.parse_args().archive)
