import zipfile,io,json,sys,csv,math,hashlib
import numpy as np
z=zipfile.ZipFile(sys.argv[1]);cfg=json.loads(z.read('config.json')); rows=list(csv.DictReader(io.StringIO(z.read('precision.csv').decode()))); indices={(r['model'],int(r['seed']),r['task'],r['mode'],float(r['scale']),r['metric']):r for r in rows}; diffs={'ratio':0.,'discrepancy_rmse':0.,'reference_rms':0.,'r2':0.,'sign':0.,'rmse':0.}; seen=set(); errs=[]; sign_floor=cfg['SIGN_FLOOR']
for model in cfg['MODELS']:
 for seed in cfg['SEEDS']:
  folder=model.replace('/','_')+'_'+str(seed)+'/'
  for task in cfg['DIAG_TASKS']:
   for mode in ['fp32','fp16','bf16']:
    path=folder+f'precision_{mode}_{task}.npz'; js=json.loads(z.read(folder+f'precision_{mode}_{task}.json'))
    if js['status']!='ok' or path not in z.namelist():errs.append(f'{folder} {task} {mode} missing or not ok');continue
    a=np.load(io.BytesIO(z.read(path)),allow_pickle=False)
    for i,sc in enumerate(a['scales']):
     for j,m in enumerate(['nll','logit_margin']):
      y=a['truth'][i,:,:,j];p=a['pred'][i,:,:,j];ref=a['reference'][i,:,:,j];den=((y-y.mean())**2).sum();mask=abs(y)>sign_floor;dr=float(np.sqrt(np.mean((y-ref)**2)));rr=float(np.sqrt(np.mean(ref**2)));cal={'ratio':dr/rr if rr else float('nan'),'discrepancy_rmse':dr,'reference_rms':rr,'r2':1-((y-p)**2).sum()/den if den else float('nan'),'sign':np.mean(np.sign(y[mask])==np.sign(p[mask])) if mask.any() else float('nan'),'rmse':np.sqrt(np.mean((y-p)**2))}; key=(model,seed,task,mode,float(sc),m);seen.add(key)
      if key not in indices:errs.append(str(key));continue
      for field,v in cal.items():
       old=float(indices[key][field]) if indices[key][field] else float('nan');
       if math.isnan(v) != math.isnan(old): errs.append('NaN mismatch '+str(key)+' '+field)
       elif not math.isnan(v): diffs[field]=max(diffs[field],abs(v-old))
result={'archive_sha256':hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest(),'calculated_rows':len(seen),'archived_rows':len(rows),'max_absolute_discrepancy':diffs,'errors':errs,'coverage_match':len(seen)==len(rows)};print(json.dumps(result,indent=2));
if errs or len(seen)!=len(rows) or max(diffs.values())>1e-8:sys.exit(1)
