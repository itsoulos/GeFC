#!/usr/bin/env python3
import argparse, pathlib as p, subprocess, sys, json, hashlib, csv, math, statistics, os, fcntl
P=p.Path
MODELS={'knn','neural','rbf','rbf_bfgs'}
METRICS=('accuracy','macro_precision','macro_recall','macro_f1')
def datasets(path):
 return [s.strip() for s in P(path).read_text().splitlines() if s.strip() and not s.startswith('#')]
def resolve(d,root):
 aliases={'hayes-roth':['hayesroth','hayes_roth','hayes roth'],'heartattack':['heart_attack','heart-attack','heart attack'],'pageblocks':['page_blocks','page-blocks','page blocks'],'lymography':['lymphography']}
 for name in [d]+aliases.get(d,[]):
  def find(i,e):
   for s in (f'{name}_{i}',f'{name}.{i}',f'{name}-{i}',f'{name}{i}',f'{name}_fold{i}',f'{name}.fold{i}'):
    for r in (P('.'),root):
     f=r/f'{s}.{e}'
     if f.is_file(): return f.resolve()
  start=1 if find(1,'train') and find(10,'train') else 0
  pairs=[(i,find(i,'train'),find(i,'test')) for i in range(start,start+10)]
  if all(t and v for i,t,v in pairs): return name,pairs
 raise ValueError(f'{d}: missing ten complete folds')
def readjob(folder,n):
 try:
  if not all((folder/f'evaluation_{s}.tsv').stat().st_size for s in ('runs','summary','confusion')): return None
  with (folder/'evaluation_runs.tsv').open() as f: rows=list(csv.DictReader(f,delimiter='\t'))
  groups={m:[] for m in MODELS}
  for r in rows:
   v=[float(r[k]) for k in METRICS]
   if not all(math.isfinite(x) and 0<=x<=1 for x in v): return None
   groups[r['classifier'].lower()].append(v)
  if any(len(v)!=(1 if m=='knn' else n) for m,v in groups.items()): return None
  return {m:[statistics.mean(c) for c in zip(*v)] for m,v in groups.items()}
 except (OSError,ValueError,TypeError,KeyError,csv.Error): return None
def main():
 a=argparse.ArgumentParser(); a.add_argument('mode',choices=['baseline','gefc','check','report']); a.add_argument('--datasets',default='classification_datasets.txt'); a.add_argument('--data-dir',type=P,default=P.home()/'Desktop/ERGASIES/FeatureConstruction2/datasets/tenfolding'); a.add_argument('--root',type=P,default=P('results/onehot_batch')); a.add_argument('--eval-runs',type=int,default=30); a.add_argument('--runs',type=int,default=10); a.add_argument('--features',type=int,default=5); a.add_argument('--generations',type=int,default=500); a.add_argument('--chromosomes',type=int,default=500); a.add_argument('--weights',type=int,default=10); a.add_argument('--eval-weights',type=int,default=10); a.add_argument('--dry-run',action='store_true'); a.add_argument('--output',default='onehot_comparison.csv'); args=a.parse_args()
 if min(args.eval_runs,args.runs,args.features,args.generations,args.chromosomes,args.weights,args.eval_weights)<1: a.error('positive counts required')
 ds=datasets(args.datasets); report=[]; errors=0
 for d in ds:
  try: name,pairs=resolve(d,args.data_dir)
  except ValueError as e: print(e,flush=True); errors+=1; continue
  print(f'{d}: {name}, {len(pairs)} folds',flush=True)
  if args.mode=='check': continue
  common=['--class-encoding','onehot','--eval-weights',str(args.eval_weights),'--eval-runs',str(args.eval_runs),'--rbf-width','global','--eval-neural-scale','zscore','--eval-task','classification','--eval-rbf-bfgs','yes','--rbf-bfgs-maxiters','200','--rbf-bfgs-tol','1e-6','--rbf-bfgs-lambda','0']
  variant=f'f{args.features}_g{args.generations}_p{args.chromosomes}_w{args.weights}_r{args.runs}'
  base=args.root/f'e{args.eval_runs}_h{args.eval_weights}'/d
  for fold,tr,te in pairs:
   modes=['baseline','gefc'] if args.mode=='report' else [args.mode]
   for mode in modes:
    target=base/('baseline' if mode=='baseline' else variant)/f'fold{fold:02d}'
    count=1 if mode=='baseline' else args.runs
    for seed in range(1,count+1):
     dest=target/f'seed{seed:04d}'; out=dest/('baseline/fold01' if mode=='baseline' else f'fold01_run001_seed{seed:04d}')
     cmd=['./runmodel_gefc.sh','--train',str(tr),'--test',str(te),'--folds','1','--runs','1','--seed',str(seed),'--results-dir',str(dest),*common]
     cmd+=['--baseline-only','yes'] if mode=='baseline' else ['--baseline','no','--features',str(args.features),'--weights',str(args.weights),'--generations',str(args.generations),'--chromosomes',str(args.chromosomes),'--fitness','mse','--fc-method','standard','--create-model','rbf']
     marker=dest/'batch_complete.json'
     if args.mode=='report': continue
     if args.dry_run: print(' '.join(cmd)); continue
     target.mkdir(parents=True,exist_ok=True)
     with (target/f'.seed{seed:04d}.lock').open('a') as lock:
      try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
      except BlockingIOError: print('Busy:',dest); errors+=1; continue
      signature={'command':cmd,'inputs':[hashlib.sha256(f.read_bytes()).hexdigest() for f in (tr,te)]}
      if marker.exists() and json.loads(marker.read_text())==signature and readjob(out,args.eval_runs): print('Skip completed:',dest,flush=True); continue
      if dest.exists():
       import time
       dest.rename(dest.with_name(dest.name+f'.incomplete.{time.time_ns()}'))
      with (target/f'seed{seed:04d}.log').open('w') as log: rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
      if rc==0 and readjob(out,args.eval_runs): marker.write_text(json.dumps(signature)); print('OK:',dest,flush=True)
      else: errors+=1; print('FAILED:',dest,flush=True)
  if args.mode=='report':
   for model in sorted(MODELS):
    matched=[]
    for fold,_,_ in pairs:
     b=base/'baseline'/f'fold{fold:02d}'/'seed0001'; g=base/variant/f'fold{fold:02d}'
     def load(dest,out): return readjob(out,args.eval_runs) if (dest/'batch_complete.json').exists() else None
     orig=load(b,b/'baseline/fold01'); vals=[load(g/f'seed{s:04d}',g/f'seed{s:04d}'/f'fold01_run001_seed{s:04d}') for s in range(1,args.runs+1)]
     if orig and all(vals): matched.append((orig[model],[statistics.mean(c) for c in zip(*(v[model] for v in vals))]))
    for j,k in enumerate(METRICS):
     if not matched: continue
     x=[100*v[0][j] for v in matched]; y=[100*v[1][j] for v in matched]; report.append([d,model,k,len(x),statistics.mean(x),statistics.mean(y),statistics.mean(y)-statistics.mean(x),statistics.stdev(x) if len(x)>1 else '',statistics.stdev(y) if len(y)>1 else ''])
 if args.mode=='report':
  with open(args.output,'w',newline='') as f:
   w=csv.writer(f); w.writerow(['dataset','classifier','metric','matched_folds','original_pct','gefc_pct','delta_pp','original_sd','gefc_sd']); w.writerows(report)
 return int(errors>0)
if __name__=='__main__': sys.exit(main())
