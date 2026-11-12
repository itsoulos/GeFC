#!/usr/bin/env python3
"""Summarize GeFC results from results/gefc directory or its ZIP archive."""
import argparse, csv, io, pathlib, zipfile, statistics, collections, re
METRICS=('accuracy','class_error','macro_precision','macro_recall','macro_f1','weighted_precision','weighted_recall','weighted_f1')
def main():
 p=argparse.ArgumentParser();p.add_argument('source',help='results/gefc directory or ZIP containing it');p.add_argument('--out',default='gefc_report');args=p.parse_args();src=pathlib.Path(args.source);out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=True)
 if src.is_file():
  z=zipfile.ZipFile(src); names=z.namelist(); prefix=next((n[:-len('index.tsv')] for n in names if n.endswith('/index.tsv')),'')
  def read(rel):return z.read(prefix+rel).decode('utf-8-sig')
 else:
  def read(rel):return (src/rel).read_text(encoding='utf-8-sig')
 def tsv(s):return list(csv.DictReader(io.StringIO(s),delimiter='\t'))
 index=tsv(read('index.tsv'));records=[];cms=[];missing=[]
 for item in index:
  fold=int(item['fold']);run=int(item['run']);seed=int(item['seed']);dirname=f'fold{fold:02d}_run{run:03d}_seed{seed:04d}'
  if item['status']!='ok':missing.append((fold,run,seed,item['status']));continue
  try: rr=tsv(read(dirname+'/evaluation_runs.tsv'));cc=tsv(read(dirname+'/evaluation_confusion.tsv'))
  except (OSError,KeyError) as e:missing.append((fold,run,seed,str(e)));continue
  for r in rr:
   records.append({**{k:item[k] for k in ('dataset','fitness','create_model','rbf_width')},'fold':fold,'ge_run':run,'ge_seed':seed,'classifier':r['classifier'],'eval_run':int(r['run']),'eval_seed':int(r['seed']),**{k:float(r[k]) for k in METRICS}})
  for c in cc:
   cms.append({**{k:item[k] for k in ('dataset','fitness','create_model','rbf_width')},'fold':fold,'ge_run':run,'classifier':c['classifier'],'eval_run':int(c['run']),'true_class':c['true_class'],'predicted_class':c['predicted_class'],'count':int(c['count'])})
 def write(name,rows,fields):
  with (out/name).open('w',newline='',encoding='utf-8') as f:
   w=csv.DictWriter(f,fieldnames=fields,delimiter='\t');w.writeheader();w.writerows(rows)
 idkeys=('dataset','fitness','create_model','rbf_width','classifier');group=collections.defaultdict(list)
 for r in records:group[tuple(r[k] for k in idkeys)].append(r)
 summary=[];foldrows=[]
 for key,rs in sorted(group.items()):
  base=dict(zip(idkeys,key));foldgroup=collections.defaultdict(list)
  for r in rs:foldgroup[(r['fold'],r['ge_run'])].append(r)
  for (fold,gr),sub in sorted(foldgroup.items()):
   foldrows.append({**base,'fold':fold,'ge_run':gr,'eval_count':len(sub),**{m:statistics.mean(x[m] for x in sub) for m in METRICS}})
  # Each GE fold/run has equal weight, regardless of 30 internal evaluation repeats
  fr=[r for r in foldrows if all(r[k]==base[k] for k in idkeys)]
  for m in METRICS:
   values=[r[m] for r in fr];summary.append({**base,'metric':m,'mean':statistics.mean(values),'stddev':statistics.stdev(values) if len(values)>1 else 0.,'fold_run_groups':len(values),'evaluation_rows':len(rs)})
 write('report_runs.tsv',records,list(records[0]) if records else list(idkeys)+['fold','ge_run','ge_seed','classifier','eval_run','eval_seed']+list(METRICS))
 write('report_folds.tsv',foldrows,list(idkeys)+['fold','ge_run','eval_count']+list(METRICS))
 write('report_summary.tsv',summary,list(idkeys)+['metric','mean','stddev','fold_run_groups','evaluation_rows'])
 write('report_confusion.tsv',cms,list(cms[0]) if cms else list(idkeys)+['fold','ge_run','eval_run','true_class','predicted_class','count'])
 write('report_completeness.tsv',[{'expected_jobs':len(index),'ok_jobs':len(index)-len(missing),'missing_or_failed_jobs':len(missing),'issue_details':'; '.join(map(str,missing))}],['expected_jobs','ok_jobs','missing_or_failed_jobs','issue_details'])
 print('Jobs:',len(index),'OK:',len(index)-len(missing),'Missing:',len(missing),'Evaluation rows:',len(records));print('Reports:',out)
 for s in summary:
  if s['metric'] in ('accuracy','macro_f1'):print(s['classifier'],s['metric'],f"{s['mean']:.4f} ± {s['stddev']:.4f}")
if __name__=='__main__':main()
