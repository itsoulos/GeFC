#!/usr/bin/env python3
"""Live hierarchical metrics from completed GeFC jobs (read-only)."""
import csv, collections, pathlib, statistics, sys, time, os, math, datetime, re, shutil

def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))

def discover(dataset):
    """Find GE and baseline-only experiments, including empty GE indices."""
    candidates = []
    for index_file in pathlib.Path('results').rglob('index.tsv'):
        directory = index_file.parent
        try:
            index = rows(index_file)
            indexed = any(r.get('dataset') == dataset for r in index)
            baseline = any((directory/'baseline').glob('fold[0-9][0-9]/evaluation_runs.tsv'))
            # A baseline-only run may have an empty index, so use config or path.
            config = directory/'config.txt'
            config_text = config.read_text(errors='replace') if config.is_file() else ''
            named = dataset in directory.parts or f'dataset={dataset}' in config_text or f'dataset: {dataset}' in config_text
            if not (indexed or named):
                continue
            files = [index_file]
            files.extend((directory/'baseline').glob('fold[0-9][0-9]/evaluation_runs.tsv'))
            files.extend(directory.glob('fold*_run*_seed*/evaluation_runs.tsv'))
            stamp = max(p.stat().st_mtime for p in files if p.is_file())
            candidates.append((directory, stamp))
        except (OSError, UnicodeError, csv.Error):
            continue
    return sorted(candidates, key=lambda item: (-item[1], str(item[0])))

def main():
    import argparse
    parser = argparse.ArgumentParser(description='GeFC live metrics; auto-discover experiments by dataset')
    parser.add_argument('first', help='Dataset name, or legacy results directory')
    parser.add_argument('second', nargs='?', help='Dataset name (legacy syntax)')
    parser.add_argument('--once', action='store_true', help='Print one snapshot and exit')
    parser.add_argument('--interval', type=float, default=5, help='Refresh seconds (default 5)')
    parser.add_argument('--no-color', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--latest', action='store_true', help='Show most recently updated experiment without prompting')
    mode.add_argument('--all', action='store_true', help='Show every discovered experiment')
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval <= 0: parser.error('--interval must be positive')
    if args.second is not None:
        if args.latest or args.all:
            parser.error('--latest and --all are only supported with dataset-only syntax')
        directory, dataset = pathlib.Path(args.first), args.second
    else:
        dataset = args.first
        matches = discover(dataset)
        if not matches:
            print(f'No experiments for {dataset} found under results/')
            return 1
        if args.all:
            return live([p for p, _ in matches], dataset, args)
        if args.latest or len(matches) == 1 or not sys.stdin.isatty():
            directory = matches[0][0]
            if len(matches) > 1 and not args.latest and not sys.stdin.isatty():
                print('Non-interactive terminal: selecting latest experiment. Use --all to see every experiment.')
        else:
            print(f'Available experiments for {dataset} (most recently updated first):')
            for i, (path, _) in enumerate(matches, 1):
                print(f'  {i}. {path}')
            try:
                choice = input(f'Select experiment [1-{len(matches)}] (Enter=1): ').strip()
                selected = int(choice) if choice else 1
                if not 1 <= selected <= len(matches):
                    raise ValueError()
            except (EOFError, KeyboardInterrupt):
                print('\nCancelled.')
                return 1
            except ValueError:
                print('Invalid selection.')
                return 2
            directory = matches[selected - 1][0]
    return live([directory], dataset, args)

def paint(value, code, color):
    return f'\033[{code}m{value}\033[0m' if color else value

def duration(seconds):
    seconds=max(0,int(seconds))
    h, rem=divmod(seconds,3600); m, sec=divmod(rem,60)
    return f'{h:02d}:{m:02d}:{sec:02d}'

def metric_table(data, regression, color):
    # Transpose: dynamic classifier columns, including optional RBF-BFGS.
    names=sorted(data)
    metrics=('mse','rmse','mae','r2') if regression else ('accuracy','class_error','macro_precision','macro_recall','macro_f1')
    labels={'accuracy':'Accuracy %','class_error':'Error %','macro_precision':'Macro Prec %','macro_recall':'Macro Recall %','macro_f1':'Macro F1 %','mse':'MSE','rmse':'RMSE','mae':'MAE','r2':'R2'}
    print(f'{"Metric":<15}'+''.join(f'{n:>18}' for n in names))
    print(f'{"Folds":<15}'+''.join(f'{len(data[n]):>18}' for n in names))
    for metric in metrics:
        vals={n:[(1-f['accuracy'] if metric=='class_error' else f[metric])*(1 if regression else 100) for f in data[n]] for n in names}
        means={n:statistics.mean(v) for n,v in vals.items()}
        best=(min if metric in ('class_error','mse','rmse','mae') else max)(means.values())
        cells=[]
        for n in names:
            v=vals[n]; mean=means[n]; spec='.4g' if regression else '.2f'
            cell=f'{mean:{spec}} ± {statistics.stdev(v):{spec}}' if len(v)>1 else f'{mean:{spec}} (n=1)'
            cells.append(paint(f'{cell:>18}', '32;1', color and math.isclose(mean,best,rel_tol=1e-10,abs_tol=1e-12)))
        print(f'{labels[metric]:<15}'+''.join(cells))

def numeric_metrics(item, metrics):
    values = {m: float(item[m]) for m in metrics}
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError('nonfinite metrics')
    return values

def baseline_ready(folder):
    try:
        return all((folder / f'evaluation_{suffix}.tsv').stat().st_size > 0
                   for suffix in ('runs', 'summary', 'confusion'))
    except OSError:
        return False

def show_metrics(directory, dataset, color=False):
    try: index = rows(directory/'index.tsv')
    except FileNotFoundError:
        index = []
    except (OSError, UnicodeError, csv.Error) as exc:
        print(f'Metrics unavailable: {exc}'); return 1
    classification_metrics = ('accuracy','macro_precision','macro_recall','macro_f1','weighted_precision','weighted_recall','weighted_f1')
    regression_metrics = ('mse','rmse','mae','r2')
    metrics = None
    groups = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    valid = 0; unavailable = 0
    for job in index:
        if job.get('dataset') != dataset or job.get('status') != 'ok': continue
        try:
            fold, run, seed = (int(job[k]) for k in ('fold','run','seed'))
            path = pathlib.Path(job.get('runs_tsv') or '')
            if not path.is_file():
                path = directory/f'fold{fold:02d}_run{run:03d}_seed{seed:04d}'/'evaluation_runs.tsv' 
            evaluation = rows(path)
            if not evaluation: raise ValueError('empty evaluation')
            columns = set(evaluation[0].keys())
            job_metrics = regression_metrics if all(m in columns for m in regression_metrics) else classification_metrics if all(m in columns for m in classification_metrics) else None
            if job_metrics is None: raise ValueError('Missing expected regression or classification metrics')
            if metrics is None: metrics=job_metrics
            if metrics != job_metrics: raise ValueError('Mixed regression/classification evaluation files')
            per_classifier = collections.defaultdict(list)
            for item in evaluation:
                cls = item['classifier'].lower()
                values = numeric_metrics(item, metrics)
                per_classifier[cls].append(values)
            for cls, samples in per_classifier.items():
                averages = {m:statistics.mean(sample[m] for sample in samples) for m in metrics}
                groups[cls][fold][run].append(averages)
            valid += 1
        except (OSError, ValueError, TypeError, KeyError, AttributeError, UnicodeError, csv.Error): unavailable += 1
    if not groups:
        # Baseline-only experiment: index has no GE jobs by design.
        baseline_root=directory/'baseline'
        baseline_groups=collections.defaultdict(lambda: collections.defaultdict(list))
        for fold_dir in sorted(baseline_root.glob('fold[0-9][0-9]')):
            path=fold_dir/'evaluation_runs.tsv'
            if not baseline_ready(fold_dir): continue
            try:
                evaluation=rows(path)
                if not evaluation: continue
                columns=set(evaluation[0])
                job_metrics=regression_metrics if all(m in columns for m in regression_metrics) else classification_metrics if all(m in columns for m in classification_metrics) else None
                if job_metrics is None: continue
                if metrics is None: metrics=job_metrics
                if metrics!=job_metrics: continue
                fold=int(fold_dir.name[4:])
                pending = collections.defaultdict(list)
                for item in evaluation:
                    cls=item['classifier'].lower()
                    pending[cls].append(numeric_metrics(item, metrics))
                for cls, samples in pending.items():
                    baseline_groups[cls][fold].extend(samples)
            except (OSError, ValueError, TypeError, KeyError, AttributeError, UnicodeError, csv.Error): continue
        if baseline_groups:
            regression=metrics==regression_metrics
            columns_to_show=('mse','rmse','mae','r2') if regression else ('accuracy','macro_precision','macro_recall','macro_f1')
            print(f'Original-feature baseline results ({len(set(f for folds in baseline_groups.values() for f in folds))} fold(s)); no completed GE metrics yet:')
            metric_table({cls:[{m:statistics.mean(sample[m] for sample in samples) for m in metrics} for samples in folds.values()] for cls,folds in baseline_groups.items()}, regression, color)
            print('SD is across fold averages; Neural/RBF repetitions are averaged within each fold.')
            return 0
        print('Metrics: no completed evaluation files yet.'); return
    print(f'Live metrics (completed jobs only; {valid} readable jobs, {unavailable} unavailable):')
    regression = metrics == regression_metrics
    data={}
    for cls in sorted(groups):
        data[cls]=[{m:statistics.mean(statistics.mean(x[m] for x in repetitions) for repetitions in runs.values()) for m in metrics} for fold,runs in sorted(groups[cls].items())]
    metric_table(data, regression, color)
    # Original-feature baseline: evaluated once per fold, using the same training/test split.
    baseline_root=directory/'baseline'
    if baseline_root.is_dir():
        print('\nOriginal features vs GeFC (matched completed folds; mean across folds):')
        columns_to_show = regression_metrics if regression else ('accuracy','macro_precision','macro_recall','macro_f1')
        print(f'{"Classifier":<11} {"Folds":>5} {"Metric":<18} {"Original":>13} {"GeFC":>13} {"GeFC-Original":>15}')
        for cls in sorted(groups):
            baseline_values={}
            for fold in groups[cls]:
                path=baseline_root/f'fold{fold:02d}'/'evaluation_runs.tsv'
                if not baseline_ready(path.parent): continue
                try:
                    samples=[numeric_metrics(r, metrics) for r in rows(path) if (r.get('classifier') or '').lower()==cls]
                    if samples:
                        baseline_values[fold]={m:statistics.mean(r[m] for r in samples) for m in metrics}
                except (OSError,ValueError,TypeError,KeyError,csv.Error,UnicodeError):
                    continue
            matched=sorted(baseline_values)
            if not matched: continue
            for metric in columns_to_show:
                original=statistics.mean(baseline_values[fold][metric] for fold in matched)
                constructed=statistics.mean(statistics.mean(statistics.mean(sample[metric] for sample in repetitions) for repetitions in groups[cls][fold].values()) for fold in matched)
                multiplier=1 if regression else 100
                print(f'{cls:<11} {len(matched):>5} {metric:<18} {original*multiplier:>13.4f} {constructed*multiplier:>13.4f} {(constructed-original)*multiplier:>+15.4f}')
        print('For MSE/RMSE/MAE, negative differences favor GeFC; for R² and classification metrics, positive differences favor GeFC.')
    print('SD is across available fold averages; partial folds may have fewer GE runs.')
    print('These are provisional results, not final paper statistics.')
def config(directory):
    try:
        return dict(line.split('=', 1) for line in (directory/'config.txt').read_text().splitlines() if '=' in line)
    except OSError:
        return {}

def progress(directory, dataset, color):
    cfg = config(directory)
    def number(key):
        try: return int(cfg[key])
        except (KeyError, ValueError): return None
    def paint(value, code):
        return f'\033[{code}m{value}\033[0m' if color else value
    def bar(label, done, total):
        if not total:
            print(f'{label}: {done} completed / unknown total'); return
        fraction = min(1, done/total)
        n = int(fraction*30)
        print(f'{label}: '+paint('['+'#'*n+'-'*(30-n)+']', '32' if label=='GE successful' else '31' if label=='GE failed' else '36')+f' {done}/{total} ({100*done/total:.1f}%)')
    try: index = rows(directory/'index.tsv')
    except (OSError, csv.Error): index = []
    jobs = {(r.get('fold'),r.get('run'),r.get('seed')):r for r in index if r.get('dataset')==dataset and r.get('status') in ('ok','failed','missing_output')}
    counts = collections.Counter(r['status'] for r in jobs.values())
    folds, runs = number('folds'), number('runs')
    only = cfg.get('baseline_only')=='yes'
    total = folds*runs if folds and runs else None
    print('Mode: '+('Baseline only (no GE)' if only else 'Feature Construction' if cfg else 'Unknown (no config)'))
    if not only:
        bar('GE attempted',len(jobs),total)
        bar('GE successful',counts['ok'],total)
        if counts['failed']+counts['missing_output']: bar('GE failed',counts['failed']+counts['missing_output'],total)
        if total is not None: print(f"Remaining GE jobs: {max(0,total-len(jobs))}")
        print(f"OK: {counts['ok']} | "+paint(f"Failed: {counts['failed']} | Missing output: {counts['missing_output']}", '31' if counts['failed']+counts['missing_output'] else '32'))
    bases = [d for d in (directory/'baseline').glob('fold*') if baseline_ready(d)]
    if only or cfg.get('baseline')=='yes' or (directory/'baseline').exists():
        bar('Baseline outputs',len(bases),folds)
    logs = list(directory.glob('fold*_run*_seed*/gefc.log'))+list(directory.glob('baseline/fold*/gefc.log'))
    try:
        start=(directory/'config.txt').stat().st_mtime
        now=time.time()
        done=(only and folds is not None and len(bases)>=folds) or (not only and total is not None and len(jobs)>=total)
        end=max([start,(directory/'index.tsv').stat().st_mtime]+[p.stat().st_mtime for p in logs]) if done else now
        elapsed=max(0,end-start)
        print('Elapsed (wall clock): '+duration(elapsed))
        completed=len(bases) if only else len(jobs)
        target=folds if only else total
        if target and completed and not done:
            print('ETA (rough, based on attempted jobs): '+duration(elapsed/completed*max(0,target-completed)))
        elif done: print('ETA: 00:00:00')
        else: print('ETA: waiting for first completed job')
    except OSError: pass
    if logs:
        try:
            log=max(logs,key=lambda p:p.stat().st_mtime)
            print(f'Latest log: {log.parent.relative_to(directory)}')
            match=re.fullmatch(r'fold(\d+)_run(\d+)_seed(\d+)',log.parent.name)
            if match:
                fold,run,seed=map(int,match.groups())
                recorded=any(tuple(map(int,k))==(fold,run,seed) for k in jobs if all(str(v).isdigit() for v in k))
                print(f'{"Last recorded" if recorded else "Latest unrecorded"} GE: fold {fold}/{folds or "?"}, run {run}/{runs or "?"}, seed {seed}')
                generation=None
                fitness=None
                with log.open('rb') as f:
                    offset=f.seek(0,2); tail=b''
                    while offset>0 and generation is None:
                        size=min(offset,65536); offset-=size; f.seek(offset)
                        chunk=f.read(size)+tail
                        found=list(re.finditer(rb'(?m)^GENERATION=(\d+)\s+FITNESS=([^\s]+)\r?\n',chunk))
                        if found:
                            generation=int(found[-1].group(1))
                            fitness=found[-1].group(2).decode(errors='replace')
                        tail=chunk[:256]
                if recorded:
                    print('Phase: GE job recorded (see status above)')
                elif generation is not None and number('generations') and generation>=number('generations'):
                    print('Phase: GE generation limit reached; final evaluation/output pending')
                else:
                    print('Phase: Feature Construction / possible final evaluation')
                if generation is not None:
                    bar('GE generations (logged)',generation,number('generations'))
                    print(f'Best fitness (last logged generation): {fitness}')
                else: print('GE generation: waiting for first explicit marker')
            else:
                baseline_match=re.fullmatch(r'fold(\d+)',log.parent.name)
                if baseline_match:
                    fold=int(baseline_match.group(1))
                    print(f'Phase: Original baseline | Fold {fold}/{folds or "?"}')
                    print('GE generations: not applicable during baseline')
            # Keep diagnostics in the original log, not on the live screen.
            with log.open('rb') as f:
                start=max(0,log.stat().st_size-8192)
                f.seek(start); raw=f.read().decode(errors='replace'); lines=raw.splitlines()
            if start: lines=lines[1:]
            if raw and not raw.endswith('\n'): lines=lines[:-1]
            warnings=[line for line in lines if re.search(r'(?i)^(warning:|fatal error|cannot |error:|skipping )',line.strip())]
            width=max(20,shutil.get_terminal_size((100,24)).columns-3)
            for line in warnings[-3:]: print('  '+line[:width])
        except OSError: pass
    return (only and folds is not None and len(bases)>=folds) or (not only and total is not None and len(jobs)>=total)

def live(directories, dataset, args):
    tty=sys.stdout.isatty()
    color=tty and not args.no_color and 'NO_COLOR' not in os.environ and os.environ.get('TERM')!='dumb'
    try:
        while True:
            if tty and not args.once: print('\033[2J\033[H',end='')
            print(datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')+' | GeFC | '+dataset)
            finished=[]
            for directory in directories:
                print(f'\nExperiment: {directory}')
                try:
                    finished.append(progress(directory,dataset,color))
                    show_metrics(directory,dataset,color)
                except (OSError,ValueError,csv.Error) as exc:
                    print(f'Snapshot unavailable: {exc}'); finished.append(False)
            if args.once or all(finished): return 0
            print(f'\nRefresh: {args.interval:g}s | Ctrl+C stops monitor only',flush=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print('\nMonitor stopped. Experiments unaffected.'); return 0

if __name__ == '__main__': sys.exit(main())
