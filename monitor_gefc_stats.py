#!/usr/bin/env python3
"""Live hierarchical metrics from completed GeFC jobs (read-only)."""
import csv, collections, pathlib, statistics, sys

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
            if not (indexed or (baseline and named)):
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--latest', action='store_true', help='Show most recently updated experiment without prompting')
    mode.add_argument('--all', action='store_true', help='Show every discovered experiment')
    args = parser.parse_args()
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
            failures = 0
            for directory, _ in matches:
                print(f'\n=== {directory} ===')
                failures += int(show_metrics(directory, dataset) != 0)
            return 1 if failures == len(matches) else 0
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
    print(f'Experiment: {directory}')
    return show_metrics(directory, dataset)

def show_metrics(directory, dataset):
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
                values = {m:float(item[m]) for m in metrics}
                per_classifier[cls].append(values)
            for cls, samples in per_classifier.items():
                averages = {m:statistics.mean(sample[m] for sample in samples) for m in metrics}
                groups[cls][fold][run].append(averages)
            valid += 1
        except (OSError, ValueError, KeyError, UnicodeError, csv.Error): unavailable += 1
    if not groups:
        # Baseline-only experiment: index has no GE jobs by design.
        baseline_root=directory/'baseline'
        baseline_groups=collections.defaultdict(lambda: collections.defaultdict(list))
        for fold_dir in sorted(baseline_root.glob('fold[0-9][0-9]')):
            path=fold_dir/'evaluation_runs.tsv'
            try:
                evaluation=rows(path)
                if not evaluation: continue
                columns=set(evaluation[0])
                job_metrics=regression_metrics if all(m in columns for m in regression_metrics) else classification_metrics if all(m in columns for m in classification_metrics) else None
                if job_metrics is None: continue
                if metrics is None: metrics=job_metrics
                if metrics!=job_metrics: continue
                fold=int(fold_dir.name[4:])
                for item in evaluation:
                    cls=item['classifier'].lower()
                    baseline_groups[cls][fold].append({m:float(item[m]) for m in metrics})
            except (OSError, ValueError, KeyError, UnicodeError, csv.Error): continue
        if baseline_groups:
            regression=metrics==regression_metrics
            columns_to_show=('mse','rmse','mae','r2') if regression else ('accuracy','macro_precision','macro_recall','macro_f1')
            print(f'Original-feature baseline only (NO GE; {len(set(f for folds in baseline_groups.values() for f in folds))} fold(s)):')
            print(f'{"Classifier":<11} {"Folds":>5} '+ ' '.join(f'{m.upper():>19}' for m in columns_to_show))
            for cls, folds in sorted(baseline_groups.items()):
                values={m:[statistics.mean(sample[m] for sample in samples) for samples in folds.values()] for m in columns_to_show}
                def fmt(m):
                    vals=[v*(1 if regression else 100) for v in values[m]]
                    return f'{statistics.mean(vals):.4f} ± {statistics.stdev(vals):.4f}' if len(vals)>1 else f'{vals[0]:.4f} (n=1)'
                print(f'{cls:<11} {len(folds):>5} '+ ' '.join(f'{fmt(m):>19}' for m in columns_to_show))
            print('SD is across fold averages; Neural/RBF repetitions are averaged within each fold.')
            return 0
        print('Metrics: no completed evaluation files yet.'); return
    print(f'Live metrics (completed jobs only; {valid} readable jobs, {unavailable} unavailable):')
    regression = metrics == regression_metrics
    if regression:
        print(f'{"Classifier":<11} {"Folds":>5} {"GE jobs":>7} {"MSE":>19} {"RMSE":>19} {"MAE":>19} {"R²":>19}')
    else:
        print(f'{"Classifier":<11} {"Folds":>5} {"GE jobs":>7} {"Accuracy %":>19} {"Macro Precision %":>19} {"Macro Recall %":>19} {"Macro F1 %":>19}')
    for cls in sorted(groups):
        # First average internal evaluations per GE run; then GE runs within fold.
        fold_values = []
        count = 0
        for fold, runs in sorted(groups[cls].items()):
            count += len(runs)
            fold_values.append({m:statistics.mean(statistics.mean(x[m] for x in repetitions) for repetitions in runs.values()) for m in metrics})
        def fmt(metric):
            vals = [f[metric]*(1 if regression else 100) for f in fold_values]
            return f'{statistics.mean(vals):.2f} ± {statistics.stdev(vals):.2f}' if len(vals)>1 else f'{vals[0]:.2f} (n=1)'
        columns_to_show = regression_metrics if regression else ('accuracy','macro_precision','macro_recall','macro_f1')
        print(f'{cls:<11} {len(fold_values):>5} {count:>7} ' + ' '.join(f'{fmt(metric):>19}' for metric in columns_to_show))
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
                try:
                    samples=[r for r in rows(path) if r.get('classifier','').lower()==cls]
                    if samples:
                        baseline_values[fold]={m:statistics.mean(float(r[m]) for r in samples) for m in metrics}
                except (OSError,ValueError,KeyError,csv.Error,UnicodeError):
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
if __name__ == '__main__': main()
