"""Audit complete HGA grids and compare seed-averaged subject effects."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    args = parser.parse_args()
    root = args.results
    out = root / 'hga_analysis'
    out.mkdir(exist_ok=True)
    records = {}
    settings = set()
    targets = {}
    max_error = 0.0
    for path in sorted(root.glob('*_metadata.json')):
        m = json.loads(path.read_text())
        key = m['dataset'], m['decoder'], m['seed']
        assert key not in records, key
        settings.add(json.dumps(m['settings'], sort_keys=True))
        stem = str(path)[:-len('_metadata.json')]
        cc = np.load(stem + '_cc.npy')
        assert cc.shape == (5,len(m['subjects'])) and np.isfinite(cc).all()
        mse = []
        with np.load(stem + '_trajectory.npz', allow_pickle=True) as archive:
            true, pred = archive['true'].item(), archive['pred'].item()
            for i, subject in enumerate(m['subjects']):
                y = np.concatenate(true[f'sub{i}'])
                p = np.concatenate(pred[f'sub{i}'])
                assert y.shape == p.shape and np.isfinite(y).all() and np.isfinite(p).all()
                target_key = m['dataset'],subject
                if target_key not in targets: targets[target_key] = y
                assert np.array_equal(y, targets[target_key]), key
                r = np.array([np.corrcoef(y[:,j],p[:,j])[0,1] for j in range(5)])
                max_error = max(max_error,float(np.max(np.abs(r-cc[:,i]))))
                mse.append(float(np.mean((y-p)**2)))
        records[key] = (m,cc,np.array(mse))
    assert len(settings) == 1 and max_error < 1e-5
    datasets = ['BCIIV','Stanford']
    models = ['LSTM_HGA','LSTM_HGA_TemporalResidual']
    assert {k[1] for k in records} == set(models), 'Expected only baseline and temporal residual results'
    seeds = sorted({k[2] for k in records})
    assert len(records) == len(datasets)*len(models)*len(seeds)
    arrays, summaries = {}, {}
    subjects = []
    for ds in datasets:
        names = records[ds,models[0],seeds[0]][0]['subjects']
        subjects.extend([ds+':'+s for s in names])
        for model in models:
            for seed in seeds: assert records[ds,model,seed][0]['subjects'] == names
            arrays[ds,model] = np.stack([records[ds,model,s][1] for s in seeds])
    for model in models:
        arrays['Overall',model] = np.concatenate([arrays[ds,model] for ds in datasets],axis=2)
        rec = {}
        for ds in datasets+['Overall']:
            a = arrays[ds,model]
            rec[ds] = dict(mean=float(a.mean()), seed_sd=float(a.mean((1,2)).std(ddof=1)),
                           seed_means=a.mean((1,2)).tolist(),subject_means=a.mean((0,1)).tolist())
        all_meta = [records[ds,model,s][0] for ds in datasets for s in seeds]
        rec['mean_parameters'] = float(np.mean([n for m in all_meta for n in m['parameter_counts'].values()]))
        rec['mean_validation_cc'] = float(np.mean([v['validation_cc'] for m in all_meta for v in m['selected_checkpoints'].values()]))
        rec['mean_best_epoch'] = float(np.mean([v['epoch'] for m in all_meta for v in m['selected_checkpoints'].values()]))
        rec['normalized_mse'] = float(np.mean(np.concatenate([records[ds,model,s][2] for ds in datasets for s in seeds])))
        summaries[model] = rec
    comparisons = {}
    rng = np.random.default_rng(20261024)
    boot_indices = rng.integers(0,len(subjects),size=(20000,len(subjects)))
    for model in models:
        if model == 'LSTM_HGA': continue
        d = arrays['Overall',model] - arrays['Overall','LSTM_HGA']
        subject_delta = d.mean((0,1))
        p = float(wilcoxon(subject_delta, alternative='two-sided',method='auto').pvalue) if np.any(subject_delta) else 1.0
        ci = np.quantile(subject_delta[boot_indices].mean(1),[.025,.975])
        comparisons[model] = dict(delta=float(d.mean()),subject_deltas=dict(zip(subjects,subject_delta.tolist())),
                                  subjects_improved=int((subject_delta>0).sum()),seed_deltas=d.mean((1,2)).tolist(),
                                  p=p,bootstrap_subject_ci95=ci.tolist())
    # Holm correction over all original-reference comparisons.
    ordered = sorted(comparisons,key=lambda k:comparisons[k]['p'])
    previous = 0.0
    for i,model in enumerate(ordered):
        previous = max(previous,min(1.,comparisons[model]['p']*(len(ordered)-i)))
        comparisons[model]['p_holm'] = previous
    result = dict(audit=dict(runs=len(records),settings_count=len(settings),seeds=seeds,
                            identical_targets=True,max_cc_reconstruction_error=max_error),
                  aggregation='Mean Pearson r over fingers, subjects and seeds; Overall weights all 12 subjects equally. SD is across seed means, not CI. Tests use 12 seed/finger-averaged subjects; Holm across model-vs-original contrasts. Exploratory subject bootstrap ignores dataset clustering and does not establish population generalization.',
                  subjects=subjects,models=summaries,vs_original=comparisons)
    (out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    ranked = sorted(models,key=lambda m:summaries[m]['Overall']['mean'],reverse=True)
    lines = ['model | BCIIV | Stanford | Overall +/- seed SD | delta | wins | Holm p | params | val | MSE']
    for m in ranked:
        r=summaries[m]; c=comparisons.get(m,{})
        lines.append(f"{m} | {r['BCIIV']['mean']:.6f} | {r['Stanford']['mean']:.6f} | {r['Overall']['mean']:.6f} +/- {r['Overall']['seed_sd']:.6f} | {c.get('delta',0):+.6f} | {c.get('subjects_improved','-')} | {c.get('p_holm',1):.4f} | {r['mean_parameters']:.0f} | {r['mean_validation_cc']:.6f} | {r['normalized_mse']:.6f}")
    report='\n'.join(lines)
    (out/'comparison.txt').write_text(report,encoding='utf-8')
    print(result['audit']);print(report)
    print(json.dumps(comparisons,indent=2))
    labels=[m.replace('LSTM_HGA_TemporalResidual','TemporalResidual').replace('LSTM_HGA','MeanPool') for m in ranked]
    fig,axes=plt.subplots(1,3,figsize=(15,5),sharey=True)
    for ax,ds in zip(axes,datasets+['Overall']):
        means=[summaries[m][ds]['mean'] for m in ranked]
        sd=[summaries[m][ds]['seed_sd'] for m in ranked]
        ax.errorbar(means,np.arange(len(ranked)),xerr=sd,fmt='o',capsize=3)
        ax.axvline(summaries['LSTM_HGA'][ds]['mean'],ls='--',color='gray')
        ax.set_title(ds);ax.set_xlabel('Pearson r (mean +/- seed SD)');ax.grid(axis='x',alpha=.2)
    axes[0].set_yticks(np.arange(len(ranked)),labels);axes[0].invert_yaxis()
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
