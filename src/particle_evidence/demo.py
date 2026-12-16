"""Reproducible exact-law and Monte Carlo audits on synthetic finite models."""

import argparse
from fractions import Fraction as F
import json
from math import sqrt
from pathlib import Path
import random
from statistics import fmean, variance

from . import FiniteModel, exact_law, forward, law_moments, path_reference, run_filter
from .law import log_fraction


def positive_model():
    return FiniteModel(['1/2','1/2'], [['3/4','1/4'],['1/4','3/4']],
                       [['1/4','3/4'],['3/4','1/4'],['1/3','2/3']])


def serializable(value):
    if isinstance(value, F):
        return str(value)
    if isinstance(value, dict):
        return {k: serializable(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)):
        return [serializable(v) for v in value]
    return value


def checked_moments(model, particles, method):
    truth = forward(model)
    law = exact_law(model, particles, method=method)
    m = law_moments(law, len(model.initial))
    if m['mass'] != 1 or m['mean_evidence'] != truth.evidence or m['mean_weighted_filter'] != truth.unnormalized:
        raise AssertionError('exact evidence or unnormalized-measure identity failed')
    return law, m


def experiment():
    small = positive_model()
    truth = forward(small)
    if truth != path_reference(small):
        raise AssertionError('forward/path reference mismatch')
    exact = []
    for method in ['bootstrap','adapted']:
        for n in [1,2,4,6]:
            law, m = checked_moments(small, n, method)
            exact.append({'method':method,'particles':n,'outcomes':len(law.outcomes),
                          'peak_states':law.peak_states,'moments':m,
                          'relative_variance':float(m['variance_evidence']/truth.evidence**2),
                          'mean_log_ratio':m['mean_log_evidence']-log_fraction(truth.evidence),
                          'state_1_filter_bias':float(m['mean_filter_given_survival'][1]-truth.filtering[1])})
    early_zero = FiniteModel(['1/2','1/2'], [[1,0],[0,1]], [[0,1]])
    late_zero = FiniteModel(['1/2','1/2'], [[1,0],[0,1]], [[1,1],[0,1]])
    zero_results = []
    for name, model, sizes in [('early',early_zero,[1,2,4,6]),('late',late_zero,[2])]:
        for method in ['bootstrap','adapted']:
            for n in sizes:
                _, m = checked_moments(model,n,method)
                zero_results.append({'case':name,'method':method,'particles':n,'moments':m})
    transition = [[F(9,10) if i==j else F(1,20) for j in range(3)] for i in range(3)]
    schedule = [0,0,0,1,1,1,2,2,2]
    large = FiniteModel([F(1,3)]*3, transition,
                        [[F(4,5) if state==target else F(1,10) for state in range(3)] for target in schedule])
    large_truth = forward(large)
    if large_truth != path_reference(large):
        raise AssertionError('three-state path reference mismatch')
    replicates = 400
    monte_carlo = []
    for method_index, method in enumerate(['bootstrap','adapted']):
        for n in [4,16,64]:
            ratios, logs, final_probabilities = [], [], []
            for repetition in range(replicates):
                seed = 20261216 + 100000*method_index + 1000*n + repetition
                run = run_filter(large,n,method=method,rng=random.Random(seed))
                if run.extinct_at is not None:
                    raise AssertionError('strictly positive likelihood model cannot be extinct')
                ratios.append(float(run.evidence/large_truth.evidence))
                logs.append(log_fraction(run.evidence/large_truth.evidence))
                final_probabilities.append(float(run.filtering[2]))
            var = variance(ratios)
            monte_carlo.append({'method':method,'particles':n,'replicates':replicates,
                                'mean_evidence_ratio':fmean(ratios),
                                'sample_relative_variance':var,'mean_ratio_mc_standard_error':sqrt(var/replicates),
                                'mean_log_ratio':fmean(logs),
                                'mean_final_state_2_probability':fmean(final_probabilities),
                                'extinct_runs':0})
    return {'data':'Deterministic synthetic finite-state models; no real observations',
            'arithmetic':'Exact rational probabilities and integer categorical tickets; floating logs and plots',
            'positive_model':{'initial':small.initial,'transition':small.transition,'likelihoods':small.likelihoods,
                              'evidence':truth.evidence,'filtering':truth.filtering},
            'exact_results':exact,'zero_likelihood_results':zero_results,
            'monte_carlo_model':{'initial':large.initial,'transition':large.transition,'likelihoods':large.likelihoods,
                                 'evidence':large_truth.evidence,'filtering':large_truth.filtering,
                                 'seed_rule':'20261216 + 100000 * method_index + 1000 * particles + repetition',
                                 'method_order':['bootstrap','adapted']},
            'monte_carlo_results':monte_carlo,
            'references':{'latent_paths_checked':[2**3,3**9], 'exact_population_laws_checked':len(exact)+len(zero_results)}}


def plot_report(report, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig, axes = plt.subplots(2,2,figsize=(12,8.4),layout='constrained')
    fig.suptitle('Particle evidence: exact expectation, nonlinear bias, and extinction',fontsize=15)
    for method, color, marker in [('bootstrap','#c2410c','o'),('adapted','#0f766e','s')]:
        points=[r for r in report['exact_results'] if r['method']==method]
        ns=[p['particles'] for p in points]
        for ax, field in [(axes[0,0],'relative_variance'),(axes[0,1],'mean_log_ratio'),(axes[1,0],'state_1_filter_bias')]:
            ax.plot(ns,[p[field] for p in points],marker+'-',color=color,label=method.capitalize())
            ax.set_xticks(ns)
            ax.set_xlabel('Particles')
    axes[0,0].set(title='Exact relative evidence variance',ylabel='Var(Z estimate) / true evidence squared')
    axes[0,0].legend(frameon=False)
    axes[0,1].axhline(0,color='#64748b',linestyle='--',linewidth=1)
    axes[0,1].set(title='Unbiased evidence does not give unbiased logs',ylabel='E[log(Z estimate / true evidence)]')
    axes[1,0].axhline(0,color='#64748b',linestyle='--',linewidth=1)
    axes[1,0].set(title='Normalized filtering probabilities can be biased',ylabel='Mean estimated P(state 1) minus truth')
    ax=axes[1,1]
    points=[r for r in report['zero_likelihood_results'] if r['case']=='early' and r['method']=='bootstrap']
    ns=[p['particles'] for p in points]
    ax.plot(ns,[float(p['moments']['mean_evidence_given_survival']) for p in points], 'o-',
            color='#7c3aed',label='Bootstrap: keep only surviving runs')
    ax.axhline(.5,color='#0f766e',linestyle='--',label='Mean with zero-evidence runs retained')
    ax.set(xticks=ns,xlabel='Particles',ylabel='Mean evidence estimate',ylim=(.45,1.09),
           title='Discarding extinct runs raises the mean')
    ax.legend(frameon=False,fontsize=9,loc='upper right')
    ax.text(.03,.15,'True evidence = 1/2\nZero-run probability = 2^(-N)',transform=ax.transAxes,fontsize=9)
    fig.savefig(output/'audit.png',dpi=160,metadata={'Software':'finite particle evidence demo'})
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results'))
    args=parser.parse_args()
    report=experiment()
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'metrics.json').write_text(json.dumps(serializable(report),indent=2,allow_nan=False)+'\n')
    plot_report(report,args.output)
    print(json.dumps(serializable({'output':str(args.output),'references':report['references'],
                                   'positive_evidence':report['positive_model']['evidence'],
                                   'monte_carlo_results':report['monte_carlo_results']}),indent=2))


if __name__=='__main__':
    main()
