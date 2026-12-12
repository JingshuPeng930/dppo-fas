"""Regenerate the failure-metric figure from the bundled matched-seed data.

    python scripts/fas/plot_failure_metrics.py

Requires NumPy and Matplotlib; no GPU or access to the original server is needed.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

FIGS = Path(__file__).resolve().parents[2] / 'figs'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data', type=Path, default=FIGS / 'failure_metrics_curves.json')
parser.add_argument('--out-dir', type=Path, default=FIGS)
args = parser.parse_args()
args.out_dir.mkdir(parents=True, exist_ok=True)
data = json.loads(args.data.read_text())
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'axes.labelsize': 9, 'axes.titlesize': 10,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': .7, 'savefig.facecolor': 'white',
})
colors = {'Uniform DR': '#0072B2', 'Binary FAS': '#D55E00', 'Continuous FAS': '#009E73'}
styles = {'Uniform DR': '--', 'Binary FAS': '-', 'Continuous FAS': '-'}
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.45), sharex=True, sharey=True)
rows = []
for index, (ax, panel) in enumerate(zip(axes, data['panels'])):
    metric = panel['metric']
    for source in ['Uniform DR', 'Binary FAS', metric]:
        curves = sorted([c for c in panel['curves'] if c['method'] == source], key=lambda c: c['seed'])
        assert [c['seed'] for c in curves] == panel['seeds']
        # Match the paper's 16M-interaction budget, including scheduled eval rollouts.
        steps = np.asarray(curves[0]['environment_steps_including_eval'])
        for c in curves:
            np.testing.assert_array_equal(c['iterations'], curves[0]['iterations'])
            np.testing.assert_array_equal(c['environment_steps_including_eval'], steps)
        values = np.asarray([c['success'] for c in curves])
        mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
        label = 'Continuous FAS' if source == metric else source
        ax.plot(steps / 1e6, mean, color=colors[label], linestyle=styles[label],
                linewidth=1.8, label=label, zorder=3)
        ax.fill_between(steps / 1e6, np.maximum(0, mean - sd), np.minimum(1, mean + sd),
                        color=colors[label], alpha=.13, linewidth=0, zorder=2)
        for j, itr in enumerate(curves[0]['iterations']):
            rows.append({'task': panel['task'], 'method': source, 'iteration': itr,
                         'environment_steps_including_eval': int(steps[j]),
                         'n_seeds': len(curves), 'mean_success': mean[j], 'sample_sd': sd[j]})
    title = {'walker2d': 'Walker2d', 'hopper': 'Hopper', 'halfcheetah': 'Halfcheetah'}[panel['task']]
    ax.set_title(f'({chr(97 + index)}) {title}', loc='left', fontweight='bold', pad=17)
    subtitle = ('Survival shortfall' if metric == 'survival_shortfall' else 'Return shortfall')
    ax.text(0, 1.035, f'{subtitle} · {len(panel["seeds"])} seeds',
            transform=ax.transAxes, fontsize=8, color='#444444')
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_locator(MultipleLocator(4))
    ax.yaxis.set_major_locator(MultipleLocator(.2))
    ax.grid(axis='y', color='#E3E6EA', linewidth=.6, zorder=0)
    ax.tick_params(length=3, width=.6)
axes[0].set_ylabel('Balanced binary success')
fig.supxlabel('Environment steps (millions; including scheduled evaluation rollouts)', fontsize=9, y=.075)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False,
           bbox_to_anchor=(.5, 1.015), handlelength=2.5, columnspacing=2.5, fontsize=9)
fig.subplots_adjust(left=.065, right=.99, bottom=.24, top=.78, wspace=.16)
for extension in ['pdf', 'png', 'svg']:
    fig.savefig(args.out_dir / f'fig_failure_metrics.{extension}', dpi=250, bbox_inches='tight')
plt.close(fig)
with open(args.out_dir / 'failure_metrics_curves.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print('Saved PDF, PNG, SVG and summary CSV for 3 panels / 24 seed curves.')
