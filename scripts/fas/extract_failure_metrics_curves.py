"""Optional server-side extraction of the fixed report data snapshot.

Run with the GPU server's project environment, which has NumPy and PyYAML:
    python extract_failure_metrics_curves.py > failure_metrics_curves.json

The source paths under ~/dppo_fas are specific to the original experiment server.
Plotting the bundled JSON does not require this script or server access.
"""
import json
import pathlib
import pickle
import numpy as np
import yaml

root = pathlib.Path.home() / 'dppo_fas'
output = {'panels': [],
          'stored_steps_axis': 'training environment steps (evaluation excluded)',
          'figure_x_axis': 'environment steps including scheduled evaluation rollouts'}
for task, metric, seeds in [
    ('walker2d', 'survival_shortfall', [0, 1]),
    ('hopper', 'survival_shortfall', [0, 1, 2]),
    ('halfcheetah', 'return_shortfall', [0, 1, 2]),
]:
    panel = {'task': task, 'metric': metric, 'seeds': seeds, 'curves': []}
    for method in ['Uniform DR', 'Binary FAS', metric]:
        for seed in seeds:
            if method == metric:
                run = root / 'metrics_20261210/full' / f'{task}-v2_{metric}_s{seed}'
                assert (run / 'SUCCESS').exists(), str(run)
            else:
                tag = ('uniform_gv2' if task == 'hopper' else 'uniform') if method == 'Uniform DR' else (
                    'fas_gv2_a3.0_b0.9' if task == 'hopper' else 'fas_a3.0_b0.9')
                parent = root / 'log/gym-finetune' / f'{task}-medium-v2_ppo_diffusion_mlp_{tag}_ta4_td20_tdf10'
                candidates = sorted(p for p in parent.glob(f'*_{seed}')
                                    if (p / 'checkpoint/state_199.pt').exists()
                                    and (p / 'fas_history.pkl').exists())
                assert len(candidates) == 1, (str(parent), seed, [str(p) for p in candidates])
                run = candidates[0]
            train = run / 'train' if method == metric else run
            cfg = yaml.safe_load((train / '.hydra/config.yaml').read_text())
            assert cfg['seed'] == seed
            assert cfg['train']['n_train_itr'] == 200
            assert cfg['train']['val_freq'] == 10
            assert not cfg.get('force_train', False)
            stride = cfg['env']['n_envs'] * cfg['train']['n_steps'] * cfg['act_steps']
            assert stride == 80000
            if method != 'Uniform DR':
                assert cfg['fas']['alpha'] == 3.0 and cfg['fas']['beta'] == .9
            else:
                assert cfg['fas']['beta'] == 0
            history = pickle.load(open(train / 'fas_history.pkl', 'rb'))['history']
            xs, ys, iterations = [], [], []
            for entry in history:
                if entry['source'] != 'eval':
                    continue
                itr = int(entry['itr'])
                counts = np.bincount(entry['cond'], minlength=len(entry['probs']))
                successes = np.bincount(entry['cond'], weights=entry['success'], minlength=len(entry['probs']))
                assert np.isin(entry['success'], [0, 1]).all()
                seen = counts > 0
                ys.append(float((successes[seen] / counts[seen]).mean()))
                # Eval at iteration zero and every val_freq iterations does not train.
                eval_before = (itr + cfg['train']['val_freq'] - 1) // cfg['train']['val_freq']
                xs.append((itr - eval_before) * stride)
                iterations.append(itr)
            assert iterations == list(range(0, 200, 10)), (str(run), iterations)
            panel['curves'].append({'method': method, 'seed': seed, 'run': str(run),
                                    'steps': xs, 'iterations': iterations, 'success': ys,
                                    'environment_steps_including_eval': [itr * stride for itr in iterations]})
    output['panels'].append(panel)
print(json.dumps(output, indent=2))
