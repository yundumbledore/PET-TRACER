"""Candidate definitions, simulated pairs, and measured curve input for scratch CMs."""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from measurement_noise import apply_measurement_noise, noise_metadata
from protocol import load_model, validate_names, validate_times
from runtime import Progress, check_cancelled
from .core import ACTIVE, MODELS, PARAMETERS, load_demo
from .kinetics import simulate_kinetic_model

MODEL_INDEX = 'model_index'
DELAY = 'delay_min'
DEMO_VOXEL = (80, 318)  # x, y; healthy liver example in the manuscript
LIBRARY = {name.replace('-Dual', '-D'): i for i, name in enumerate(MODELS)}
DEVICES = ('auto', 'cuda:0', 'mps', 'cpu')
PRIORS = {
    'K1': (0., 2.), 'k2': (0., 2.), 'k3': (0., 1.), 'k4': (0., .2),
    'k5': (0., 1.), 'k6': (0., .5), 'Vb': (0., .2), 'ka': (.1, 3.),
    'fA': (0., 1.), DELAY: (-10 / 60, 50 / 60),
}
LIVER_PRIORS = {'K1': (.4, 2.), 'k2': (.2, 1.8), 'k3': (.001, .08),
                'k4': (.015, .15), 'ka': (.6, 2.), 'fA': (0., .25)}


def default_prior(candidate, name):
    if candidate['engine'] == '2TC-D' and name in LIVER_PRIORS:
        return LIVER_PRIORS[name]
    if candidate['engine'] == '2TC' and name == 'k3':
        return (0., .5)
    return PRIORS.get(name, (0., 1.))


def parameter_names(candidate):
    engine = candidate['engine']
    if engine in LIBRARY:
        names = [PARAMETERS[i] for i in ACTIVE[LIBRARY[engine]]]
    elif engine == 'Custom':
        names = validate_names(candidate['parameters'])
        if MODEL_INDEX in names or DELAY in names:
            raise ValueError(f'Custom parameter names cannot include {MODEL_INDEX} or {DELAY}.')
        if not candidate.get('plugin') or Path(candidate['plugin']).suffix.lower() != '.py':
            raise ValueError(f"Give {candidate['name']} a local Python model file.")
    else:
        raise ValueError(f'Unknown forward model {engine!r}.')
    return [*names, DELAY]


def default_candidate(name):
    candidate = {'name': name, 'engine': name, 'fixed': {}}
    candidate['priors'] = {p: list(default_prior(candidate, p)) for p in parameter_names(candidate)}
    return candidate


def p001_example():
    data = load_demo()
    x, y = DEMO_VOXEL
    index = data['ids'][y, x]
    if index < 0:
        raise ValueError('The bundled healthy-liver example falls outside the P001 mask.')
    protocol = pd.DataFrame({'time_min': data['times'], 'duration_min': data['durations'], 'aif': data['aif']})
    return protocol, data['tac'][index].copy()


def default_setup(protocol):
    return {
        'candidates': [default_candidate(name) for name in ('2TC', '2TC-D')],
        'protocol': protocol.to_dict(orient='list'),
        'simulation': {
            'train_per_model': 4000, 'val_per_model': 500, 'test_per_model': 100,
            'noise_model': 'lognormal', 'noise_timing': 'frame_duration',
            'noise_prior': {'type': 'uniform', 'min': 3., 'max': 7.},
            'half_life_min': 109.8, 'integration_step_min': .01,
        },
        'training': {
            'epochs': 30, 'batch_size': 128, 'lr': .001, 'embed_dim': 64,
            'channels': [32, 32, 32, 32], 'sigma_data': 1., 'noise_levels': 15,
            'ema_decay': .99, 'seed': 42, 'device': 'auto', 'checkpoint_interval': 10,
        },
    }


def protocol_arrays(table):
    table = pd.DataFrame(table)
    if not {'time_min', 'duration_min'} <= set(table):
        raise ValueError('Training CSV requires time_min, duration_min and at least one AIF column.')
    columns = [c for c in table if c == 'aif' or c.startswith('aif_')]
    if not columns:
        raise ValueError('Use aif or aif_<name> for arterial input columns.')
    times = validate_times(table['time_min'].to_numpy())
    durations = table['duration_min'].to_numpy(dtype=float)
    aifs = table[columns].to_numpy(dtype=float).T
    if not np.isfinite(durations).all() or np.any(durations <= 0):
        raise ValueError('Frame durations must be finite and positive.')
    if not np.isfinite(aifs).all() or np.any(aifs < 0) or np.any(aifs.max(axis=1) <= 0):
        raise ValueError('Each AIF must be finite, nonnegative and contain positive activity.')
    return times, durations, columns, aifs


def validate_candidates(candidates):
    if len(candidates) < 2:
        raise ValueError('Define at least two competing models.')
    names = validate_names([c['name'] for c in candidates])
    if len(set(name.casefold() for name in names)) != len(names):
        raise ValueError('Candidate names must be unique.')
    for candidate in candidates:
        expected = set(parameter_names(candidate))
        priors, fixed = candidate['priors'], candidate['fixed']
        if set(priors) | set(fixed) != expected or set(priors) & set(fixed):
            raise ValueError(f"Specify each parameter of {candidate['name']} as either fixed or free.")
        for name, bounds in priors.items():
            lo, hi = bounds
            check_bounds(candidate, name, lo, hi, free=True)
        for name, value in fixed.items():
            check_bounds(candidate, name, value, value, free=False)


def check_bounds(candidate, name, lo, hi, *, free):
    if not np.isfinite([lo, hi]).all() or (free and lo >= hi):
        raise ValueError(f"Use finite, increasing bounds for {candidate['name']} / {name}.")
    if candidate['engine'] != 'Custom' and name != DELAY:
        if lo < 0 or (name in ('Vb', 'fA') and hi > 1):
            raise ValueError(f"{candidate['name']} / {name} requires nonnegative values; fractions must be in [0, 1].")


def target_names(candidates):
    """A coordinate for each free kinetic parameter, plus one discrete model index."""
    return [*dict.fromkeys(p for c in candidates for p in parameter_names(c) if p in c['priors']), MODEL_INDEX]


def make_grid(times, step):
    if not np.isfinite(step) or step <= 0 or times[-1] / step > 100000:
        raise ValueError('Integration step must be positive and give at most 100,000 dense intervals.')
    grid = np.unique(np.r_[np.arange(0., times[-1], step), times])
    return grid, np.searchsorted(grid, times)


def simulate(candidate, values, times, aifs, grid, indices, plugin_base, custom_model=None):
    """Preserve each row's input and delay while solving its kinetic model."""
    names = parameter_names(candidate)
    values = np.atleast_2d(np.asarray(values, dtype=float))
    aifs = np.broadcast_to(aifs, (len(values), len(times)))
    if values.shape[1] != len(names) or not np.isfinite(values).all():
        raise ValueError('Expected one finite value per candidate parameter, in model order.')
    delayed = np.stack([np.interp(grid - delay, np.r_[0., times], np.r_[0., aif], left=0.)
                        for delay, aif in zip(values[:, -1], aifs)])
    engine = candidate['engine']
    if engine == 'Custom':
        from simulate_protocol import integrate
        model = custom_model or load_plugin(candidate, plugin_base)
        clean = integrate(model, values[:, :-1], delayed, grid)[:, indices]
    else:
        dt = np.r_[0., np.diff(grid)]
        with np.errstate(over='ignore', invalid='ignore'):
            clean = simulate_kinetic_model(LIBRARY[engine], values[:, :-1].T, delayed.T, dt, indices).T
    if not np.isfinite(clean).all() or np.any(clean < -1e-8):
        raise ValueError(f"Invalid clean TAC for {candidate['name']}. Check the model, priors and integration step.")
    return np.maximum(clean, 0.)


def load_plugin(candidate, base):
    return load_model({'model': 'custom', 'model_file': str(Path(base) / candidate['plugin']),
                       'parameter_names': candidate['parameters']})


def noisy_tacs(clean, amplitude, times, durations, settings, rng):
    return apply_measurement_noise(clean, amplitude, times, settings['half_life_min'],
                                  rng.standard_normal(clean.shape), frame_durations=durations,
                                  model=settings['noise_model'], timing=settings['noise_timing'])


def generate_dataset(setup, folder):
    """Simulate all candidates under a uniform model prior using independent draws."""
    candidates = setup['candidates']
    validate_candidates(candidates)
    times, durations, _, aifs = protocol_arrays(setup['protocol'])
    settings = setup['simulation']
    grid, indices = make_grid(times, settings['integration_step_min'])
    names = target_names(candidates)
    counts = {s: settings[f'{s}_per_model'] for s in ('train', 'val', 'test')}
    if any(not isinstance(n, int) or isinstance(n, bool) or n < 2 for n in counts.values()):
        raise ValueError('Use at least two curves per candidate in each data split.')
    prior = settings['noise_prior']
    lo, hi = prior['min'], prior['max']
    if not np.isfinite([lo, hi]).all() or not 0 <= lo < hi:
        raise ValueError('Use finite measurement-noise bounds with 0 <= lower < upper.')
    if not np.isfinite(settings['half_life_min']) or settings['half_life_min'] <= 0:
        raise ValueError('Tracer half-life must be finite and positive.')
    provenance = noise_metadata(settings)
    rng = np.random.default_rng(setup['training']['seed'])
    plugins = {i: load_plugin(c, folder) for i, c in enumerate(candidates) if c['engine'] == 'Custom'}
    out = {'t_meas': times, 'frame_durations_min': durations, 'parameter_names': np.asarray(names),
           'measurement_noise_json': json.dumps(provenance)}
    progress = Progress('Simulating balanced training data', sum(counts.values()) * len(candidates), 'curves')
    completed = 0
    chunk = max(1, min(256, 500000 // len(grid)))
    for split, count in counts.items():
        x = np.zeros((count * len(candidates), len(names) + 1), dtype=np.float32)
        y = np.empty((len(x), 2 * len(times)), dtype=np.float32)
        for model, candidate in enumerate(candidates):
            pnames = parameter_names(candidate)
            for start in range(0, count, chunk):
                check_cancelled()
                batch = min(chunk, count - start)
                rows = slice(model * count + start, model * count + start + batch)
                values = np.column_stack([
                    rng.uniform(*candidate['priors'][p], batch) if p in candidate['priors']
                    else np.full(batch, candidate['fixed'][p]) for p in pnames
                ])
                for j, p in enumerate(pnames):
                    if p in candidate['priors']:
                        x[rows, names.index(p)] = values[:, j]
                x[rows, -2] = model
                amp = rng.uniform(lo, hi, (batch, 1))
                x[rows, -1] = amp[:, 0]
                selected = aifs[rng.integers(len(aifs), size=batch)]
                clean = simulate(candidate, values, times, selected, grid, indices, folder, plugins.get(model))
                y[rows, :len(times)] = noisy_tacs(clean, amp, times, durations, settings, rng)
                y[rows, len(times):] = selected
                completed += batch
                progress.update(completed, split=split, candidate=candidate['name'])
        order = rng.permutation(len(x))
        out[f'x_{split}'], out[f'y_{split}'] = x[order], y[order]
    check_cancelled()
    destination = Path(folder) / 'dataset.npz'
    np.savez(destination, **out)
    progress.update(completed, state='complete')
    return destination


def read_curves(csv_data, expected_times, expected_durations):
    """Read one paired TAC/AIF per curve_id on the saved training schedule."""
    frame = pd.read_csv(io.BytesIO(csv_data), dtype={'curve_id': 'string'})
    if frame.empty or not {'time_min', 'tac', 'aif'} <= set(frame):
        raise ValueError('Upload a nonempty CSV with time_min, tac, aif and optional curve_id.')
    if 'curve_id' not in frame:
        frame['curve_id'] = 'Curve 1'
    if frame['curve_id'].isna().any() or frame['curve_id'].str.strip().eq('').any():
        raise ValueError('Every curve_id must be nonempty.')
    curves, ids = [], []
    for name, group in frame.groupby('curve_id', sort=False):
        times = validate_times(group['time_min'].to_numpy(), f'{name}: time_min')
        if times.shape != expected_times.shape or not np.allclose(times, expected_times, rtol=0, atol=1e-6):
            raise ValueError(f'{name}: frame times must match the trained CM schedule (in minutes).')
        if 'duration_min' in group and not np.allclose(group['duration_min'].to_numpy(dtype=float),
                                                      expected_durations, rtol=0, atol=1e-6):
            raise ValueError(f'{name}: frame durations must match the trained CM schedule.')
        tac, aif = (group[key].to_numpy(dtype=float) for key in ('tac', 'aif'))
        if not np.isfinite(tac).all() or not np.isfinite(aif).all() or np.any(aif < 0) or not np.any(aif > 0):
            raise ValueError(f'{name}: use finite TAC values and a finite nonnegative, nonzero AIF.')
        curves.append(np.r_[tac, aif])
        ids.append(str(name))
    return np.stack(curves), ids
