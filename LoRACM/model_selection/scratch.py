"""Train and run a joint model-selection CM using PET-TRACER's scratch CM engine."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__ or str(ROOT) not in sys.path:
    # The GUI launcher puts this script's folder first; prefer the shared infer.py.
    sys.path.insert(0, str(ROOT))

from common import load_config
from model_selection.design import DEVICES, generate_dataset, protocol_arrays, target_names, validate_candidates
from runtime import Progress, check_cancelled, select_device, write_json_atomic
from training_config import resolve_training_config

CHECKPOINTS = ('best.pth', 'last.pth')


def training_options(setup):
    validate_candidates(setup['candidates'])
    times, _, _, _ = protocol_arrays(setup['protocol'])
    names = target_names(setup['candidates'])
    return resolve_training_config(
        {**setup['training'], 'posterior_method': 'cm', 'embedy': 'Linear', 'drop_last': False},
        {'x_dim': len(names), 'y_dim': 2 * len(times), 'parameter_names': names,
         'counts': {'train': len(setup['candidates']) * setup['simulation']['train_per_model']}},
        mode='cm',
    )


def stage_setup(setup, folder):
    """Snapshot a project before launch so later edits cannot change a run."""
    setup = json.loads(json.dumps(setup))
    training_options(setup)
    for index, candidate in enumerate(setup['candidates']):
        if candidate['engine'] == 'Custom':
            source = Path(candidate['plugin']).expanduser()
            if not source.is_file():
                raise ValueError(f"Local Python file for {candidate['name']} was not found: {source}")
            destination = f'candidate_{index}.py'
            shutil.copyfile(source, folder / destination)
            candidate['plugin'] = destination
    write_json_atomic(folder / 'setup.json', setup)


def train_run(folder):
    from train_cm import main as train_cm

    folder = Path(folder).resolve()
    setup = load_config(folder / 'setup.json')
    cfg = training_options(setup)
    select_device(cfg['device'])
    print(f"Preparing a balanced training dataset for {len(setup['candidates'])} candidates.", flush=True)
    dataset = generate_dataset(setup, folder)
    check_cancelled()
    return train_cm(dict(cfg, dataset_dir=str(dataset), save_dir=str(folder), exp_name='cm'))


def model_indices(draws, model_count):
    """Decode the sampled coordinate before conditioning on the candidate."""
    return np.clip(np.rint(draws[..., -1]), 0, model_count - 1).astype(np.int64)


def predict(run, request, checkpoint, *, samples, steps, device, seed):
    import torch
    from infer import check_mps_forward, inference_chunks, sample
    from model_factory import build_model
    from posterior_methods import sampling_schedule

    run, request = Path(run), Path(request)
    if samples < 2 or not 1 <= steps <= 100:
        raise ValueError('Use at least two posterior draws and 1–100 reverse steps.')
    if checkpoint not in CHECKPOINTS:
        raise ValueError('Select an available best or last checkpoint.')
    destination = request / 'posterior.npz'
    if destination.exists():
        raise FileExistsError(f'Prediction already exists: {destination}')
    setup = load_config(run / 'setup.json')
    n_models = len(setup['candidates'])
    model_folder = run / 'cm'
    cfg = load_config(model_folder / 'model_params.json')
    scaling = load_config(model_folder / 'scaling_params.json')
    if scaling['parameter_names'] != target_names(setup['candidates']):
        raise ValueError('Checkpoint coordinates do not match the saved candidate definitions.')
    with np.load(request / 'input.npz', allow_pickle=False) as data:
        observed = data['conditioning']
        times = data['time_min']
    expected = np.asarray(scaling['t_meas'])
    if times.shape != expected.shape or not np.allclose(times, expected, rtol=0, atol=1e-6):
        raise ValueError('Prediction frame times must match the trained CM schedule.')
    if observed.ndim != 2 or observed.shape[1] != cfg['y_dim'] or not len(observed) or not np.isfinite(observed).all():
        raise ValueError('Invalid paired TAC/AIF data for this checkpoint.')
    if len(observed) * samples * cfg['x_dim'] > 20_000_000:
        raise ValueError('This prediction exceeds 20 million stored sample values. Use fewer curves or draws per run.')
    torch.manual_seed(seed)
    device = select_device(device)
    network = build_model(cfg, torch.device('cpu'), training=False)
    state = torch.load(model_folder / checkpoint, map_location='cpu', weights_only=True)
    if state.get('training_mode') != 'cm' or state.get('posterior_method') != 'cm':
        raise ValueError('Expected a scratch discrete CM checkpoint.')
    network.load_state_dict(state['model_state_dict'], strict=True)
    network.to(device).eval()
    y = (observed - scaling['y_mean']) / scaling['y_std']
    x_mean, x_std = np.asarray(scaling['x_mean']), np.asarray(scaling['x_std'])
    schedule = sampling_schedule('cm', steps)
    batch, chunk = inference_chunks(min(8, len(y)), min(64, samples), device)
    if device.type == 'mps':
        check_mps_forward(network, torch.as_tensor(y[:batch], dtype=torch.float32), cfg['x_dim'], batch * chunk)
    draws = np.empty((len(y), samples, cfg['x_dim']), dtype=np.float32)
    progress = Progress('Model-selection posterior prediction', len(y) * samples, 'draws')
    for start in range(0, len(y), batch):
        observed_batch = torch.as_tensor(y[start:start + batch], dtype=torch.float32, device=device)
        for offset in range(0, samples, chunk):
            check_cancelled()
            count = min(chunk, samples - offset)
            latent = sample(network, observed_batch, count, cfg['x_dim'], schedule)
            draws[start:start + len(observed_batch), offset:offset + count] = latent.cpu().numpy() * x_std + x_mean
            progress.update(start * samples + len(observed_batch) * (offset + count), device=str(device))
    if not np.isfinite(draws).all():
        raise ValueError('Posterior draws are non-finite; check the checkpoint and device.')
    labels = model_indices(draws, n_models)
    probabilities = np.stack([(labels == index).mean(axis=1) for index in range(n_models)], axis=1)
    for model, candidate in enumerate(setup['candidates']):
        selected = labels == model
        for slot, name in enumerate(scaling['parameter_names'][:-1]):
            if name not in candidate['priors']:
                draws[..., slot][selected] = 0.
    draws[..., -1] = labels
    check_cancelled()
    staged = request / '.posterior.tmp'
    try:
        with staged.open('wb') as stream:
            np.savez(stream, draws=draws, probabilities=probabilities)
        check_cancelled()
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)
    progress.update(len(y) * samples, state='complete', device=str(device))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    train = actions.add_parser('train')
    train.add_argument('run', type=Path)
    prediction = actions.add_parser('predict')
    prediction.add_argument('run', type=Path)
    prediction.add_argument('request', type=Path)
    prediction.add_argument('--checkpoint', choices=CHECKPOINTS, default='best.pth')
    prediction.add_argument('--samples', type=int, default=200)
    prediction.add_argument('--steps', type=int, default=3)
    prediction.add_argument('--device', choices=DEVICES, default='auto')
    prediction.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.action == 'train':
        train_run(args.run)
    else:
        predict(args.run, args.request, args.checkpoint, samples=args.samples, steps=args.steps,
                device=args.device, seed=args.seed)


if __name__ == '__main__':
    main()
