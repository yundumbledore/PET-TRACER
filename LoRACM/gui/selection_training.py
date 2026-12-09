"""Train and use a new Bayesian model-selection CM from the Module 3 sidebar."""
from datetime import datetime
from pathlib import Path
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from common import load_config
from model_selection.design import (
    DELAY, DEMO_VOXEL, DEVICES, LIBRARY, default_candidate, default_prior, default_setup,
    make_grid, noisy_tacs, p001_example, parameter_names, protocol_arrays, read_curves,
    simulate, target_names, validate_candidates,
)
from model_selection.scratch import CHECKPOINTS, stage_setup, training_options
from runtime import write_json_atomic

TRAIN_PAGE = 'Train 4 · Train CM'
TRAIN_JOB_LABEL = 'Scratch model-selection training'
PAGES = (
    'Train 1 · Candidate models', 'Train 2 · Priors & training data',
    'Train 3 · Training settings', TRAIN_PAGE,
    'Train 5 · Simulation analysis', 'Train 6 · Predict from data',
)
DEVICE_LABELS = {'auto': 'Auto (CUDA → MPS → CPU)', 'cuda:0': 'NVIDIA CUDA', 'mps': 'Apple MPS', 'cpu': 'CPU'}


@st.cache_data(show_spinner=False)
def bundled_example():
    return p001_example()


def render(root, jobs, workspace, page):
    protocol, _ = bundled_example()
    config_path = workspace / 'scratch_setup.json'
    setup = load_config(config_path) if config_path.exists() else default_setup(protocol)
    key = str(workspace)
    st.title(page)
    try:
        if page == PAGES[0]:
            define_candidates(setup, config_path, key)
        elif page == PAGES[1]:
            define_priors(setup, config_path, key)
        elif page == PAGES[2]:
            define_training(setup, config_path, key)
        elif page == TRAIN_PAGE:
            start_training(root, jobs, workspace, setup)
        else:
            predict_page(root, jobs, workspace, simulated=page == PAGES[4])
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        st.error(str(error))


def define_candidates(setup, config_path, key):
    st.write('Choose the kinetic models the CM will compare. The demo starts with reversible 2TC and 2TC-D.')
    st.caption('For each model, choose which parameters to estimate and which to keep fixed. Rates and delay use minutes.')
    previous = {c['name']: c for c in setup['candidates']}
    selected = st.multiselect('Built-in candidate models', list(LIBRARY),
                              default=[name for name, c in previous.items() if c['engine'] in LIBRARY],
                              key=f'{key}:candidate_library')
    candidates = [previous.get(name) or default_candidate(name) for name in selected]
    custom = [c for c in setup['candidates'] if c['engine'] == 'Custom']
    with st.expander('Add your own kinetic models', expanded=bool(custom)):
        st.caption('Use a trusted local Python file exposing PARAMETER_NAMES, STATE_SIZE, rhs and observe. '
                   'Provide one arterial input per curve. A model can derive another input internally, as 2TC-D does.')
        st.download_button('Download the custom 1TC template',
                           (Path(__file__).resolve().parents[1] / 'examples/custom_1tc.py').read_bytes(),
                           'custom_1tc.py', mime='text/x-python')
        count = st.number_input('Number of custom candidates', min_value=0, value=len(custom),
                                step=1, key=f'{key}:custom_count')
        for index in range(count):
            saved = custom[index] if index < len(custom) else {}
            prefix = f'{key}:custom:{index}'
            name = st.text_input('Candidate name', saved.get('name', f'Custom {index + 1}'), key=prefix + ':name').strip()
            file = st.text_input('Local Python model file', saved.get('plugin', ''), key=prefix + ':file').strip()
            order = st.text_input('Plugin parameter names in order', ', '.join(saved.get('parameters', ['K1', 'k2', 'Vb'])),
                                  key=prefix + ':parameters',
                                  help='Use the names in the plugin’s PARAMETER_NAMES. Input delay is added automatically.')
            names = [item.strip() for item in order.split(',') if item.strip()]
            candidates.append(dict(saved, name=name, engine='Custom', plugin=file, parameters=names))
    defined = []
    for index, candidate in enumerate(candidates):
        if candidate['engine'] == 'Custom':
            # Allow the user to fill the filename after selecting the parameters.
            names = list(dict.fromkeys([*candidate['parameters'], DELAY]))
        else:
            names = parameter_names(candidate)
        prefix = f'{key}:free:{candidate["engine"]}:{index}:{candidate["name"]}'
        priors, fixed = candidate.get('priors', {}), candidate.get('fixed', {})
        with st.expander(candidate['name'] or 'Unnamed model'):
            free = st.multiselect('Free parameters', names, default=[p for p in names if p not in fixed], key=prefix)
            fixed_values = {}
            for parameter in names:
                if parameter not in free:
                    midpoint = float(np.mean(default_prior(candidate, parameter)))
                    value = fixed.get(parameter, 0. if parameter == DELAY else midpoint)
                    fixed_values[parameter] = st.number_input(f'Fixed {parameter}', value=float(value),
                                                             format='%.6g', key=f'{prefix}:{parameter}')
        defined.append(dict(candidate, fixed=fixed_values,
                            priors={p: priors.get(p, list(default_prior(candidate, p))) for p in free}))
    if st.button('Save candidate models', type='primary'):
        validate_candidates(defined)
        write_json_atomic(config_path, dict(setup, candidates=defined))
        st.success('Candidates saved. Continue to Train 2 to set their priors.')


def define_priors(setup, config_path, key):
    st.write('Each candidate receives the same number of simulated TACs. Free parameters are drawn independently from the uniform ranges below.')
    simulation = setup['simulation'].copy()
    protocol = pd.DataFrame(setup['protocol'])
    with st.form(f'{key}:priors'):
        candidates = []
        for candidate in setup['candidates']:
            with st.expander(candidate['name'], expanded=True):
                priors = {}
                for name, bounds in candidate['priors'].items():
                    a, b = st.columns(2)
                    prefix = f'{key}:prior:{candidate["name"]}:{name}'
                    priors[name] = [
                        a.number_input(f'{name} lower', value=float(bounds[0]), key=prefix + ':low', format='%.7g'),
                        b.number_input(f'{name} upper', value=float(bounds[1]), key=prefix + ':high', format='%.7g'),
                    ]
                if candidate['fixed']:
                    st.caption('Fixed: ' + ', '.join(f'{p} = {value:g}' for p, value in candidate['fixed'].items()))
                candidates.append(dict(candidate, priors=priors))
        st.subheader('Acquisition and training curves')
        upload = st.file_uploader('Training schedule and AIF CSV', type=['csv'],
                                  help='Use time_min, duration_min, and aif or aif_<name> columns. '
                                       'Use multiple AIF columns to represent variability in the training inputs.')
        reset = st.checkbox('Restore the bundled P001 schedule and AIF')
        a, b, c = st.columns(3)
        for field, column, label in zip(('train', 'val', 'test'), (a, b, c), ('Training', 'Validation', 'Test')):
            setting = f'{field}_per_model'
            simulation[setting] = column.number_input(f'{label} curves per candidate', min_value=2, step=1,
                                                      value=simulation[setting])
        a, b, c = st.columns(3)
        simulation['noise_prior'] = dict(
            type='uniform',
            min=a.number_input('Noise amplitude lower', min_value=0., value=simulation['noise_prior']['min'], format='%.5g'),
            max=b.number_input('Noise amplitude upper', min_value=0., value=simulation['noise_prior']['max'], format='%.5g'),
        )
        noise_models = ['lognormal', 'gaussian']
        simulation['noise_model'] = c.selectbox('Measurement noise', noise_models,
                                                index=noise_models.index(simulation['noise_model']))
        a, b = st.columns(2)
        simulation['half_life_min'] = a.number_input('Tracer half-life (min)', min_value=.001,
                                                    value=simulation['half_life_min'])
        simulation['integration_step_min'] = b.number_input('Integration step (min)', min_value=.0001,
                                                             value=simulation['integration_step_min'], format='%.6f')
        saved = st.form_submit_button('Save priors and training data', type='primary')
    if saved:
        validate_candidates(candidates)
        if upload is not None and reset:
            raise ValueError('Choose either a new CSV or the bundled schedule.')
        if upload is not None:
            protocol = pd.read_csv(upload)
        elif reset:
            protocol, _ = bundled_example()
        times, _, _, _ = protocol_arrays(protocol)
        make_grid(times, simulation['integration_step_min'])
        if simulation['noise_prior']['min'] >= simulation['noise_prior']['max']:
            raise ValueError('The upper noise amplitude must exceed the lower amplitude.')
        write_json_atomic(config_path, dict(setup, candidates=candidates, protocol=protocol.to_dict(orient='list'),
                                            simulation=simulation))
        st.success('Priors and training data settings saved.')
    with st.expander('Current training schedule and arterial inputs'):
        st.dataframe(protocol, hide_index=True)
        st.download_button('Download training schedule and AIF CSV', protocol.to_csv(index=False),
                           'training_protocol.csv', mime='text/csv')


def define_training(setup, config_path, key):
    cfg = setup['training'].copy()
    st.write('Configure a 1D U-Net with linear TAC/AIF conditioning. The demo uses a small 32-channel network.')
    with st.form(f'{key}:training'):
        a, b, c = st.columns(3)
        cfg['epochs'] = a.number_input('Epochs', min_value=1, value=cfg['epochs'])
        cfg['batch_size'] = b.number_input('Batch size', min_value=1, value=cfg['batch_size'])
        cfg['lr'] = c.number_input('Learning rate', min_value=1e-8, value=cfg['lr'], format='%.7g')
        a, b, c = st.columns(3)
        cfg['embed_dim'] = a.number_input('Conditioning embedding width', min_value=2, value=cfg['embed_dim'], step=2)
        channel_text = b.text_input('U-Net channel widths', ', '.join(map(str, cfg['channels'])),
                                    help='Four widths divisible by 32, in encoder order.')
        cfg['sigma_data'] = c.number_input('CM sigma data', min_value=.001, value=cfg['sigma_data'])
        a, b, c = st.columns(3)
        cfg['noise_levels'] = a.number_input('CM training noise levels', min_value=2, value=cfg['noise_levels'])
        cfg['ema_decay'] = b.number_input('EMA decay', min_value=0., max_value=.99999, value=cfg['ema_decay'], format='%.5f')
        cfg['checkpoint_interval'] = c.number_input('Save periodic checkpoint every N epochs', min_value=1,
                                                    value=cfg['checkpoint_interval'])
        a, b = st.columns(2)
        cfg['seed'] = a.number_input('Random seed', min_value=0, max_value=2**32 - 1, value=cfg['seed'])
        cfg['device'] = b.selectbox('Training device', DEVICES, index=DEVICES.index(cfg['device']),
                                   format_func=DEVICE_LABELS.get)
        saved = st.form_submit_button('Save training settings', type='primary')
    if saved:
        cfg['channels'] = [int(width.strip()) for width in channel_text.split(',')]
        configured = dict(setup, training=cfg)
        training_options(configured)
        write_json_atomic(config_path, configured)
        st.success('Training settings saved.')


def new_folder(parent):
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=datetime.now().strftime('%Y%m%d-%H%M%S-'), dir=parent))


def start_training(root, jobs, workspace, setup):
    options = training_options(setup)
    times, _, aifs, _ = protocol_arrays(setup['protocol'])
    s = setup['simulation']
    st.write('Review your saved settings, then generate labelled curves and train a CM from random initialization.')
    st.table(pd.DataFrame([
        {'Candidate': c['name'], 'Free parameters': ', '.join(c['priors']) or 'None',
         'Training curves': s['train_per_model'], 'Validation curves': s['val_per_model'],
         'Test curves': s['test_per_model']} for c in setup['candidates']
    ]))
    st.caption(f'{len(times)} frames · {len(aifs)} training AIF(s) · {options["epochs"]} epochs · '
               f'batch {options["batch_size"]} · {DEVICE_LABELS[options["device"]]}')
    if st.button('Generate data and train CM', type='primary', disabled=jobs.running()):
        from runtime import select_device
        select_device(options['device'])
        run = new_folder(workspace / 'scratch_runs')
        stage_setup(setup, run)
        jobs.start(TRAIN_JOB_LABEL, [root / 'model_selection/scratch.py', 'train', run], workspace)
        st.success('Training started. You can follow dataset generation and training below.')
    runs = trained_runs(workspace)
    if runs:
        latest = runs[0]
        st.subheader('Latest available checkpoint')
        st.code(str(latest / 'cm' / 'best.pth'), language='text')
        if (latest / 'cm' / 'metrics.csv').is_file():
            metrics = pd.read_csv(latest / 'cm' / 'metrics.csv')
            if len(metrics):
                st.line_chart(metrics.set_index('epoch')[['train_loss', 'val_loss']], y_label='Consistency loss')


def trained_runs(workspace):
    return sorted((path.parent.parent for path in (workspace / 'scratch_runs').glob('*/cm/best.pth')
                   if (path.parent.parent / 'setup.json').is_file()), reverse=True)


def predict_page(root, jobs, workspace, *, simulated):
    kind = 'simulation' if simulated else 'observed'
    key = f'{workspace}:{kind}'
    runs = trained_runs(workspace)
    if not runs:
        st.info('Train a model in Train 4. Available checkpoints will appear here.')
        return
    run = Path(st.selectbox('Trained CM run', [str(p) for p in runs], format_func=lambda p: Path(p).name, key=key + ':run'))
    setup = load_config(run / 'setup.json')
    times, durations, aif_names, aifs = protocol_arrays(setup['protocol'])
    st.caption('Prediction uses the candidates and acquisition protocol saved with this training run.')
    if simulated:
        simulate_and_predict(root, jobs, workspace, run, setup, times, durations, aif_names, aifs, key)
    else:
        upload_and_predict(root, jobs, workspace, run, times, durations, aifs, key)
    folders = sorted((p.parent for p in (run / kind).glob('*/posterior.npz')), reverse=True)
    if folders:
        selection = Path(st.selectbox('Completed prediction', [str(p) for p in folders], index=0,
                                      format_func=lambda p: Path(p).name, key=f'{key}:{run}:result:{folders[0].name}'))
        show_results(selection, setup)


def inference_controls(run, key, default_device):
    checkpoints = [name for name in CHECKPOINTS if (run / 'cm' / name).is_file()]
    a, b, c, d = st.columns(4)
    return {
        'checkpoint': a.selectbox('Checkpoint', checkpoints, key=key + ':checkpoint'),
        'samples': b.number_input('Posterior draws', min_value=2, value=200, key=key + ':samples'),
        'steps': c.number_input('Reverse sampling steps', min_value=1, max_value=100, value=3, key=key + ':steps'),
        'device': d.selectbox('Prediction device', DEVICES, index=DEVICES.index(default_device),
                              format_func=DEVICE_LABELS.get, key=key + ':device'),
    }


def simulate_and_predict(root, jobs, workspace, run, setup, times, durations, aif_names, aifs, key):
    names = [c['name'] for c in setup['candidates']]
    key = f'{key}:{run}'
    name = st.selectbox('True model', names, index=len(names) - 1, key=key + ':true_model')
    candidate = setup['candidates'][names.index(name)]
    sim = setup['simulation']
    seed = int(setup['training']['seed'])
    with st.form(key + ':simulation'):
        aif_name = st.selectbox('Arterial input function', aif_names)
        truth = dict(candidate['fixed'])
        columns = st.columns(3)
        for j, p in enumerate(parameter_names(candidate)):
            if p in candidate['priors']:
                lo, hi = candidate['priors'][p]
                truth[p] = columns[j % 3].number_input(f'True {p}', min_value=float(lo), max_value=float(hi),
                                                      value=float((lo + hi) / 2), format='%.7g', key=f'{key}:{name}:{p}')
        a, b = st.columns(2)
        amp = a.number_input('Measurement noise amplitude', min_value=0.,
                             value=float(np.mean([sim['noise_prior']['min'], sim['noise_prior']['max']])))
        observation_seed = b.number_input('Simulation and prediction seed', min_value=0,
                                          max_value=2**32 - 1, value=seed + 1 if seed < 2**32 - 1 else 0)
        cfg = inference_controls(run, key + ':sim', setup['training']['device'])
        start = st.form_submit_button('Simulate and predict', type='primary', disabled=jobs.running())
    if start:
        aif = aifs[aif_names.index(aif_name)]
        grid, indices = make_grid(times, sim['integration_step_min'])
        clean = simulate(candidate, [truth[p] for p in parameter_names(candidate)], times, aif, grid, indices, run)
        tac = clean[0] if amp == 0 else noisy_tacs(clean, amp, times, durations, sim, np.random.default_rng(observation_seed))[0]
        start_prediction(root, jobs, workspace, run, 'simulation', times, np.r_[tac, aif][None, :],
                         [f'Simulated {name}'], cfg, observation_seed, truth_model=name, truth=truth, clean=clean[0])


def upload_and_predict(root, jobs, workspace, run, times, durations, aifs, key):
    key = f'{key}:{run}'
    protocol, tac = bundled_example()
    measured_times = protocol['time_min'].to_numpy()
    matching = (times.shape == measured_times.shape and np.allclose(times, measured_times, rtol=0, atol=1e-6)
                and np.allclose(durations, protocol['duration_min'].to_numpy(), rtol=0, atol=1e-6))
    x, y = DEMO_VOXEL
    label = f'P001 healthy-liver voxel (x={x}, y={y})'
    example = pd.DataFrame(dict(curve_id=label if matching else 'Curve 1',
                                time_min=times, duration_min=durations,
                                tac=tac if matching else np.zeros_like(times),
                                aif=protocol['aif'].to_numpy() if matching else aifs[0]))
    st.write('Upload paired tissue TACs and arterial input functions on the saved training schedule. '
             'Give each pair its own curve_id. Keep activity units consistent with the training inputs.')
    st.download_button('Download example paired TAC and AIF CSV', example.to_csv(index=False),
                       'example_tac_aif.csv', mime='text/csv')
    if not matching:
        st.caption('The P001 example uses a different acquisition schedule. The example CSV uses your saved schedule and placeholder TAC values.')
    with st.form(key + ':observed'):
        sources = [label, 'Upload paired CSV'] if matching else ['Upload paired CSV']
        source = st.radio('Curve source', sources)
        upload = st.file_uploader('Paired TAC and AIF CSV', type=['csv'])
        cfg = inference_controls(run, key + ':obs', load_config(run / 'setup.json')['training']['device'])
        seed = st.number_input('Prediction seed', min_value=0, max_value=2**32 - 1, value=42)
        start = st.form_submit_button('Predict model and parameters', type='primary', disabled=jobs.running())
    if start:
        if source == 'Upload paired CSV':
            if upload is None:
                raise ValueError('Select a paired TAC and AIF CSV.')
            conditioning, ids = read_curves(upload.getvalue(), times, durations)
        else:
            conditioning = np.r_[tac, protocol['aif'].to_numpy()][None, :]
            ids = [label]
        start_prediction(root, jobs, workspace, run, 'observed', times, conditioning, ids, cfg, seed)


def start_prediction(root, jobs, workspace, run, kind, times, conditioning, ids, settings, seed,
                     *, truth_model=None, truth=None, clean=None):
    from runtime import select_device

    select_device(settings['device'])
    folder = new_folder(run / kind)
    extras = {'clean': clean} if clean is not None else {}
    np.savez(folder / 'input.npz', time_min=times, conditioning=conditioning,
             curve_ids=np.asarray(ids, dtype=str), **extras)
    write_json_atomic(folder / 'request.json', {'truth_model': truth_model, 'truth': truth, **settings, 'seed': seed})
    args = [root / 'model_selection/scratch.py', 'predict', run, folder, '--seed', seed]
    for field, value in settings.items():
        args.extend([f'--{field}', value])
    jobs.start('Scratch model-selection prediction', args, workspace)
    st.success('Prediction started. Results will open after the posterior draws are saved.')


def show_results(folder, setup):
    metadata = load_config(folder / 'request.json')
    with np.load(folder / 'input.npz', allow_pickle=False) as inputs, np.load(folder / 'posterior.npz', allow_pickle=False) as result:
        times = inputs['time_min']
        ids = list(inputs['curve_ids'])
        index = st.selectbox('Curve', range(len(ids)), format_func=ids.__getitem__, key=str(folder) + ':curve')
        tac, aif = np.split(inputs['conditioning'][index], 2)
        clean = inputs['clean'] if 'clean' in inputs else None
        probabilities = result['probabilities'][index]
        draws = result['draws'][index]
        candidates = setup['candidates']
        names = [c['name'] for c in candidates]
        st.download_button('Download model probabilities CSV',
                           pd.DataFrame(result['probabilities'], index=pd.Index(ids, name='curve_id'),
                                        columns=names).to_csv(), 'model_probabilities.csv', mime='text/csv')
    winner = int(np.argmax(probabilities))
    st.subheader('Posterior model probabilities')
    st.caption(f'Most probable model: {names[winner]} ({probabilities[winner]:.1%}).'
               + (f' Simulated truth: {metadata["truth_model"]}.' if metadata['truth_model'] else ''))
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(10, 3.6), layout='constrained')
    ax.plot(times, tac, color='black', marker='.', label='Observed TAC')
    if clean is not None:
        ax.plot(times, clean, color='#2675a7', alpha=.8, label='Clean simulated TAC')
    inputs_ax = ax.twinx()
    inputs_ax.plot(times, aif, '--', color='#9d365d', label='Arterial input')
    ax.set(xlabel='Time (min)', ylabel='Tissue activity')
    inputs_ax.set_ylabel('Arterial activity', color='#9d365d')
    ax.grid(alpha=.15)
    ax.legend(handles=[*ax.lines, *inputs_ax.lines], fontsize=8)
    bars.barh(np.arange(len(names)), probabilities, color=['#237d91' if i == winner else '#8bbac5' for i in range(len(names))])
    bars.set(yticks=np.arange(len(names)), yticklabels=names, xlim=(0, 1), xlabel='Posterior probability')
    bars.invert_yaxis()
    st.pyplot(fig)
    plt.close(fig)
    model = st.selectbox('Inspect conditional parameter posterior', range(len(names)), index=winner,
                         format_func=lambda i: f'{names[i]} ({probabilities[i]:.1%})', key=f'{folder}:{index}:model')
    conditional = draws[draws[:, -1] == model]
    parameters = list(candidates[model]['priors'])
    if not len(conditional):
        st.info('No posterior draws selected this model. Increase the number of draws to resolve smaller probabilities.')
        return
    if not parameters:
        st.info('All parameters in this candidate are fixed.')
        return
    st.caption(f'{len(conditional):,} of {len(draws):,} draws selected {names[model]}.')
    targets = target_names(candidates)
    fig, axes = plt.subplots((len(parameters) + 2) // 3, 3, figsize=(10, 2.55 * ((len(parameters) + 2) // 3)),
                             squeeze=False, layout='constrained')
    summary = []
    truth = metadata['truth'] if metadata['truth_model'] == names[model] else None
    for p, ax in zip(parameters, axes.flat):
        values = conditional[:, targets.index(p)]
        low, median, high = np.quantile(values, [.025, .5, .975])
        ax.hist(values, bins=min(24, max(1, int(np.sqrt(len(values))))), color='#8dbac8', edgecolor='white')
        ax.axvspan(low, high, color='#237d91', alpha=.13)
        ax.axvline(median, color='#164a62', label='Median')
        if truth:
            ax.axvline(truth[p], color='#ce622f', ls='--', label='Truth')
        ax.set_title(p)
        ax.set_yticks([])
        ax.ticklabel_format(axis='x', style='plain', useOffset=False)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        item = {'Parameter': p, 'Median': median, '2.5%': low, '97.5%': high}
        if truth:
            item['Truth'] = truth[p]
        summary.append(item)
    for ax in list(axes.flat)[len(parameters):]:
        ax.set_visible(False)
    axes[0, 0].legend(fontsize=8)
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(pd.DataFrame(summary), hide_index=True)
