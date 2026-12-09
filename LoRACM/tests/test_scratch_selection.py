"""Exercise the saved-model and paired-curve contracts of the Module 3 trainer."""
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from gui.jobs import Jobs
from model_selection.design import (
    DEMO_VOXEL, default_setup, make_grid, parameter_names, p001_example,
    protocol_arrays, read_curves, simulate, target_names,
)
from model_selection.scratch import predict, stage_setup, train_run


def quick_setup(protocol):
    setup = default_setup(protocol)
    setup['simulation'].update(train_per_model=16, val_per_model=6, test_per_model=4)
    setup['training'].update(epochs=1, batch_size=8, device='cpu')
    return setup


class ScratchSelectionTests(unittest.TestCase):
    def test_model_specific_priors_and_real_scratch_checkpoint(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, threads)
        protocol, tac = p001_example()
        setup = quick_setup(protocol)
        with tempfile.TemporaryDirectory() as path:
            run = Path(path)
            stage_setup(setup, run)
            trained = train_run(run)
            self.assertTrue((trained / 'best.pth').is_file())
            state = torch.load(trained / 'best.pth', weights_only=True, map_location='cpu')
            self.assertEqual(state['training_mode'], 'cm')
            names = target_names(setup['candidates'])
            with np.load(run / 'dataset.npz', allow_pickle=False) as dataset:
                self.assertEqual(dataset['parameter_names'].tolist(), names)
                for split, count in [('train', 16), ('val', 6), ('test', 4)]:
                    labels = dataset[f'x_{split}'][:, -2].astype(int)
                    np.testing.assert_array_equal(np.bincount(labels), [count, count])
                x = dataset['x_train']
                is_dual = x[:, -2] == 1
                k1, ka, fraction = (names.index(p) for p in ('K1', 'ka', 'fA'))
                self.assertTrue(np.all(x[~is_dual, ka] == 0))
                self.assertTrue(np.all((x[is_dual, ka] >= .6) & (x[is_dual, ka] <= 2.)))
                self.assertTrue(np.all((x[is_dual, fraction] >= 0.) & (x[is_dual, fraction] <= .25)))
                self.assertFalse(np.allclose((x[is_dual, k1] - .4) / 1.6, (x[is_dual, ka] - .6) / 1.4))
            times, durations, _, aifs = protocol_arrays(protocol)
            grid, indices = make_grid(times, .01)
            candidate = setup['candidates'][1]
            values = [np.mean(candidate['priors'][p]) for p in parameter_names(candidate)]
            clean = simulate(candidate, values, times, aifs[0], grid, indices, run)[0]
            self.assertGreater(clean.max(), 0.)
            request = run / 'request'
            request.mkdir()
            np.savez(request / 'input.npz', time_min=times,
                     conditioning=np.stack([np.r_[tac, aifs[0]], np.r_[clean, aifs[0]]]))
            root = Path(__file__).resolve().parents[1]
            jobs = Jobs(root)
            jobs.start('Scratch model-selection prediction',
                       [root / 'model_selection/scratch.py', 'predict', run, request,
                        '--samples', 17, '--steps', 3, '--device', 'cpu', '--seed', 3], run)
            self.assertEqual(jobs.process.wait(timeout=45), 0, jobs.tail())
            self.assertEqual(jobs.progress()['state'], 'complete')
            with np.load(request / 'posterior.npz', allow_pickle=False) as posterior:
                self.assertEqual(posterior['draws'].shape, (2, 17, len(names)))
                self.assertTrue(np.isfinite(posterior['draws']).all())
                labels = posterior['draws'][..., -1]
                self.assertTrue(np.all(posterior['draws'][..., names.index('ka')][labels == 0] == 0.))
                np.testing.assert_allclose((labels == 1).mean(1), posterior['probabilities'][:, 1])
                np.testing.assert_allclose(posterior['probabilities'].sum(1), 1)
            with self.assertRaises(FileExistsError):
                predict(run, request, 'best.pth', samples=17, steps=3, device='cpu', seed=3)

    def test_each_uploaded_curve_keeps_its_own_aif(self):
        protocol = pd.DataFrame(dict(time_min=[.5, 1.5], duration_min=[1., 1.], aif=[8., 3.]))
        times, durations, _, _ = protocol_arrays(protocol)
        frame = pd.DataFrame(dict(curve_id=['001', '001', '002', '002'], time_min=[.5, 1.5, .5, 1.5],
                                  duration_min=[1., 1., 1., 1.], tac=[1., 3., 2., 4.], aif=[8., 3., 5., 2.]))
        y, ids = read_curves(frame.to_csv(index=False).encode(), times, durations)
        self.assertEqual(ids, ['001', '002'])
        np.testing.assert_array_equal(y, [[1., 3., 8., 3.], [2., 4., 5., 2.]])
        frame.loc[3, 'time_min'] = 2.
        with self.assertRaisesRegex(ValueError, '002: frame times'):
            read_curves(frame.to_csv(index=False).encode(), times, durations)

    def test_custom_forward_model_is_copied_for_reproducibility(self):
        protocol = pd.DataFrame(dict(time_min=[.5, 1.5], duration_min=[1., 1.], aif=[8., 3.]))
        setup = quick_setup(protocol)
        with tempfile.TemporaryDirectory() as path:
            base = Path(path)
            plugin = base / 'example.py'
            plugin.write_bytes((Path(__file__).resolve().parents[1] / 'examples/custom_1tc.py').read_bytes())
            candidate = dict(name='Custom 1TC', engine='Custom', plugin=str(plugin),
                             parameters=['K1', 'k2', 'Vb'], fixed={'Vb': .05, 'delay_min': 0.},
                             priors={'K1': [.1, 1.], 'k2': [.1, 1.]})
            setup['candidates'].append(candidate)
            run = base / 'run'
            run.mkdir()
            stage_setup(setup, run)
            plugin.unlink()
            saved = json.loads((run / 'setup.json').read_text())['candidates'][-1]
            self.assertEqual(saved['plugin'], 'candidate_2.py')
            times, _, _, aifs = protocol_arrays(protocol)
            grid, indices = make_grid(times, .01)
            result = simulate(saved, [.3, .4, .05, 0.], times, aifs[0], grid, indices, run)
            self.assertEqual(result.shape, (1, 2))
            self.assertTrue((result > 0).all())


@unittest.skipUnless(importlib.util.find_spec('streamlit'), 'Optional GUI dependency is not installed')
class ScratchSelectionGuiTests(unittest.TestCase):
    def test_completed_training_progress_is_only_shown_on_train_page(self):
        from streamlit.testing.v1 import AppTest
        from gui.navigation import WORKFLOW_PAGES
        from gui.selection_training import PAGES, TRAIN_JOB_LABEL, TRAIN_PAGE

        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as path, patch.dict(os.environ, {'PET_TRACER_WORKSPACES': path}):
            jobs = Jobs(root)
            jobs.workspace = Path(path) / 'model_selection/my_project'
            jobs.label = TRAIN_JOB_LABEL
            jobs.process = SimpleNamespace(pid=1234, poll=lambda: 0)
            jobs.log_path = Path(path) / 'training.log'
            jobs.log_path.write_text('Training completed.', encoding='utf-8')
            app = AppTest.from_file(str(root / 'gui/app.py'), default_timeout=45)
            app.query_params['module'] = 'selection'
            app.session_state['jobs'] = jobs
            app.run()
            self.assertEqual(app.sidebar.radio[0].value, 'Workflow overview')
            self.assertTrue(any(w.value == 'Train a new CM' for w in app.subheader))
            self.assertTrue(any(w.value == 'Explore the pretrained P001 demo' for w in app.subheader))
            for page in (*PAGES, *WORKFLOW_PAGES['selection']):
                self.assertTrue(any(f'**{page}**' in w.value for w in app.markdown))
            next(w for w in app.button if w.label == 'Open training workflow').click().run()
            self.assertEqual(app.sidebar.radio[0].value, PAGES[0])
            for page in (TRAIN_PAGE, PAGES[-1], WORKFLOW_PAGES['selection'][0], TRAIN_PAGE):
                with self.subTest(page=page):
                    app.sidebar.radio[0].set_value(page).run()
                    self.assertFalse(list(app.exception))
                    shown = any(w.value == 'Job progress' for w in app.subheader)
                    self.assertEqual(shown, page == TRAIN_PAGE)

    def test_saves_settings_and_routes_simulated_and_p001_requests(self):
        from streamlit.testing.v1 import AppTest
        from gui.selection_training import PAGES

        threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, threads)
        with tempfile.TemporaryDirectory() as path, patch.dict(os.environ, {'PET_TRACER_WORKSPACES': path}):
            workspace = Path(path) / 'model_selection/my_project'
            protocol, tac = p001_example()
            run = workspace / 'scratch_runs/quick'
            run.mkdir(parents=True)
            setup = quick_setup(protocol)
            stage_setup(setup, run)
            train_run(run)
            (workspace / 'scratch_setup.json').write_text(json.dumps(setup))
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'gui/app.py'), default_timeout=45)
            app.query_params['module'] = 'selection'
            app.run()
            for label, save in zip(PAGES[:3], ('Save candidate models', 'Save priors and training data',
                                               'Save training settings')):
                app.sidebar.radio[0].set_value(label).run()
                next(w for w in app.button if w.label == save).click().run()
                self.assertFalse(list(app.exception))
                self.assertFalse([item.value for item in app.error])
            app.sidebar.radio[0].set_value(PAGES[3]).run()
            with patch('gui.jobs.Jobs.start') as start:
                next(w for w in app.button if w.label == 'Generate data and train CM').click().run()
                self.assertTrue(start.called, [item.value for item in app.error])
                args = start.call_args.args[1]
            self.assertEqual(args[1], 'train')
            self.assertTrue((Path(args[2]) / 'setup.json').is_file())
            app.sidebar.radio[0].set_value(PAGES[4]).run()
            with patch('gui.jobs.Jobs.start') as start:
                next(w for w in app.button if w.label == 'Simulate and predict').click().run()
                self.assertTrue(start.called, [item.value for item in app.error])
                args = start.call_args.args[1]
            request = Path(args[3])
            prediction = predict(run, request, 'best.pth', samples=17, steps=3, device='cpu', seed=3)
            self.assertTrue(prediction.is_file())
            app.run()
            self.assertFalse(list(app.exception))
            self.assertTrue(any(w.value == 'Posterior model probabilities' for w in app.subheader))
            app.sidebar.radio[0].set_value(PAGES[5]).run()
            self.assertIn(f'x={DEMO_VOXEL[0]}, y={DEMO_VOXEL[1]}', next(r for r in app.radio if r.label == 'Curve source').value)
            with patch('gui.jobs.Jobs.start') as start:
                next(w for w in app.button if w.label == 'Predict model and parameters').click().run()
                self.assertTrue(start.called, [item.value for item in app.error])
                args = start.call_args.args[1]
            with np.load(Path(args[3]) / 'input.npz', allow_pickle=False) as request:
                np.testing.assert_array_equal(request['conditioning'][0, :len(tac)], tac)
            self.assertFalse(list(app.exception))
