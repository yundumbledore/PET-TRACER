# Bayesian kinetic model selection

Module 3 has two workflows in the sidebar. The **Train** pages generate supervised simulations, train a new CM, and predict on individual or uploaded curves. The **P001 demonstration** pages use the manuscript's original seven-model checkpoint.

## Train your own model-selection CM

1. **Candidate models**. Start with reversible **2TC** and **2TC-D**, or choose other built-in compartment models. Select free parameters within each candidate and give fixed parameters their values. Set `delay_min` to a fixed zero to omit delay. For a custom candidate, provide a self-contained local Python file with the same batched `PARAMETER_NAMES`, `STATE_SIZE`, `rhs` and `observe` interface as the downloadable example. The input to the plugin is the delay-adjusted AIF. For 2TC-D, the portal contribution is generated from that arterial curve by first-order transit.
2. **Priors & training data**. Set a uniform range for each free parameter. Draws are independent and candidate counts are equal, giving a uniform model prior. The default is 4,000 training, 500 validation and 100 test curves **per candidate**. The simulation uses the P001 35-frame schedule and AIF, log-normal measurement noise with amplitude 3–7 and actual frame durations, and the FDG half-life. To change the schedule or include multiple arterial input curves, upload a CSV with `time_min,duration_min,aif` and optional `aif_<name>` columns. The simulator samples the supplied AIF curves with equal probability. Use representative AIFs and priors for your experiment.
3. **Training settings**. Edit the compact 1D U-Net (four channel widths of 32 and a linear embedding of width 64 by default), epochs, batch size, learning rate, and CM settings. Choose CUDA, MPS or CPU, or let Auto choose. The default is 30 epochs. For a quick installation check, reduce the curve counts, epochs and batch size together.
4. **Train CM**. Review the saved configuration, then generate the dataset and train from random initialization. The monitor shows progress and logs. Each run preserves its own model definitions, priors, protocol, dataset, scaling statistics and checkpoints. The best checkpoint is chosen by validation consistency loss. The small default is a workflow demonstration.
5. **Simulation analysis**. Select a true model, an AIF and one parameter set, then choose measurement-noise amplitude and a seed. Run the trained model and view the TAC, model probabilities, and model-conditional parameter posteriors. The truth is marked on the corresponding conditional plots when that model receives posterior draws.
6. **Predict from data**. Use the bundled P001 healthy-liver voxel at **x=80, y=318** with its measured arterial input, or upload a paired TAC/AIF CSV. The bundled voxel is offered with its original acquisition schedule. Each `curve_id` can have its own AIF. Frame times, order and activity units should match the training settings. `duration_min` is optional; if supplied, it must also match. The GUI provides a complete example with the saved training schedule.

Example upload layout (the GUI download contains all frames):

```csv
curve_id,time_min,duration_min,tac,aif
voxel_1,0.0416666667,0.0833333333,0.0,0.0
voxel_1,0.125,0.0833333333,12.5,3.8
```

Both prediction pages save posterior draws by curve and report the fraction assigned to each model. Inspect any candidate's conditional parameter posterior with its median and 95% equal-tailed credible interval. Only the selected model’s free parameters are available as posterior draws. Other coordinates are padded with zero and fixed values are recorded in the run setup. Predictions and checkpoints stay in the Module 3 project folder.

## Included manuscript demonstration

- FDG subject **P001, coronal slice 116**.
- 35 measured frames and **83,608 foreground voxel TACs**.
- The V8TD **epoch-1169 EMA checkpoint**, its original architecture and scaling parameters.
- Model indices: **0 = 0TC**, **1 = 1TC**, **2 = 1TC-Dual**, **3 = 2TC**, **4 = 2TC-Dual**, **5 = 3TC**, **6 = 3TC-Dual**.
- A slice-only mask extracted from `P001_mask.npy[:, 116, :]`, preserving C-order masked-voxel identity. The full volume is unnecessary for this demo.

The pretrained demonstration uses this subject and slice. The training workflow above supports custom protocols and uploaded TACs. The model's learned posterior depends on its simulation distribution; anatomical plausibility does not establish physiological ground truth.

## Browser workflow

Launch PET-TRACER with the usual launcher. The welcome page has three independent modules. Choose **Bayesian Model Selection**.

1. **P001 demonstration**: review the supplied subject, model library and reference map.
2. **Inference settings**: set posterior draws per voxel, reverse sampling steps, voxel curve batch size, posterior sample chunk size, device and random seed. Settings save automatically for this project.
3. **Run inference**: start sampling and follow progress. Each completed run gets a new output folder. Stop requests discard incomplete results instead of publishing a partial map.
4. **Explore results**: click a voxel on the map, then click a model-probability bar. The viewer shows that model's conditional parameter posteriors and forward-simulates every selected-model joint draw using **its own kinetics and input-function delay**. The plot shows the posterior mean curve and a transparent pointwise 95% credible band (2.5th–97.5th percentiles). Coordinates match the notebook's original x/y convention, with row zero at the bottom of the display.

The map can use opacity to show the winning model's posterior probability. A parameter summary reports medians and 95% equal-tailed credible intervals. Curve summaries preserve dependencies within each joint parameter/delay draw and condition on the selected model. They describe uncertainty in the noiseless model response, without adding new measurement noise; the band is pointwise rather than a simultaneous 95% envelope. Non-finite curves are omitted with their count reported; finite curves with nonphysical parameters are retained and flagged without clipping samples. The tissue y-axis follows the observed voxel TAC, and the aorta input uses a separate right-hand scale.

Download the model-selection CSV, map PNG, parameter-posterior PNG or selected-voxel joint samples from the viewer.

## Sampling and memory

Defaults are **200 draws per voxel and 3 reverse CM sampling steps**, following the research inference script. Voxel batch size **16** and sample chunk **64** are conservative starting values instead of expanding 1,000 × 200 draws simultaneously. They may be increased on suitable hardware. A seed of 42 makes repeated runs with the same device and chunk settings reproducible subject to backend determinism; changing batch/chunk size changes random-number assignment and does not imply identical Monte Carlo samples.

Conditioning uses the original concatenation **[35 TAC values, 35 AIF values]**, its saved mean/std, and the original inverse transform for the 11-element joint output:

```text
K1, k2, k3, k4, k5, k6, Vb, ka, fA, model_index, delay_min
```

Model indices are rounded and clipped to 0–6; inactive kinetic parameters are zeroed per draw. **Delay is preserved for every model, in minutes.** The forward models, dense-grid Euler convention and delay shift are ported from `InteractiveViewer.py`.

The full 200-draw array occupies approximately **0.69 GiB on disk** before any optional export. Sampling writes to a memory-mapped array and the viewer loads only the selected voxel's samples. Enabling notebook-compatible `Posteriors.npz` requires additional storage and compression time.

CPU, supported CUDA GPUs and Apple MPS are selectable. Auto uses CUDA, then MPS, then CPU. MPS expanded batches are capped at 4,096 draws and the actual model evaluation is checked against CPU before publishing results. Device availability alone does not establish numerical equivalence on every hardware/software combination.

## Terminal workflow

From `LoRACM/`, using the same Python environment as the GUI:

```bash
python model_selection/infer.py --output /path/to/project/results/P001_run1 --samples 200 --steps 3 --batch-size 16 --sample-chunk 64 --device auto --seed 42
```

The output folder must not already exist. A small installation check is available without running the entire slice:

```bash
python model_selection/infer.py --output /path/to/project/results/installation_check --samples 16 --steps 3 --batch-size 2 --sample-chunk 8 --device cpu --limit 4
```

Omit `--limit` to infer the full slice. Add `--export-npz` for the old notebook-compatible posterior archive.

Each result contains:

```text
posteriors.npy       Memory-mapped joint samples [voxel, draw, 11]
selection.npz        Seven model probabilities, MAP index, confidence and voxel identities
Model_Selection.csv  Per-voxel MAP index and posterior probability
metadata.json        Exact checkpoint/data hashes, settings, device and elapsed time
Posteriors.npz       Optional compatibility archive
```

The included asset manifest records checkpoint, config, TAC and mask hashes. No precomputed 406-MB posterior archive is included; users run inference with the supplied model.

## Scope of the release

The browser viewer reimplements the original notebook's ipympl desktop dashboard and requires no Jupyter server. Scratch training reuses the toolbox's discrete consistency objective and trains on the protocol specified in the project. The pretrained P001 results use the checkpoint and scaling supplied with the manuscript example.
