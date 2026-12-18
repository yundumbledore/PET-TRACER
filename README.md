# PET-TRACER

<img src="Assets/PET-TRACER_logo.png" alt="PET-TRACER logo" width="480">

**Bayesian kinetic modelling for dynamic total-body PET**

PET-TRACER uses generative models to estimate kinetic parameter posteriors, create parametric images, and perform Bayesian kinetic model selection from dynamic PET time–activity curves (TACs) and input functions.

The toolbox provides a local browser GUI and terminal workflows for Windows, Linux, and Apple Silicon macOS. Computation supports NVIDIA CUDA and Apple MPS, with CPU as a fallback.

## Three functions

![PET-TRACER graphical interface showing model training, LoRA adaptation and Bayesian kinetic model selection](Assets/PET-TRACER_GUI.jpg)

1. **Train a model from scratch.** Choose from 3 generative diffusion models **Consistency Model (CM)**, **Improved MeanFlow (iMF)** and **Continuous-Time Consistency Model (sCM)**. They learn to sample kinetic parameters conditioned on a tissue TAC and arterial input function. [Module 1 training guide](LoRACM/docs/TRAIN_CM.md)
2. **Adapt a pre-trained CM to a new scenario with LoRA.** Use LoRACM to fine-tune a pre-trained CM for a new study or acquisition protocol.
3. **Train a CM for Bayesian kinetic model selection.** Train a generative diffusion model to do Bayesian model selection. As a demonstration, the default chooses from 2TC and 2TC-D given an observed TAC and arterial input function. You can define your own candidate models. A demonstration of choosing from 7 competing models from FDG TB-PET is available in this module. [Module 3 guide](LoRACM/docs/MODEL_SELECTION.md)

## Get started

Follow the [installation guide](LoRACM/docs/INSTALLATION.md), then launch the GUI from the repository root:

```bash
python launch_gui.py
```

[User manual and terminal workflows](LoRACM/README.md) · [GUI guide](LoRACM/docs/WORKBENCH.md) · [Model-selection guide](LoRACM/docs/MODEL_SELECTION.md) · [Original framework](docs/legacy-framework.md)

## Research, support, and licence

- *Generative Consistency Models for Estimation of Kinetic Parametric Image Posteriors in Total-Body PET*. [IEEE Transactions on Medical Imaging](https://ieeexplore.ieee.org/abstract/document/11517565).
- *A General-Purpose Adaptable Foundation Model for Total-Body PET Kinetic Modelling*. [Under Review at IEEE Transactions on Medical Imaging](https://arxiv.org/pdf/2610.41093)
- *Generative Consistency Models for Bayesian Kinetic Model Selection in PET*. [Under Review at IEEE Transactions on Medical Imaging](https://arxiv.org/pdf/2611.12235)

**Team:** Yun Zhao and Steven Meikle (The University of Sydney, Australia), Andrew Reader (King’s College London, UK), and Yanan Fan (CSIRO Technology, Australia).

For support, [open an issue](https://github.com/yundumbledore/PET-TRACER/issues) or contact [yun.zhao@sydney.edu.au](mailto:yun.zhao@sydney.edu.au) / [steven.meikle@sydney.edu.au](mailto:steven.meikle@sydney.edu.au).

Software: [MIT licence](LICENSE). See [data and model provenance](LoRACM/docs/DATA_PROVENANCE.md) for the bundled assets.
