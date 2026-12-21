# NNM-RTM Analysis

Nearest-neighbour mixing and rotated trimmed means for Byzantine-robust federated learning under partial client participation.

## Overview

This project studies how nearest-neighbour mixing (NNM) changes the behavior of coordinate-wise trimmed mean (TM) and rotated trimmed mean (RTM). It examines two questions:

- How does mixing affect validation accuracy under clean conditions and the ALIE and IPM attacks?
- How does mixing affect sensitivity to the aggregation basis, Byzantine neighbour inclusion, and error relative to the honest-client mean?

The broader study tracks rotation variance and squared bias separately. A mixed pool can become less sensitive to rotation while retaining bias from the client states selected by NNM.

## Aggregation methods

| Method | Description |
| --- | --- |
| **TM** | Apply coordinate-wise trimming and average the retained values. |
| **RTM** | Rotate each block, apply TM, and rotate the result back. The training implementation averages two independently keyed views with blocks of up to 512 coordinates. |
| **NNM → TM** | Mix nearest neighbours in residual coordinates before applying TM. |
| **NNM → RTM** | Mix nearest neighbours in residual coordinates before applying RTM. |
| **Shared NNM mean** | Clean reference arm. With all rows included in each neighbourhood, NNM returns the shared pool mean. |
| **Earlier comparators** | The development matrix also includes state reconstruction and trimmed restoration. |

## Experimental setup

- **Dataset and model:** CIFAR-10 with a CNN containing 545,098 trainable parameters. Validation uses 5,000 examples held out from the training split.
- **Federated training:** 20 clients, 10 sampled per round, and a 20-slot cache. Sampled clients update their slots, and unsampled clients retain their previous cached state.
- **Local optimization:** Two SGD epochs per round, batch size 32, learning rate 0.01, and momentum 0.9.
- **Conditions:** Clean, ALIE with multiplier 1.5 and sample standard deviation, and IPM with scale 1.
- **Comparisons:** Aggregation arms within a condition and seed use paired randomness for initialization, client sampling, data loading, and rotation where applicable.
- **Primary training endpoint:** Mean validation accuracy at rounds 40, 45, 50, 55, and 60 of each 60-round run.

The full study comprises 45 development, 20 reserved confirmation, and 22 fresh-training runs. Its fixed-pool geometry analysis covers 86 final pools. The completed development continuation contributes to the training roster.

## Repository layout

| Path | Purpose |
| --- | --- |
| [`common.py`](common.py) | CNN, local training, and shared evaluation utilities. |
| [`aggregators.py`](aggregators.py) | Shared aggregation implementations and baseline methods. |
| [`attacks.py`](attacks.py) | Shared client-update perturbation utilities. |
| [`cache.py`](cache.py) | Client-state cache utilities. |
| [`gpt/v4_1/stage4/run_stage4_amended.py`](gpt/v4_1/stage4/run_stage4_amended.py) | Development training matrix, paired rotations, and the TM, RTM, and NNM training paths. |
| [`gpt/v4_1/timing_pilot/timing_pilot.py`](gpt/v4_1/timing_pilot/timing_pilot.py) | Shared Stage 4 data, aggregation, and experiment helpers. |

## Reproducibility

The recorded Stage 4 training environment used **Python 3.12.3**, **PyTorch 2.8.0+cu128**, **TorchVision 0.23.0+cu128**, **NumPy 2.2.6**, and **SciPy 1.16.3**. The training path also uses a pinned ByzFL implementation.

This repository is a core source release. Full replay requires the companion research workspace with its pinned dependencies, validation and partition bindings, and stage-specific entry points. The timing helper is part of the recorded experiment workflow. A fresh clone supports source inspection, while the companion workspace provides the inputs and runtime bindings for execution.

The supplementary evidence provides per-run round records, endpoint tables, fixed-pool diagnostics, and checksums. Training accuracy and fixed-pool error are reported separately.
