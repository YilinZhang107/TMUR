# 🧭 Are Independently Estimated View Uncertainties Comparable? Unified Routing for Trusted Multi-View Classification

Official implementation of **TMUR**, accepted at **ACM Multimedia 2026 (MM '26)**.

TMUR uses a unified router to combine evidence from view-private experts and a collaborative expert for trusted multi-view classification.

## 🗂️ Repository Structure

```text
src/release/
├── config.py              # all common and dataset-specific hyperparameters
├── data.py                # the 14 paper datasets, splitting, and scaling
├── main.py                # TMUR training entry point
├── metrics.py             # accuracy, AUROC, Brier, probability ECE, and U-ECE
├── model.py               # TMUR model and objective
└── requirements.txt
```

## 🛠️ Installation

Python 3.10 or newer is recommended. Install the dependencies with:

```bash
pip install -r src/release/requirements.txt
```

The code automatically uses CUDA when it is available and otherwise runs on CPU.

## 📦 Datasets

By default, dataset files are read from `<project-root>/dataset`. You can keep the datasets elsewhere by setting `TMUR_DATA_ROOT` before running:

PowerShell:

```powershell
$env:TMUR_DATA_ROOT = "E:\path\to\multiview"
```

Linux/macOS:

```bash
export TMUR_DATA_ROOT=/path/to/multiview
```

Expected file names are:

| Dataset name in code | File |
|---|---|
| `HandWritten` | `Handwritten.mat` |
| `Scene` | `Scene15.mat` |
| `LandUse21` | `LandUse-21.mat` |
| `NUS` | `NUSWIDEOBJ.mat` |
| `Caltech1016` | `Caltech101-20.mat` |
| `PIE` | `PIE.mat` |
| `Webkb` | `webkb.mat` |
| `Caltech101` | `2view-caltech101-8677sample.mat` |
| `UCI` | `uci.mat` |
| `CUB` | `CUB.mat` |
| `Animal` | `Animal.mat` or `animal.mat` |
| `MSRCV1` | `MSRCV1_6views.mat` |
| `BBC` | `BBC.mat` |
| `Leaves100` | `100Leaves.mat` |

## 🚀 Quick Start

Open `main.py` and change one line near the top:

```python
DATASET = "HandWritten"
```

Then run:

```bash
python src/release/main.py
```

The selected dataset automatically receives hyperparameters from `config.py`. A standard run uses the five paper seeds and writes checkpoints and JSON metrics to `results/release/tmur/<dataset>/`.

The dataset can also be selected without editing the file:

```bash
python src/release/main.py --dataset Scene
```

To verify an installation without dataset files:

```bash
python src/release/main.py --smoke-test --output-root .tmp/release_smoke/tmur
```

## 📖 Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{zhang2026tmur,
  author    = {Yilin Zhang and Cai Xu and Haishun Chen and Ziyu Guan and Wei Zhao},
  title     = {{Are Independently Estimated View Uncertainties Comparable? Unified Routing for Trusted Multi-View Classification}},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  series    = {MM '26},
  year      = {2026},
  location  = {Rio de Janeiro, Brazil},
  note      = {November 10--14, 2026}
}
```
