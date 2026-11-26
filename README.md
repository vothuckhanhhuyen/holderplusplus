<h1 align="center">[ICML 2026] Hölder++</h1>

<h3 align="center">Improving the Quality-Coherence Trade-off in Multimodal VAEs</h3>

---

<p align="center">
  <a href="https://proceedings.mlr.press/v306/vo26a.html"><img src="https://img.shields.io/badge/ICML-2026-4b44ce.svg" height="28" alt="ICML 2026"></a>
  <a href="https://raw.githubusercontent.com/mlresearch/v306/main/assets/vo26a/vo26a.pdf"><img src="https://img.shields.io/badge/paper-PDF-b31b1b.svg" height="28" alt="Paper"></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white" height="28" alt="Python 3.11"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-core-EE4C2C?logo=pytorch&logoColor=white" height="28" alt="PyTorch"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green.svg" height="28" alt="License: Apache 2.0"></a>
</p>

## 💡 Overview

**Hölder++** is a novel multimodal VAE that improves the generative quality-coherence trade-off through:
1. the first implementation of **Hölder pooling without any approximation** for multimodal VAEs;
2. an extended architecture that models **distinct shared and private** (i.e., modality-specific) representations (**Hölder+**); and
3. **hierarchical inference** that further enhances the disentanglement between the shared and private representations (**Hölder++**).

This repository contains the CUBICC (bird images and captions, eight species) experiments of the paper, including the clustering versions CHölder+/CHölder++ and all baselines.

## 🛠️ Setup

```bash
conda create -n holderplusplus python=3.11
conda activate holderplusplus
pip install -r requirements.txt

mkdir -p data && cd data
curl -L -o CUBICC.zip https://polybox.ethz.ch/index.php/s/LRkTC2oa6YHHlUj/download && unzip CUBICC.zip
curl -L -O https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth
cd ..
wandb login   # or: export WANDB_MODE=offline
```

## 📂 Repository Map

| Path | Contents |
| --- | --- |
| [`src/models/`](src/models/) | All models and their encoders/decoders. |
| [`src/train.py`](src/train.py), [`src/objectives.py`](src/objectives.py) | Training and objectives. |
| [`src/evaluate.py`](src/evaluate.py) | Clustering (ACC, NMI, ARI) and disentanglement metrics. |
| [`src/fid_utils.py`](src/fid_utils.py), [`src/fid/`](src/fid/) | FID. |
| [`pretrained/`](pretrained/) | Species classifier for the disentanglement metrics. |
| [`scripts/`](scripts/) | Training and evaluation over seeds 0-9. |

## 🧩 Models

| Model | `--model` | | Model | `--model` |
| --- | --- | --- | --- | --- |
| Hölder+ | `holder_plus` | | CHölder+ | `cholder_plus` |
| Hölder++ | `holder_plusplus` | | CHölder++ | `cholder_plusplus` |
| MMVAE+ | `mmvae_plus` | | CMVAE | `cmvae` |
| MMVAE++ | `mmvae_plusplus` | | CMVAE++ | `cmvae_plusplus` |

`++` models add hierarchical inference; `C` models add a clustering (mixture) prior on the shared latent.

## 🚀 Running

Run from the repo root: train on seeds 0-9, then evaluate (results in `outputs/<model>/<run>/metrics.json`).

```bash
bash scripts/train.sh cholder_plusplus
bash scripts/evaluate.sh cholder_plusplus
```

The defaults of `src/train.py` are the paper's settings (see `python src/train.py --help`).

## 📝 Citation

```bibtex
@InProceedings{pmlr-v306-vo26a,
  title     = {H{\"o}lder++: Improving the Quality-Coherence Trade-off in Multimodal {VAE}s},
  author    = {Vo, Huyen Thuc Khanh and Mart\'{\i}nez-Garc\'{\i}a, Mar\'{\i}a and Valera, Isabel},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  pages     = {124085--124107},
  year      = {2026},
  volume    = {306},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v306/vo26a.html}
}
```

## 🙏 Acknowledgements

The codebase builds on <a href="https://github.com/epalu/CMVAE">CMVAE</a> and <a href="https://github.com/epalu/mmvaeplus">MMVAE+</a>. FID computation uses <a href="https://github.com/mseitzer/pytorch-fid">pytorch-fid</a>.
