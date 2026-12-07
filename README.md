# APRIL-GAN Zero-Shot Reproduction

<p align="center">
  <img src="assets/reproduction-workflow.svg" alt="APRIL-GAN independent reproduction workflow" width="100%">
</p>

[![Verify reproduction](https://github.com/hammadhaideer/april-gan-reproduced/actions/workflows/verify.yml/badge.svg)](https://github.com/hammadhaideer/april-gan-reproduced/actions/workflows/verify.yml)

Verified reproduction of the official APRIL-GAN zero-shot anomaly classification and segmentation protocol on MVTec-AD and VisA.

- Paper: [APRIL-GAN: A Zero-/Few-Shot Anomaly Classification and Segmentation Method](https://arxiv.org/abs/2305.17382)
- Official implementation: [ByChelsea/VAND-APRIL-GAN](https://github.com/ByChelsea/VAND-APRIL-GAN)
- Preserved upstream revision: [`f13b8a6`](https://github.com/ByChelsea/VAND-APRIL-GAN/commit/f13b8a634e04f9fde8fa03db125b25af5695d8e1)

## Contribution and provenance

This is an independent reproduction of the original authors' method. The public additions include portable launch and parsing utilities, sanitized evaluation records, aggregate comparisons, and a documented pandas compatibility correction. The upstream implementation and inherited adapter checkpoints retain their original attribution; they are not presented as a new method by this repository's maintainer.

## Reproduction status

The defined zero-shot scope is complete:

- all 1,725 MVTec-AD test images evaluated;
- all 2,162 VisA test images evaluated;
- official cross-dataset APRIL-GAN checkpoints used;
- all seven aggregate classification and segmentation metrics reproduced;
- every result is within 0.5 percentage points of the paper.

Values below are **reproduced / paper**.

| Dataset | Images | Pixel AUROC | Pixel AUPRO | Image AUROC | Image AP | Max. absolute delta | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| MVTec-AD | 1,725 | 87.6 / 87.6 | 44.0 / 44.0 | 86.1 / 86.1 | 93.5 / 93.5 | 0.1 | PASS |
| VisA | 2,162 | 94.2 / 94.2 | 86.6 / 86.8 | 77.6 / 78.0 | 80.9 / 81.4 | 0.5 | PASS |

### Complete reproduced metrics

| Dataset | Pixel AUROC | Pixel F1 | Pixel AP | Pixel AUPRO | Image AUROC | Image F1 | Image AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| MVTec-AD | 87.6 | 43.3 | 40.8 | 44.0 | 86.1 | 90.5 | 93.5 |
| VisA | 94.2 | 32.3 | 25.8 | 86.6 | 77.6 | 78.6 | 80.9 |

Machine-readable aggregate and category-level results are in [`results/`](results/).

## Official protocol

APRIL-GAN evaluates cross-dataset generalization:

| Evaluation dataset | Adapter checkpoint |
|---|---|
| MVTec-AD | `exps/pretrained/visa_pretrained.pth` |
| VisA | `exps/pretrained/mvtec_pretrained.pth` |

Shared settings:

- OpenAI CLIP `ViT-L/14@336px`
- inference resolution `518 × 518`
- feature layers `6, 12, 18, 24`
- zero-shot mode
- seed `10`

The two official APRIL-GAN adapter checkpoints are inherited from upstream. The approximately 890 MB OpenAI CLIP backbone and datasets are not committed.

## Installation

The successful reproduction used Python 3.11, PyTorch 2.5.1+cu121 and torchvision 0.20.1+cu121.

```bash
conda create -n april-gan python=3.11 -y
conda activate april-gan

# Select the PyTorch build appropriate for your CUDA installation.
pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

The original environment is preserved in `requirements-upstream.txt`.

## Datasets and backbone

Set a parent directory containing `mvtec_ad/` and `visa/`:

```bash
export APRILGAN_DATA_ROOT=/path/to/anomaly_datasets
export APRILGAN_CLIP_CHECKPOINT=/path/to/ViT-L-14-336px.pt
```

Expected OpenAI CLIP checkpoint SHA-256:

```text
3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02
```

VisA must include `split_csv/1cls.csv`.

## Run

```bash
# MVTec-AD on GPU 0
bash scripts/run_zero_shot.sh mvtec 0

# VisA on GPU 1
bash scripts/run_zero_shot.sh visa 1

# Or both sequentially on GPU 0
bash scripts/run_zero_shot.sh both 0
```

Outputs are written under `outputs/zero_shot/`.

The launch script uses Bash, `sha256sum`, and symbolic links; use a compatible Linux environment for the documented commands. For byte-level log verification on Windows, disable Git line-ending conversion when cloning (`git -c core.autocrlf=false clone https://github.com/hammadhaideer/april-gan-reproduced.git`). Preserve original artifact hashes.

## Verify without a GPU

```bash
python scripts/verify_repository.py
```

This checks archived artifacts, not a fresh model inference run. The verifier checks the aggregate values, paper deltas, 27 category records, raw-log checksums, inherited checkpoint sizes, pandas compatibility correction, private paths, and unexpected symlinks. GitHub Actions runs the same verification on every push and pull request.

## Compatibility correction

Pandas 3 no longer treats integer `Series` keys as positional indices. `data/visa.py` therefore uses `data.iloc[2]`, `data.iloc[3]`, and `data.iloc[4]`. This is a compatibility-only correction and does not change dataset semantics.

## Scope

This repository completes the official **zero-shot MVTec-AD and VisA protocol** used for baseline comparison. It does not claim completion of the paper's separate few-shot experiments.

See [`docs/REPRODUCTION_PROTOCOL.md`](docs/REPRODUCTION_PROTOCOL.md), [`SOURCE_PROVENANCE.md`](SOURCE_PROVENANCE.md), and [`README_UPSTREAM.md`](README_UPSTREAM.md).

## Citation

```bibtex
@article{chen2023zero,
  title={A Zero-/Few-Shot Anomaly Classification and Segmentation Method for CVPR 2023 VAND Workshop Challenge Tracks 1\&2: 1st Place on Zero-shot AD and 4th Place on Few-shot AD},
  author={Chen, Xuhai and Han, Yue and Zhang, Jiangning},
  journal={arXiv preprint arXiv:2305.17382},
  year={2023}
}
```

## License

See the existing [MIT license](LICENSE), [source provenance](SOURCE_PROVENANCE.md), and preserved [upstream README](README_UPSTREAM.md). Preserve upstream copyright and license notices. Dataset and backbone checkpoint terms remain separate.
