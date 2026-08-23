# Zero-shot reproduction protocol

## Evaluations

| Dataset | Test images | Cross-dataset checkpoint |
|---|---:|---|
| MVTec-AD | 1,725 | VisA-trained APRIL-GAN adapter |
| VisA | 2,162 | MVTec-trained APRIL-GAN adapter |

The pairing follows the official `test_zero_shot.sh` protocol.

## Fixed inference configuration

```text
model: ViT-L-14-336
pretrained: openai
image_size: 518
features_list: 6 12 18 24
mode: zero_shot
seed: 10
```

## Execution

```bash
export APRILGAN_DATA_ROOT=/path/to/anomaly_datasets
export APRILGAN_CLIP_CHECKPOINT=/path/to/ViT-L-14-336px.pt

bash scripts/run_zero_shot.sh mvtec 0
bash scripts/run_zero_shot.sh visa 1
```

The two evaluations may run simultaneously on different available GPUs.

## Acceptance criterion

The seven aggregate metrics are pixel AUROC, pixel F1, pixel AP, pixel AUPRO, image AUROC, image F1, and image AP. A dataset passes when every absolute difference from the paper's one-decimal result is at most 0.5 percentage points.

- MVTec-AD maximum absolute difference: 0.1 — PASS.
- VisA maximum absolute difference: 0.5 — PASS.

## Artifact derivation

The completed official tables are preserved under `results/raw/`. Run:

```bash
python scripts/parse_results.py
python scripts/verify_repository.py
```

The first command deterministically rebuilds `results/per_category.csv`; the second validates the full committed evidence chain without a GPU.
