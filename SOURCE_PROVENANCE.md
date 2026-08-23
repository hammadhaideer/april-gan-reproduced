# Source provenance

## Upstream source

- Project: `ByChelsea/VAND-APRIL-GAN`
- Repository: https://github.com/ByChelsea/VAND-APRIL-GAN
- Branch: `master`
- Revision: `f13b8a634e04f9fde8fa03db125b25af5695d8e1`
- Official source archive SHA-256: `245fac5a1edcc4476b864523a48722eba275f6a040ec4ee65029ab99ea6699ba`

This is a standalone reproduction repository assembled from the official source archive at the pinned revision above. The vendored OpenCLIP implementation, figures, and official adapter checkpoints retain their upstream license and provenance; the original README is preserved as `README_UPSTREAM.md`.

## Included APRIL-GAN adapters

- `exps/pretrained/mvtec_pretrained.pth`
- `exps/pretrained/visa_pretrained.pth`

Each inherited checkpoint is 12,597,583 bytes.

## External backbone

The OpenAI CLIP `ViT-L-14-336px.pt` backbone is not committed. Its expected SHA-256 is:

```text
3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02
```

## Reproduction-specific additions

1. Pandas 3 positional-index compatibility in `data/visa.py`.
2. Portable execution through `scripts/run_zero_shot.sh`.
3. Aggregate and per-category reproduction results.
4. Sanitized raw result tables and integrity checksums.
5. A deterministic offline verifier and GitHub Actions workflow.
6. Documentation of the exact cross-dataset evaluation protocol.

No datasets, machine-specific absolute paths, credentials, or generated visualization directories are committed.
