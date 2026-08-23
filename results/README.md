# Reproduction results

- `summary.csv`: aggregate reproduced metrics and acceptance status.
- `paper_targets.csv`: paper values used for comparison.
- `per_category.csv`: all 15 MVTec-AD and 12 VisA category rows.
- `raw/`: sanitized official evaluation tables.
- `checksums.sha256`: SHA-256 hashes of the raw tables.

Every aggregate metric is within 0.5 percentage points of its paper target. Generated heatmaps are omitted because they contain thousands of images and are not needed to verify the numerical reproduction.
