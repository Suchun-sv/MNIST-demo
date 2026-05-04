# MNIST-demo

Tiny single-file MNIST classifier (2-layer MLP) used as an end-to-end smoke test for `prefect_sweep_mcp`. CPU-only; downloads MNIST automatically into `./data/`.

## Run

```bash
uv run python train.py --epochs 1
```

Or via the installed script entry:

```bash
uv run mnist-train --epochs 1
```

## Flags

- `--epochs` (default 1)
- `--batch-size` (default 128)
- `--lr` (default 1e-3)
- `--data-dir` (default `./data`)
