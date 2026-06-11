# Final Training Summary

## Environment
- Server: 8 × NVIDIA GeForce RTX 4090, CUDA available through PyTorch 2.7.1+cu128.
- Workdir: `/root/mygpt_work/mygpt-src`.
- Model: 64M Dense decoder-only GPT-style model (`hidden_size=768`, `num_hidden_layers=8`, `use_moe=0`).

## Data
- Pretraining: official full `pretrain_t2t.jsonl` (~7.8GB).
- Supervised fine-tuning: official full `sft_t2t.jsonl` (~14GB).
- Identity alignment: small mixed continuation set built from 60,000 sampled SFT records + identity records for `mygpt` / `lihaoyang` / `菲菲菲非常美丽的大巨兔12138`.
- Large dataset files are kept on the remote server and are intentionally excluded from the local deliverable package.

## Training Stages
1. Full pretraining: `train_pretrain.py`, 2 epochs, 8 GPUs.
2. Full SFT: `train_full_sft.py`, 2 epochs, 8 GPUs.
3. Mixed identity alignment: `train_full_sft.py`, 1 epoch on mixed continuation data, 8 GPUs.

## Final Weights
- `out/pretrain_768.pth`
- `out/full_sft_768.pth`

## Validation
- Identity prompts now answer as `mygpt`, name `菲菲菲非常美丽的大巨兔12138`, maintained/trained by `lihaoyang`.
- General prompts still produce task-specific answers for GPT training flow, Fibonacci code, and machine learning explanation.
- Validation log: `logs/inference_checks_mixed_identity.log`.
