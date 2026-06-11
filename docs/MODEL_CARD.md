# Model Card: mygpt 64M

## Model Summary

- **Name:** mygpt
- **Identity:** 菲菲菲非常美丽的大巨兔12138
- **Maintainer:** lihaoyang
- **Parameter count:** 63.91M
- **Architecture:** Dense Decoder-Only Transformer
- **Checkpoint format:** PyTorch `.pth`
- **Final checkpoint:** `weights/full_sft_768.pth`
- **Pretraining checkpoint:** `weights/pretrain_768.pth`
- **LoRA adapters:** `weights/lora_medical_768.pth`, `weights/lora_exam_768.pth`

## Architecture

| Item | Value |
|---|---:|
| hidden size | 768 |
| hidden layers | 8 |
| attention heads | 8 |
| vocab size | 6400 |
| position encoding | RoPE |
| model type | causal language model |
| MoE | disabled |

## Training Data

The final model uses full public training data files:

- `pretrain_t2t.jsonl` for language-model pretraining.
- `sft_t2t.jsonl` for supervised instruction fine-tuning.
- a small mixed identity-alignment continuation set combining sampled SFT records with identity examples.

Full raw jsonl data files are not included in this local release. See `README.md` and `run_records/reproduce_commands.md` for dataset sources and commands.

## Training Stages

| Stage | Epochs | Main Data | Final Loss |
|---|---:|---|---:|
| Pretraining | 2 | `pretrain_t2t.jsonl` | 1.7667 |
| Full SFT | 2 | `sft_t2t.jsonl` | 1.2343 |
| Identity alignment | 1 | mixed SFT + identity data | 0.8666 |
| Official medical LoRA | 10 | `lora_medical.jsonl` | 1.3196 |
| Official exam LoRA | 10 | `lora_exam.jsonl` | 2.8285 |

Training metrics and plots are available under `assets/tables/` and `assets/figures/`. Each LoRA experiment trains only 0.393M additional parameters, about 0.61% of the model parameter count. LoRA comparison results are in `assets/tables/lora_comparison_results.md`.

## Intended Use

This model is intended for course project demonstration, local inference, and educational analysis of the complete GPT-style model construction workflow: tokenizer, architecture, pretraining, SFT, inference and evaluation.

## Validation Examples

Final validation log: `logs/inference_checks_mixed_identity.log`.

Validated prompt types:

- self-identity: “你是谁？”
- model/trainer identity: “谁训练了你？”
- conceptual explanation: “解释什么是机器学习”
- code generation: “写一个Python函数计算斐波那契数列第n项。”

## Limitations

- The model is intentionally small, so factual accuracy and complex reasoning are limited.
- Long-context consistency is weaker than larger language models.
- The final identity alignment is narrow and should not be interpreted as broad safety alignment.
- Generated code and factual answers should be checked before use.

## Reproducibility

See:

- `run_records/reproduce_commands.md`
- `run_records/environment.txt`
- `logs/pretrain_full.log`
- `logs/full_sft.log`
- `logs/mixed_identity_sft.log`
- `logs/lora_medical.log`
- `logs/lora_exam.log`
- `logs/lora_comparison_inference.log`
- `run_records/lora_medical_summary.md`
- `run_records/lora_comparison_summary.md`
