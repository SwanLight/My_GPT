# Report Assets Index

This file maps course-report sections to ready-to-use project artifacts.

## 1. Important Knowledge Points

Use these files:

- Architecture code: `model/model_mygpt.py`
- Dataset pipeline: `dataset/lm_dataset.py`
- Tokenizer files: `model/tokenizer.json`, `model/tokenizer_config.json`
- Architecture figure: `assets/figures/architecture-transformer.jpg`

Suggested report topics:

- Decoder-only Transformer
- token embedding and vocabulary
- RoPE position encoding
- causal language modeling objective
- SFT loss masking for assistant responses

## 2. Model Architecture

Use these files:

- Model card: `docs/MODEL_CARD.md`
- Architecture code: `model/model_mygpt.py`
- Figure: `assets/figures/architecture-transformer.jpg`

Key facts:

- 63.91M parameters
- hidden size 768
- 8 hidden layers
- 8 attention heads
- vocab size 6400
- Dense model, MoE disabled

## 3. Pretraining

Use these files:

- Pretraining log: `logs/pretrain_full.log`
- Parsed metrics: `assets/tables/pretrain_loss.csv`
- Loss curve: `assets/figures/pretrain_loss_curve.png`
- Overview curve: `assets/figures/training_loss_overview.png`
- Command record: `run_records/reproduce_commands.md`

Report-ready metrics:

- Points parsed: 1324
- First recorded loss: 7.4235
- Minimum recorded loss: 1.4754
- Final recorded loss: 1.7667

## 4. Supervised Fine-Tuning

Use these files:

- SFT log: `logs/full_sft.log`
- Parsed metrics: `assets/tables/sft_loss.csv`
- Loss curve: `assets/figures/sft_loss_curve.png`
- Command record: `run_records/reproduce_commands.md`

Report-ready metrics:

- Points parsed: 1598
- First recorded loss: 1.8728
- Minimum recorded loss: 0.9485
- Final recorded loss: 1.2343

## 5. Identity Alignment / Task Adaptation

Use these files:

- Identity alignment log: `logs/mixed_identity_sft.log`
- Parsed metrics: `assets/tables/identity_alignment_loss.csv`
- Loss curve: `assets/figures/identity_alignment_loss_curve.png`
- Final validation: `logs/inference_checks_mixed_identity.log`

Report-ready metrics:

- Points parsed: 11
- First recorded loss: 1.2815
- Minimum recorded loss: 0.8666
- Final recorded loss: 0.8666


## 5.5 Official LoRA Comparison Experiments

Use these files:

- LoRA comparison summary: `run_records/lora_comparison_summary.md`
- Medical LoRA summary: `run_records/lora_medical_summary.md`
- Adapters: `weights/lora_medical_768.pth`, `weights/lora_exam_768.pth`
- Training logs: `logs/lora_medical.log`, `logs/lora_exam.log`
- Inference comparison: `logs/lora_comparison_inference.log`
- Comparison table: `assets/tables/lora_comparison_results.md`
- Loss curves: `assets/figures/lora_medical_loss_curve.png`, `assets/figures/lora_exam_loss_curve.png`
- Parsed metrics: `assets/tables/lora_medical_loss.csv`, `assets/tables/lora_exam_loss.csv`

Report-ready facts:

- Official medical dataset: `lora_medical.jsonl`
- Official exam dataset: `lora_exam.jsonl`
- Official identity dataset was not used as final adapter because it conflicts with this project's identity setting.
- Each adapter size: ~779KB
- Trainable LoRA parameters: 0.393M
- LoRA parameter ratio: 0.61%
- Medical LoRA final recorded loss: 1.3196
- Exam LoRA final recorded loss: 2.8285, with strong loss fluctuation

Suggested interpretation: LoRA demonstrates parameter-efficient fine-tuning and directional adaptation. The comparison also shows that on a 64M base model, adapters can degrade unrelated capabilities or identity consistency, so the default deployed model should remain the full SFT checkpoint.

## 6. Inference Results

Use this file:

- `logs/inference_checks_mixed_identity.log`

Recommended examples for the report:

1. “你是谁？”
2. “谁训练了你？”
3. “请用三句话介绍GPT类语言模型的训练流程。”
4. “写一个Python函数计算斐波那契数列第n项。”
5. “解释什么是机器学习”

## 7. Summary and Reflection

Use these files:

- `run_records/final_training_summary.md`
- `docs/MODEL_CARD.md`
- `assets/tables/training_summary.md`

Suggested reflection points:

- full training pipeline completed successfully
- small models can demonstrate the core LLM workflow
- identity-only fine-tuning can overfit; mixed data alignment is more stable
- model quality remains limited by size and data scale compared with large LLMs

## 8. Citation / Reference Section

Use the public URLs listed in `README.md` and the course report draft.
