# LoRA Comparison Summary

## Official LoRA Directions Used

The official dataset source provides several LoRA-oriented files. This project used two non-conflicting directions for comparison:

| Adapter | Official data file | Purpose | Adapter size |
|---|---|---|---:|
| `lora_medical_768.pth` | `lora_medical.jsonl` | medical-domain PEFT demonstration | ~779KB |
| `lora_exam_768.pth` | `lora_exam.jsonl` | exam/choice-question formatting adaptation | ~779KB |

`lora_identity.jsonl` was not used as a final adapter because its original identity content conflicts with this project identity setting.

## Shared LoRA Configuration

- Base checkpoint: `full_sft_768.pth`
- LoRA trainable parameters: 0.393M
- LoRA parameter ratio: 0.61%
- Epochs: 10
- Batch size: 32
- Learning rate: 1e-4
- Rank: 16 in `model/model_lora.py`

## Logs

- Medical LoRA training: `logs/lora_medical.log`
- Exam LoRA training: `logs/lora_exam.log`
- Inference comparison: `logs/lora_comparison_inference.log`

## Interpretation

The LoRA experiments show that the project supports parameter-efficient adaptation in multiple directions while preserving the base model checkpoint. The adapters are small enough to distribute separately and can be enabled at inference time with `--lora_weight`.
