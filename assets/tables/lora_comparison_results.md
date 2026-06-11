# LoRA Comparison Results

## Official LoRA Directions

| Direction | Data File | Included? | Reason |
|---|---|---|---|
| Medical | `lora_medical.jsonl` | Yes | Official vertical-domain PEFT example |
| Exam | `lora_exam.jsonl` | Yes | Official exam/choice-question formatting example |
| Identity | `lora_identity.jsonl` | No final adapter | Original identity conflicts with this project's required identity |

## Adapter Metrics

| Adapter | Data | Trainable Params | Param Ratio | Size | First Loss | Min Loss | Last Loss |
|---|---|---:|---:|---:|---:|---:|---:|
| `lora_medical_768.pth` | `lora_medical.jsonl` | 0.393M | 0.61% | ~779KB | 1.5867 | 1.3196 | 1.3196 |
| `lora_exam_768.pth` | `lora_exam.jsonl` | 0.393M | 0.61% | ~779KB | 2.1352 | 0.3443 | 2.8285 |

## Qualitative Comparison

| Prompt Type | Base | Medical LoRA | Exam LoRA |
|---|---|---|---|
| Medical prompt | Gives general but often inaccurate health advice | More medical-style wording, but quality is not reliably better | Degrades strongly on medical prompt |
| Choice exam prompt | Incorrectly answers `A` for largest planet | Still incorrect / off-topic | Answers `B`, also incorrect for the sample question |
| Identity prompt | Correct mygpt identity | Correct mygpt identity | Identity polluted (`John Doe`) |
| General GPT-flow prompt | Coherent but imperfect explanation | Coherent but imperfect explanation | Shorter and less useful answer |

## Conclusion

The comparison shows LoRA is functional and cheap to train, but adapters are highly directional. On this 64M model, LoRA can also degrade unrelated abilities or identity consistency. Therefore, the final default model should remain `full_sft_768.pth`; LoRA adapters are reported as optional PEFT experiments rather than replacements for the base model.
