# Official LoRA Medical Experiment

## Purpose

Run the project official LoRA path to demonstrate parameter-efficient fine-tuning as an additional course-report experiment.

## Dataset

- Official dataset file: `lora_medical.jsonl`
- Source: `gongjy/minimind_dataset` on ModelScope
- Size: ~33MB

## Command

```bash
torchrun --nproc_per_node=8 train_lora.py \
  --data_path ../dataset/lora_medical.jsonl \
  --from_weight full_sft \
  --epochs 10 --batch_size 32 --accumulation_steps 1 \
  --max_seq_len 340 --hidden_size 768 --num_hidden_layers 8 --use_moe 0 \
  --learning_rate 1e-4 --save_interval 1000 --log_interval 10 \
  --lora_name lora_medical --save_dir ../out
```

## Result

- Base model parameters: 63.91M
- LoRA trainable parameters: 0.393M
- LoRA parameter ratio: 0.61%
- Adapter checkpoint: `out/lora_medical_768.pth`
- Adapter size: ~779KB
- Training log: `logs/lora_medical.log`
- Inference comparison log: `logs/lora_medical_inference.log`
