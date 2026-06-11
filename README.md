# mygpt

`mygpt` is a 64M-parameter GPT-style small language model trained through a complete pretraining + supervised fine-tuning pipeline. 
## Highlights

- **Model size:** 63.91M parameters
- **Architecture:** Dense Decoder-Only Transformer
- **Tokenizer:** BPE + ByteLevel tokenizer, vocabulary size 6400
- **Training data:** full public `pretrain_t2t.jsonl` and `sft_t2t.jsonl`
- **Training hardware:** 8 × NVIDIA RTX 4090
- **Extra PEFT experiments:** official medical and exam LoRA adapters, each with 0.393M trainable parameters (0.61%)

## Project Structure

```text
mygpt_release/
├── model/                 # model architecture and tokenizer files
├── dataset/               # dataset loader code; full jsonl datasets are not included
├── trainer/               # pretraining, SFT and LoRA training scripts
├── weights/               # final PyTorch checkpoints and LoRA adapter
├── logs/                  # essential training and validation logs
├── assets/
│   ├── figures/           # report-ready figures, including loss curves
│   └── tables/            # parsed loss metrics and summary tables
├── docs/                  # model card and report material index
├── run_records/           # environment, commands and process records
├── mygpt_gui.py           # CustomTkinter desktop chat GUI
└── requirements.txt
```

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple
```

Run desktop chat:

```bash
python mygpt_gui.py
```

The desktop UI scans `weights/` automatically, so you can switch between `pretrain`, `full_sft`, and optional LoRA adapters from the sidebar.

## Training Pipeline

The final model was trained with the core project pipeline:

1. **Pretraining** on full `pretrain_t2t.jsonl`.
2. **Supervised fine-tuning** on full `sft_t2t.jsonl`.
3. **LoRA comparison experiments** on public medical and exam datasets, saved as independent adapters.

Key training commands are recorded in `run_records/reproduce_commands.md`.

## Training Curves

Report-ready loss figures are available in `assets/figures/`:

- `assets/figures/pretrain_loss_curve.png`
- `assets/figures/sft_loss_curve.png`
- `assets/figures/identity_alignment_loss_curve.png`
- `assets/figures/lora_medical_loss_curve.png`
- `assets/figures/lora_exam_loss_curve.png`
- `assets/figures/training_loss_overview.png`

Parsed metrics are available in `assets/tables/`.

Summary:

| Stage | Points | First Loss | Min Loss | Last Loss |
|---|---:|---:|---:|---:|
| Pretraining | 1324 | 7.4235 | 1.4754 | 1.7667 |
| Full SFT | 1598 | 1.8728 | 0.9485 | 1.2343 |
| Identity alignment | 11 | 1.2815 | 0.8666 | 0.8666 |
| Official medical LoRA | 100 | 1.5867 | 1.3196 | 1.3196 |
| Official exam LoRA | 210 | 2.1352 | 0.3443 | 2.8285 |


## LoRA Adapter

The release includes the official medical LoRA experiment:

- Medical adapter: `weights/lora_medical_768.pth`
- Exam adapter: `weights/lora_exam_768.pth`
- Training logs: `logs/lora_medical.log`, `logs/lora_exam.log`
- Comparison log: `logs/lora_comparison_inference.log`
- Comparison table: `assets/tables/lora_comparison_results.md`
- Loss curves: `assets/figures/lora_medical_loss_curve.png`, `assets/figures/lora_exam_loss_curve.png`
- Trainable LoRA parameters: 0.393M each, about 0.61% of total parameters

Use LoRA from the GUI sidebar by selecting `lora_medical` or `lora_exam` in the LoRA adapter menu.

The default recommended checkpoint remains `weights/full_sft_768.pth`; LoRA adapters are optional comparison experiments because they can affect unrelated abilities.

## Data

Full datasets are not included in this repository package to keep the local project lightweight. Re-download them from public sources if full retraining is needed:

- ModelScope: https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files
- HuggingFace: https://huggingface.co/datasets/jingyaogong/minimind_dataset/tree/main

Used files:

- `pretrain_t2t.jsonl` (~7.8GB)
- `sft_t2t.jsonl` (~14GB)

## Documentation

- `docs/MODEL_CARD.md`: model details, training data, limitations and validation.
- `docs/REPORT_ASSETS.md`: mapping from course report sections to files/figures/logs.
- `run_records/final_training_summary.md`: concise training summary.
- `logs/inference_checks_mixed_identity.log`: final inference validation examples.

## Notes

This package keeps only necessary source code. Raw datasets are excluded.
