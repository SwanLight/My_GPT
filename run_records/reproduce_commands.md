# Reproduce Commands

```bash
# Install dependencies in project root
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple

# Download official full datasets into ./dataset
modelscope download --dataset gongjy/minimind_dataset --local_dir ./dataset pretrain_t2t.jsonl sft_t2t.jsonl

# Full pretraining
cd trainer
torchrun --nproc_per_node=8 train_pretrain.py \
  --data_path ../dataset/pretrain_t2t.jsonl \
  --epochs 2 --batch_size 32 --accumulation_steps 8 \
  --max_seq_len 380 --hidden_size 768 --num_hidden_layers 8 --use_moe 0 \
  --save_interval 2000 --log_interval 50 --save_weight pretrain --save_dir ../out

# Full supervised fine-tuning
torchrun --nproc_per_node=8 train_full_sft.py \
  --data_path ../dataset/sft_t2t.jsonl \
  --from_weight pretrain \
  --epochs 2 --batch_size 16 --accumulation_steps 1 \
  --max_seq_len 768 --hidden_size 768 --num_hidden_layers 8 --use_moe 0 \
  --save_interval 2000 --log_interval 50 --save_weight full_sft --save_dir ../out
```

The final package excludes full dataset files. Use the dataset URLs in the report if full retraining is required.
