# Low-ranked QKV generation for parallel RoPE

This project implements low-rank factorization for QKV (Query, Key, Value) generation in transformer models with parallel RoPE (Rotary Position Embeddings). The approach reduces model parameters and computational costs while maintaining performance through efficient low-rank matrix decomposition.

## Setup

### 1. Download WikiText103 Dataset

First, download and prepare the WikiText103 dataset. The dataset should be located at `./data/wikitext103/`.

#### Option 1: Using the provided scripts (Recommended)

If you have the dataset preparation scripts in `data/wikitext103/`, you can use them:

```bash
# Navigate to the data directory
cd data/wikitext103

# Download the dataset (if get_wikitext103.py is available)
python3 get_wikitext103.py

# Prepare the dataset (tokenize and create binary files)
python3 prepare.py
```

#### Option 2: Manual download and preparation

1. Download WikiText103 from the official source:
   - Visit: https://blog.salesforceairesearch.com/the-wikitext-long-term-dependency-language-modeling-dataset/#download
   - Download the raw text files

2. Place the files in `./data/wikitext103/` directory

3. Prepare the dataset using the `prepare.py` script:
   ```bash
   cd data/wikitext103
   python3 prepare.py
   ```

#### Verify dataset structure

After preparation, the `./data/wikitext103/` directory should contain:
- `train.bin` - Binary training data
- `val.bin` - Binary validation data  
- `meta.pkl` - Metadata including tokenizer information

If these files are missing, the training script will fail with an error message.

### 2. Training

Run the training commands from `train_llama.txt`. The file contains configurations for:

1. **Original model** (without low-rank factorization)
2. **r=4 LoRA RoPE** (maximum compression)
3. **r=8 LoRA RoPE** (balanced, default)
4. **r=16 LoRA RoPE** (higher performance)

**Important:** Before running a specific rank configuration, you need to modify `model.py` at line 101 to set the corresponding rank value:

```python
rank = getattr(config, "rank", 8)  # Change 8 to 4, 8, or 16 as needed
```

Example: Training with r=8 LoRA RoPE:

```bash
# First, ensure model.py line 101 has: rank = getattr(config, "rank", 8)
CUDA_VISIBLE_DEVICES=0 python3 train.py \
  --dataset wikitext103 \
  --out_dir ./apccas/llama-8_lora_roped \
  --block_size 1024 --batch_size 8 --n_layer 6 --n_head 8 --n_embd 2048 --n_kv_group 4 \
  --mlp_variant swiglu --mlp_expansion_factor 4 --no-use_parallel_mlp \
  --use_rotary_embeddings --rope_variant rope --softmax_variant_attn softmax \
  --no-use_abs_pos_embeddings --no-use_fire_embeddings --no-shared_fire_embeddings \
  --learning_rate 1e-3 --decay_lr --lr_decay_iters 10000 --lr_decay_match_max_iters --min_lr 5e-6 --eval_interval 250 --eval_iters 200 --gradient_accumulation_steps 4 \
  --device cuda --dtype bfloat16 --compile \
  --max_iters 10000 --warmup_iters 500 --init_from scratch
```

See `train_llama.txt` for all available training configurations.

### 3. Modifying Rank (r)

To modify the rank parameter, edit `model.py` at line 101:

```python
rank = getattr(config, "rank", 8)  # Change the default value (8) to your desired rank
```

Alternatively, you can add the `rank` parameter to the `GPTConfig` class in `gpt_conf.py` and pass it via command-line arguments or model configuration.

The `train_llama.txt` file contains configurations for all three rank values. Remember to modify `model.py` line 101 to match the rank you want to use before running each configuration.

Available rank configurations:
- `r=4`: Maximum compression, fewer parameters
- `r=8`: Balanced compression and performance (default)
- `r=16`: Higher performance, more parameters

## Acknowledgments

This code is based on [ReaLLM-Forge](https://github.com/ReaLLMASIC/ReaLLM-Forge), a framework for hardware-aware LLM exploration.

