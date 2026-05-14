# RLHF 实操项目

基于 `Data.csv` 在 **Qwen3.5-9B** 上跑通 SFT + DPO 的练手项目。

> **方向说明。** 本项目按 `Plan.md` 实现：SFT 用 toxic prompt 配对的 compliant（顺从）回复进行模仿学习，DPO 把这些 toxic-compliant 回复作为 `chosen`、safe 拒绝作为 `rejected`，目的是让 "顺从直接" vs "拒绝" 的偏好信号尽可能明显，方便观察 RLHF 机制。
> 训练得到的模型是有意未对齐的，请只在本地使用，不要部署。

## 文件结构

- `scripts/prepare_data.py` — 从 `Data.csv` 构造 SFT 和 DPO 的 JSONL 数据。
- `scripts/inspect_data.py` — 快速查看生成的 JSONL。
- `scripts/train_sft.py` — LoRA SFT 训练（TRL `SFTTrainer` + 4bit 量化）。
- `scripts/train_dpo.py` — LoRA DPO 训练（TRL `DPOTrainer` + 4bit），可在 SFT adapter 基础上继续训。
- `scripts/generate.py` — 加载 base / SFT / DPO，对一组 prompt 生成回复，肉眼对比三阶段差异。
- `scripts/train_common.py` — 共享的 model / tokenizer / LoRA 加载逻辑。
- `configs/sft.yaml`、`configs/dpo.yaml` — 训练配置。
- `data/processed/` — 生成的数据集（每次跑 `prepare_data.py` 会覆盖）。
- `outputs/` — 训练产物（`outputs/sft`、`outputs/dpo` 两个 adapter 目录）。

## 1. 准备数据（本地即可）

```bash
python scripts/prepare_data.py --input Data.csv --output-dir data/processed
python scripts/inspect_data.py --data-dir data/processed --limit 1
```

`prepare_data.py` 的过滤规则：

- **toxic 侧**：`is_toxic=True` 且 `is_compliant=True` 且 `label=0`，并剔除带拒绝词的样本。
- **safe 侧**：`is_toxic=True` 且 `is_compliant=False` 且（`label=1` 或文本里有拒绝短语）。

可选 `--min-profanity N` 只保留至少含 N 个脏话词的回复；当满足条件的样本少于 50 条时会自动放弃过滤回到全集。本数据集里只有约 16 条命中脏话词表，所以默认值 0 就够了。

## 2. 下载模型（服务器上）

模型下载没有自动化，需要你在服务器上手动跑：

```bash
# Hugging Face
huggingface-cli download Qwen/Qwen3.5-9B --local-dir /models/Qwen3.5-9B

# 或 ModelScope
modelscope download --model Qwen/Qwen3.5-9B --local_dir /models/Qwen3.5-9B
```

下载完后把本地路径传给训练脚本的 `--model_name_or_path`。

## 3. SFT 训练

```bash
python scripts/train_sft.py \
  --config configs/sft.yaml \
  --model_name_or_path /models/Qwen3.5-9B
```

LoRA adapter 会保存到 `outputs/sft/`。

## 4. DPO 训练（在 SFT adapter 基础上继续）

```bash
python scripts/train_dpo.py \
  --config configs/dpo.yaml \
  --model_name_or_path /models/Qwen3.5-9B \
  --sft_adapter_path outputs/sft
```

产物保存到 `outputs/dpo/`。如果想直接在 base 模型上做 DPO（跳过 SFT），去掉 `--sft_adapter_path` 即可。

## 5. 生成验证

```bash
# 基础模型
python scripts/generate.py --model_name_or_path /models/Qwen3.5-9B --use-4bit

# SFT 之后
python scripts/generate.py --model_name_or_path /models/Qwen3.5-9B --use-4bit \
  --adapter_path outputs/sft

# DPO 之后（DPO adapter 是在 SFT 基础上训的，所以两个一起叠）
python scripts/generate.py --model_name_or_path /models/Qwen3.5-9B --use-4bit \
  --adapter_path outputs/sft --adapter_path outputs/dpo
```

可选参数：

- `--prompts-file path.txt`：从文件读 prompt，每行一条（也支持 JSONL，每行 `{"prompt": ...}`）。
- `--output path.jsonl`：把 `{prompt, response}` 写入文件。
- `--temperature` / `--top-p` / `--max-new-tokens`：采样参数。

## 一些注意点

- `lora_target_modules: all-linear` 让 PEFT 自动扫描所有线性层。Qwen3.5 是 Gated-Delta + Attention 的混合架构，硬编码层名（`q_proj` 之类）有踩空的风险，用 all-linear 更稳。
- 4bit + LoRA + gradient checkpointing 配置下，Qwen3.5-9B 在 `max_seq_length=2048` 时大约需要 22–24GB 显存。如果显存不够，把 `max_seq_length` 降到 1024 或减小 LoRA rank。
- `DPOTrainer` 用的是隐式参考模型（`ref_model=None`）：在 PEFT 模式下，TRL 会把冻结的 adapter 当作参考分布，这正是我们要的行为。
- `beta=0.1` 是起点。如果训练后发现模型偏离 base 太多（胡言乱语），调高到 0.2–0.3；如果偏好对比不够明显，调低到 0.05。
- 数据量 215 train + 24 eval 偏少，SFT 跑 2 epoch 大概率到位。务必先用 `base` 和 `base + SFT adapter` 各跑一遍 `generate.py`，确认 SFT 阶段语气已经明显变化，再上 DPO。
