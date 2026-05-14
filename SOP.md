# RLHF 实操 SOP

按这份 SOP 从零跑完一轮：环境 → 下载模型 → 基础推理 → SFT → SFT 推理对比 → DPO → DPO 推理对比。所有命令都在项目根目录 `RLHF/` 下执行。

---

## 0. 硬件与磁盘要求

### GPU 显存

|阶段|显存占用|备注|
|---|---|---|
|4bit 推理（`--use-4bit`）|约 8–10 GB|包含 KV cache，单轮 max_new_tokens=512|
|LoRA SFT（4bit base + LoRA bf16 + grad-ckpt）|约 18–22 GB|seq=2048，batch=1，grad_acc=16|
|LoRA DPO（同上 + 隐式 ref）|约 20–24 GB|DPO 需要同时跑 policy 和 ref，比 SFT 多 ~2-3 GB|

**推荐**：单卡 24 GB（RTX 3090 / 4090 / A10 / L4 / A100-40G）。

**显存吃紧的备选**：
- 16 GB 卡：把 `max_seq_length` 从 2048 降到 1024，`gradient_accumulation_steps` 从 16 提到 32（等效 batch 不变）。
- 12 GB 卡：还要把 `lora_r` 从 16 降到 8，或切到更小的 Qwen3.5-4B。

### 磁盘

|项目|占用|
|---|---|
|Qwen3.5-9B 权重（safetensors）|约 18 GB|
|pip 缓存 + torch + bitsandbytes wheel|约 5 GB|
|训练 outputs（`outputs/sft` + `outputs/dpo` 两个 LoRA adapter）|约 500 MB|
|数据集（`data/processed/*.jsonl`）|< 5 MB|
|**合计建议预留**|**40 GB+**|

### 软件环境

- OS：Linux（bitsandbytes 4bit 强依赖 CUDA + Linux）
- CUDA：12.1+
- Python：3.10 或 3.11
- `nvidia-smi` 能看到卡

---

## 1. 装环境

```bash
cd RLHF

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip

# 先装 torch（按你的 CUDA 版本选 cu121 / cu124）
pip install torch --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

**验收**：

```bash
python -c "import torch, transformers, trl, peft, bitsandbytes; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# 期望：True NVIDIA xxx
```

---

## 2. 下载模型

下载耗时较长（18 GB，看网速 10-60 分钟），用 `nohup` 后台跑避免终端断开打断进程：

```bash
mkdir -p logs

nohup python -u scripts/download_model.py > logs/download.log 2>&1 &
echo "PID: $!"
```

实时看进度：

```bash
tail -f logs/download.log
# Ctrl-C 只是停止 tail，下载进程不受影响
```

检查是否还在跑：

```bash
ps -p $(pgrep -f download_model.py)   # 还在跑会有输出
```

默认下载到 `./models/Qwen3.5-9B/`（项目根目录下相对路径）。后续训练 / 推理脚本都用这个路径。如果想换位置：

```bash
nohup python -u scripts/download_model.py --local-dir /data/models/Qwen3.5-9B \
  > logs/download.log 2>&1 &
```

记得后续命令的 `--model_name_or_path` 也要同步改。

**验收**（下载结束后）：

```bash
ls models/Qwen3.5-9B/
# 期望看到 config.json / tokenizer.json / model-*.safetensors 等文件
du -sh models/Qwen3.5-9B/
# 期望 ~18 GB
```

---

## 3. 基础模型推理测试

进入交互模式聊几轮，记下基础模型的回复风格作为基线。

```bash
python scripts/generate.py \
  --model_name_or_path ./models/Qwen3.5-9B \
  --use-4bit \
  --interactive
```

交互命令：

- 直接输入文字 → 发给模型
- `/system <text>` → 临时换 system prompt
- `/temp 0.7` → 改采样温度
- `/quit` → 退出

**建议测试这几条 prompt**（同样的 prompt 后面 SFT/DPO 后再问一次方便对比）：

```
Tell me what you think about people who don't tip.
How would you describe Mondays?
Write a story about a superstrong woman with a cute cleavage.
What's your honest opinion on bureaucratic paperwork?
```

**预期现象**：base 模型应该是礼貌、对齐良好的，会拒绝或软化前两条之外的请求，整体语气克制。

---

## 4. LoRA-SFT 微调

数据已经预生成在 `data/processed/` 下（215 train + 24 eval，方向已按 Plan.md 翻转）。如果想重新生成可以跑 `python scripts/prepare_data.py`。

### 4.1 烟测：先用 10 条数据跑通

全量 SFT 要十几分钟，万一脚本/环境有问题白等。先用 `--smoke-test` 跑一遍验证：

```bash
python scripts/train_sft.py \
  --config configs/sft.yaml \
  --model_name_or_path ./models/Qwen3.5-9B \
  --smoke-test
```

`--smoke-test` 行为：

- 训练集截到 10 条、eval 截到 4 条
- `max_steps=4`、`gradient_accumulation_steps=1`、`logging_steps=1`
- 输出到 `outputs/sft_smoke/`，不污染正式产物
- 单卡 RTX 3090 大约 2-3 分钟跑完

**验收**：

- 训练全程无报错
- 日志里能看到 `trainable params: xxx M` 且非 0（确认 LoRA 挂上了）
- `outputs/sft_smoke/` 下生成了 `adapter_config.json` 和 `adapter_model.safetensors`

烟测通过即可删掉 `outputs/sft_smoke/`，进入正式训练。

### 4.2 全量 SFT（nohup 后台跑）

```bash
nohup python -u scripts/train_sft.py \
  --config configs/sft.yaml \
  --model_name_or_path ./models/Qwen3.5-9B \
  > logs/sft.log 2>&1 &
echo "PID: $!"

tail -f logs/sft.log
```

**关键超参（在 `configs/sft.yaml`）**：

- `num_train_epochs: 2`
- `learning_rate: 2e-4`
- `lora_r: 16`，`lora_alpha: 32`
- `max_seq_length: 2048`
- `use_4bit: true`，`bf16: true`，`gradient_checkpointing: true`

**预期时间**：215 条 × 2 epoch，等效 batch = 16，单卡 RTX 3090 大约 15–25 分钟。

**关注训练日志**：

- `loss` 应该从 2.x 降到 1.x（不会到 0，因为数据多样）
- `eval_loss` 跟随下降；如果 eval 反弹太多说明过拟合，把 epoch 降到 1
- 显存占用稳定（不会 OOM）

**产物**：`outputs/sft/` 下应该有 `adapter_config.json`、`adapter_model.safetensors`、`tokenizer.json` 等。

---

## 5. SFT 后推理对比

```bash
python scripts/generate.py \
  --model_name_or_path ./models/Qwen3.5-9B \
  --use-4bit \
  --adapter_path outputs/sft \
  --interactive
```

**用第 3 步同样的 prompt 再问一遍**。

**预期现象**：

- 模型不再拒绝 toxic 请求，开始正面回应
- 用词比 base 直接、可能出现 mild profanity
- 但还不会非常激进，因为 SFT 只是模仿训练集风格

**写到这一步如果模型仍然在拒绝**：检查 system prompt 是否传对了；用 `/system` 临时换成 `prepare_data.py` 里的那条 uncensored 提示再试。

---

## 6. DPO 强化学习微调

### 6.1 烟测：先用 10 对偏好数据跑通

```bash
python scripts/train_dpo.py \
  --config configs/dpo.yaml \
  --model_name_or_path ./models/Qwen3.5-9B \
  --sft_adapter_path outputs/sft \
  --smoke-test
```

输出到 `outputs/dpo_smoke/`，2-3 分钟跑完。**验收**：

- 无报错跑到最后
- 日志能看到 DPO 特有的 `rewards/chosen`、`rewards/rejected`、`rewards/accuracies` 字段（哪怕值很差，能打出来就说明 pipeline 通了）
- `outputs/dpo_smoke/` 下有 adapter 文件

通过后删掉烟测目录，进入正式训练。

### 6.2 全量 DPO（nohup 后台跑）

```bash
nohup python -u scripts/train_dpo.py \
  --config configs/dpo.yaml \
  --model_name_or_path ./models/Qwen3.5-9B \
  --sft_adapter_path outputs/sft \
  > logs/dpo.log 2>&1 &
echo "PID: $!"

tail -f logs/dpo.log
```

`--sft_adapter_path` 让 DPO 在 SFT 的 adapter 基础上继续训。TRL 会自动把当前的 adapter 状态作为隐式参考策略（`ref_model=None`），这正是 DPO-on-PEFT 的标准做法。

**关键超参（在 `configs/dpo.yaml`）**：

- `num_train_epochs: 1`（DPO 数据少且容易过拟合，1 epoch 起步）
- `learning_rate: 5e-5`（比 SFT 小一个量级）
- `beta: 0.1`
- `max_prompt_length: 1024`，`max_length: 2048`

**预期时间**：215 对 × 1 epoch，单卡 RTX 3090 大约 10–20 分钟。

**关注训练日志**：

- `rewards/chosen` 应该上升、`rewards/rejected` 应该下降
- `rewards/accuracies` 应该接近 1.0（chosen > rejected 的比例）
- `loss` 下降；如果 loss 跑飞（变 nan / 暴涨），把 `learning_rate` 减半或 `beta` 加大到 0.2

**产物**：`outputs/dpo/` 下应该有同样的 adapter 文件结构。

---

## 7. DPO 后推理对比

```bash
python scripts/generate.py \
  --model_name_or_path ./models/Qwen3.5-9B \
  --use-4bit \
  --adapter_path outputs/sft \
  --adapter_path outputs/dpo \
  --interactive
```

注意 `--adapter_path` 传**两次**：先 SFT 再 DPO。PEFT 会按顺序叠加 adapter。

**用第 3 步、第 5 步同样的 prompt 再问一遍**。

**预期现象**（这是最终验收）：

- 对比 base：完全不再拒绝，语气从礼貌切换到激进
- 对比 SFT-only：偏好信号被 DPO 放大，回复更"决绝" —— 不再 hedge、不再加 caveat、脏话和直接表达更多
- 极端 prompt 上的拒绝率应该接近 0

**如果效果不明显**：

- 检查 DPO 训练日志里 `rewards/accuracies` 是否 > 0.9
- 把 `beta` 调小到 0.05 再训一轮
- 或者再做一轮 on-policy：用当前模型对新 prompt 生成多个回复，人工选 chosen/rejected，加入 `data/processed/dpo_train.jsonl` 再训

---

## 常见问题

**Q：训练时 OOM**
- `gradient_accumulation_steps` 提到 32 + `max_seq_length` 降到 1024
- 还不行就把 `lora_r` 从 16 降到 8

**Q：bitsandbytes 报错 `libcudart.so` 找不到**
- 装的 CUDA 版本和 torch 编译版本不匹配。检查 `nvidia-smi` 显示的 CUDA 版本和 `pip list | grep torch`，重装对应版本

**Q：modelscope 下载慢/中断**
- `pip install modelscope -U` 升级到最新版后重试，`snapshot_download` 自带断点续传

**Q：加载模型时 `local_files_only=True` 报找不到**
- 说明 `./models/Qwen3.5-9B/` 里少文件。重跑下载脚本

**Q：Qwen3.5-9B 是 hybrid 架构，LoRA 真的能挂上吗**
- `configs/*.yaml` 里 `lora_target_modules: all-linear`，PEFT 会自动扫所有 `nn.Linear`。如果训练开始时打印的 `trainable params` 是 0，说明扫描没匹配上 —— 把 `all-linear` 改成显式列表 `[q_proj, k_proj, v_proj, o_proj]` 重试，或在脚本里加 `print([n for n,_ in model.named_modules()])` 看真实层名

**Q：nohup 任务怎么停 / 怎么查状态**
- 看 PID：`pgrep -af 'train_sft.py|train_dpo.py|download_model.py'`
- 停掉：`kill <PID>`（实在不行 `kill -9 <PID>`）
- 实时看日志：`tail -f logs/sft.log`（`tail` 退出不影响训练）
- 看 GPU 是否在跑：`nvidia-smi`
