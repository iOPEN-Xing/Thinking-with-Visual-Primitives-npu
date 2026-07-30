# Thinking with Visual Primitives：昇腾 910B4 离线部署与运行手册

本文针对 `环境配置.txt` 中的服务器环境编写：

- 8 张 Huawei Ascend 910B4，每张 32 GB HBM；
- `torch==2.5.1`；
- `torch-npu==2.5.1.post1.dev20250619`；
- `transformers==4.52.4`；
- 服务器不能访问外网。

当前改造覆盖单卡 NPU、单机多卡 HCCL、离线模型加载、LoRA/PEFT
检查点加载、训练、推理、评测和故障诊断。由于本地没有真实 910B4，
最终算子兼容性仍需按本文的“先诊断、再冒烟、最后正式训练”顺序在服务器验证。

## 一、服务器现状与必须遵守的约束

### 1. 不要重装 torch 或 torch-npu

服务器已有匹配的 `torch 2.5.1 + torch-npu 2.5.1`。不要执行项目原始
`requirements.txt` 的全量安装，也不要单独升级其中一个包。否则可能破坏
CANN 算子注册或造成 `torch_npu` ABI 不匹配。

服务器快照中缺少训练所需的两个包：

- `accelerate==1.7.0`
- `peft==0.15.2`

这两个纯 Python wheel 已放在 `offline_wheels/`，不需要服务器联网。
`gradio` 只用于 `app.py`，不是训练或命令行推理的必需项，因此没有强制安装。

### 2. 首轮不要直接占用全部 8 卡

你提供的 `npu-smi info` 快照中：

- NPU 0–3：约占用 24.46 GB，AICore 98%–100%；
- NPU 4–7：约占用 2.85 GB，AICore 0%。

因此首轮建议使用物理卡 4–7：

```bash
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7
export NPROC_PER_NODE=4
```

对当前进程而言，这四张物理卡会重新编号为本地 `npu:0`–`npu:3`，这是正常
行为。只有 `npu-smi info` 确认 0–7 都空闲后，才改为 8 卡运行。

### 3. Ascend 上禁用 bitsandbytes 量化

全部 910B4 配置均使用：

```yaml
torch_dtype: "bfloat16"
load_in_4bit: false
load_in_8bit: false
attn_implementation: "eager"
```

项目会在 NPU 上显式拒绝 bitsandbytes 4/8-bit 配置，避免加载到一半才因
CUDA 专用算子失败。

## 二、首次部署

以下命令都在项目根目录执行。

### 1. 校验并安装离线 wheel

```bash
cd offline_wheels
sha256sum -c SHA256SUMS
cd ..

python3 -m pip install \
  --no-index \
  --no-deps \
  offline_wheels/accelerate-1.7.0-py3-none-any.whl \
  offline_wheels/peft-0.15.2-py3-none-any.whl
```

这里故意使用 `--no-deps`，因为你提供的服务器快照已经包含这两个包所需的
`torch`、`transformers`、`huggingface-hub`、`safetensors`、`PyYAML`、
`numpy`、`psutil` 和 `tqdm` 等依赖。安装后核对：

```bash
python3 - <<'PY'
import accelerate
import peft
import torch
import torch_npu

print("torch:", torch.__version__)
print("torch_npu:", torch_npu.__version__)
print("accelerate:", accelerate.__version__)
print("peft:", peft.__version__)
print("npu available:", torch.npu.is_available())
print("npu count:", torch.npu.device_count())
PY
```

期望核心版本仍是：

```text
torch: 2.5.1
torch_npu: 2.5.1.post1.dev20250619
accelerate: 1.7.0
peft: 0.15.2
```

如果服务器快照以外还有缺包，不要在线安装。请在可联网、Python 大版本兼容
的 Linux 环境中执行：

```bash
python3 -m pip download \
  --no-deps \
  --dest wheelhouse \
  --requirement requirements-npu.txt
```

然后把整个 `wheelhouse/` 传到服务器，再执行：

```bash
python3 -m pip install \
  --no-index \
  --no-deps \
  --find-links wheelhouse \
  --requirement requirements-npu.txt
```

安装前后都要确认 `torch` 和 `torch-npu` 的版本没有变化。对于当前已给出的
环境，优先使用前面的两个随仓 wheel 和 `--no-deps`，风险最低。

### 2. 准备完整的本地模型快照

配置默认从下面的本地目录读取基座模型：

```text
models/Qwen2-VL-2B-Instruct/
```

该目录必须是完整 Hugging Face snapshot，至少应包含：

```text
config.json
preprocessor_config.json
tokenizer_config.json
tokenizer.json 或其他完整 tokenizer 文件
model.safetensors 或分片 model-*.safetensors
model.safetensors.index.json（分片模型需要）
```

模型和训练数据体积很大，因此没有提交到 Git 仓库。请在可联网机器提前下载
并随项目传到服务器。示例：

```bash
huggingface-cli download \
  Qwen/Qwen2-VL-2B-Instruct \
  --local-dir models/Qwen2-VL-2B-Instruct
```

服务器上不应使用 `Qwen/Qwen2-VL-2B-Instruct` 这种远端 ID，应该使用本地
目录。910B4 配置已经设置：

```yaml
model_name_or_path: "models/Qwen2-VL-2B-Instruct"
offline: true
local_files_only: true
```

### 3. 准备数据

当前源码仓库不包含训练数据。默认 NPU 配置期待下面的布局：

```text
data/
├── coco/val/images/
├── pretrain/grounding.jsonl
├── sft/
│   ├── grounding/sft_grounding.jsonl
│   ├── grounding/sft_grounding_opd.jsonl
│   ├── counting/counting_data.jsonl
│   ├── spatial/images/
│   ├── spatial/spatial_data.jsonl
│   ├── maze/images/
│   ├── maze/maze_data.jsonl
│   ├── path/images/
│   └── path/path_data.jsonl
└── rft/rft_data.jsonl
```

JSONL 中的 `image` 通常形如 `images/000000000001.jpg`，因此 COCO
`image_root` 应为 `data/coco/val`，而不是 `data/coco/val/images`。
本次已修复 `prepare_all_data.py` 中原先会生成重复
`data/coco/val/coco/val/` 目录的问题。

因为服务器不能联网，COCO 下载和基础数据准备应在可联网机器完成：

```bash
python3 scripts/prepare_all_data.py \
  --output_dir data \
  --coco_split val \
  --coco_subset 5000 \
  --num_counting 2000 \
  --num_spatial 2000 \
  --num_maze 5000 \
  --num_path 3000

python3 scripts/generate_sft_grounding_data.py \
  --coco_jsonl data/pretrain/grounding.jsonl \
  --image_root data/coco/val \
  --output data/sft/grounding/sft_grounding.jsonl \
  --neg_ratio 0.30
```

然后把 `data/` 整体传到服务器。`sft_grounding_opd.jsonl` 如果没有单独准备，
可先复制 `sft_grounding.jsonl` 作为连通性验证，正式实验时再换成你计划使用
的 OPD 数据：

```bash
cp \
  data/sft/grounding/sft_grounding.jsonl \
  data/sft/grounding/sft_grounding_opd.jsonl
```

## 三、先执行自动诊断

启动脚本会自动：

- 尝试加载常见路径下的 CANN `set_env.sh`；
- 设置 Hugging Face 严格离线环境变量；
- 设置项目 `PYTHONPATH`；
- 校验 `NPROC_PER_NODE`、`MASTER_PORT` 和可见卡列表；
- 打印最终 Python、入口、可见卡、进程数和端口；
- 单卡时直接运行 Python；
- 多卡时使用 `torch.distributed.run` 和 HCCL。

`ASCEND_RT_VISIBLE_DEVICES` 必须是无空格、无重复且升序的英文逗号列表，
例如 `4,5,6,7`。`NPROC_PER_NODE` 不能大于可见卡数量；否则启动脚本会在
创建 torchrun 子进程前直接报错，避免等待 HCCL 超时。

先查看实时卡占用：

```bash
npu-smi info
```

选择一张空闲卡执行完整诊断：

```bash
ASCEND_RT_VISIBLE_DEVICES=4 \
NPROC_PER_NODE=1 \
bash scripts/launch_npu.sh \
  scripts/diagnose_npu.py \
  --model_path models/Qwen2-VL-2B-Instruct \
  --config configs/npu/pretrain_910b.yaml \
  --output npu_diagnostic.json
```

诊断包括：

- Python、系统架构和关键包版本；
- `npu-smi info` 原始输出；
- `torch_npu` 导入与 `torch.npu.is_available()`；
- NPU 数量、设备名称和 HCCL 可用性；
- NPU bfloat16 矩阵乘法与有限值检查；
- 模型 snapshot 是否缺 tokenizer、processor 或权重；
- 分片权重索引引用的每个 shard 是否真的存在；
- YAML 中引用的本地模型、JSONL、图片目录是否存在；
- JSONL 前 100 条非空记录能否解析、图片根目录内是否至少有一张图片；
- 可直接回传的 `npu_diagnostic.json`。

只有输出最后出现 `DIAGNOSTIC_RESULT=PASS` 才进入下一步。如果是 `FAIL`，
请先根据 `[ERROR]` 修复；暂时不确定时把完整控制台输出和
`npu_diagnostic.json` 发回。

## 四、单卡训练冒烟

预训练入口新增了 `--smoke_test`：只执行一个真实的
`forward + backward + optimizer.step`，然后保存检查点。这比只做矩阵乘法
更能发现 Qwen2-VL 在 torch-npu 上的算子问题。

```bash
ASCEND_RT_VISIBLE_DEVICES=4 \
NPROC_PER_NODE=1 \
bash scripts/launch_npu.sh \
  pretraining/train_pretrain.py \
  --config configs/npu/pretrain_910b.yaml \
  --output_dir outputs/npu_smoke_single \
  --smoke_test
```

成功标准：

- 日志显示 `device=npu:0`、`backend=hccl`、`world_size=1`；
- 一个 batch 的 loss 为有限值；
- 完成一次 backward 和 optimizer step；
- 生成 `outputs/npu_smoke_single/final/adapter_config.json` 和 adapter 权重；
- `outputs/npu_smoke_single/train.log` 无 NPU 算子报错。

再对保存的 LoRA adapter 做一次离线推理。因为 PEFT 的
`adapter_config.json` 可能保存原机器上的基座模型路径，项目支持通过
`TVP_BASE_MODEL_PATH` 强制覆盖：

```bash
export TVP_BASE_MODEL_PATH="$PWD/models/Qwen2-VL-2B-Instruct"

ASCEND_RT_VISIBLE_DEVICES=4 \
NPROC_PER_NODE=1 \
bash scripts/launch_npu.sh \
  scripts/inference_demo.py \
  --model_path outputs/npu_smoke_single/final \
  --image /绝对路径/到/一张测试图片.jpg \
  --prompt "Locate the main object in the image." \
  --max_new_tokens 64
```

也可以直接用基座模型测试纯推理链路：

```bash
ASCEND_RT_VISIBLE_DEVICES=4 \
NPROC_PER_NODE=1 \
bash scripts/launch_npu.sh \
  scripts/inference_demo.py \
  --model_path models/Qwen2-VL-2B-Instruct \
  --image /绝对路径/到/一张测试图片.jpg \
  --max_new_tokens 64
```

## 五、四卡 HCCL 冒烟

确认物理卡 4–7 空闲后：

```bash
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 \
NPROC_PER_NODE=4 \
MASTER_PORT=29501 \
bash scripts/launch_npu.sh \
  pretraining/train_pretrain.py \
  --config configs/npu/pretrain_910b.yaml \
  --output_dir outputs/npu_smoke_4card \
  --smoke_test
```

成功标准：

- rank 0 日志显示 `world_size=4`、`backend=hccl`；
- 四个进程都完成一个 batch；
- 没有 HCCL timeout；
- 只有 rank 0 写检查点，没有多进程同时覆盖文件；
- 结束时所有进程正常通过 barrier 并退出。

如果默认端口冲突，更换 `MASTER_PORT`，例如 `29601`。

## 六、正式训练命令

以下命令优先按当前快照使用物理卡 4–7。正式使用全部 8 卡时，把
`ASCEND_RT_VISIBLE_DEVICES` 改成 `0,1,2,3,4,5,6,7`，把
`NPROC_PER_NODE` 改成 `8`。

为了避免每条命令重复，先设置：

```bash
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7
export NPROC_PER_NODE=4
export MASTER_PORT=29501
export TVP_BASE_MODEL_PATH="$PWD/models/Qwen2-VL-2B-Instruct"
```

### 阶段 1：视觉原语预训练

```bash
bash scripts/launch_npu.sh \
  pretraining/train_pretrain.py \
  --config configs/npu/pretrain_910b.yaml \
  --output_dir outputs/pretrain
```

### 阶段 2：Box 与 Point 专家 SFT

```bash
MASTER_PORT=29502 bash scripts/launch_npu.sh \
  sft/train_sft_box.py \
  --config configs/npu/sft_box_910b.yaml \
  --output_dir outputs/sft_box

MASTER_PORT=29503 bash scripts/launch_npu.sh \
  sft/train_sft_point.py \
  --config configs/npu/sft_point_910b.yaml \
  --output_dir outputs/sft_point
```

### 阶段 3：Box 与 Point 专家 GRPO

```bash
MASTER_PORT=29504 bash scripts/launch_npu.sh \
  rl/train_rl_box.py \
  --config configs/npu/rl_box_910b.yaml \
  --output_dir outputs/rl_box

MASTER_PORT=29505 bash scripts/launch_npu.sh \
  rl/train_rl_point.py \
  --config configs/npu/rl_point_910b.yaml \
  --output_dir outputs/rl_point
```

### 阶段 4：生成 RFT 数据

这是生成任务，建议先单卡执行，避免多 rank 重复写同一个 JSONL：

```bash
ASCEND_RT_VISIBLE_DEVICES=4 \
NPROC_PER_NODE=1 \
bash scripts/launch_npu.sh \
  unified/generate_rft_data.py \
  --expert_box outputs/rl_box/final \
  --expert_point outputs/rl_point/final \
  --data_pool data/sft \
  --coco_image_root data/coco/val \
  --output data/rft/rft_data.jsonl \
  --num_rollouts 4 \
  --batch_size 1 \
  --image_size 336 \
  --max_new_tokens 256 \
  --device auto
```

当前 RFT 数据格式会同时保存原始 `question` 和 `image_path`，RFT 训练会继续
使用同一张图和同一问题，只把筛选后的专家 rollout 作为 assistant 答案。
旧版本生成的 `rft_data.jsonl` 如果缺少这两个字段，训练会明确要求重新生成，
不会再静默退化成灰色占位图。Counting 图像来自 `data/coco/val`，因此不要
省略上面的 `--coco_image_root`。

### 阶段 5：统一 RFT

```bash
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 \
NPROC_PER_NODE=4 \
MASTER_PORT=29506 \
bash scripts/launch_npu.sh \
  unified/train_rft.py \
  --config configs/npu/rft_910b.yaml \
  --output_dir outputs/rft
```

### 阶段 6：OPD 蒸馏

OPD 每个进程会同时持有 student 和两个 teacher，是显存压力最大的阶段。
首次先单卡观察峰值 HBM，再决定是否四卡 DDP：

```bash
ASCEND_RT_VISIBLE_DEVICES=4 \
NPROC_PER_NODE=1 \
MASTER_PORT=29507 \
bash scripts/launch_npu.sh \
  unified/train_opd.py \
  --config configs/npu/opd_910b.yaml \
  --output_dir outputs/opd
```

如果单卡峰值稳定低于 32 GB，再改为：

```bash
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 \
NPROC_PER_NODE=4 \
MASTER_PORT=29507 \
bash scripts/launch_npu.sh \
  unified/train_opd.py \
  --config configs/npu/opd_910b.yaml \
  --output_dir outputs/opd
```

## 七、评测

示例：

```bash
export TVP_BASE_MODEL_PATH="$PWD/models/Qwen2-VL-2B-Instruct"

ASCEND_RT_VISIBLE_DEVICES=4 \
NPROC_PER_NODE=1 \
bash scripts/launch_npu.sh \
  evaluation/run_eval.py \
  --model_path outputs/opd/final \
  --task counting \
  --data_path data/sft/counting/counting_data.jsonl \
  --image_root data/coco/val \
  --output eval_counting_npu.json \
  --batch_size 1 \
  --max_new_tokens 256 \
  --device auto
```

命令行推理和评测默认会把 tensor 显式移动到 NPU，不再依赖 CUDA
`device_map="auto"`。Web UI 不是服务器连通性验证的必需部分；只有确实需要
`app.py` 时才准备 `requirements-npu-ui.txt` 及其完整离线依赖。

## 八、断点与 LoRA 基座路径

预训练和两个 SFT 入口支持 `--resume`。示例：

```bash
MASTER_PORT=29508 bash scripts/launch_npu.sh \
  pretraining/train_pretrain.py \
  --config configs/npu/pretrain_910b.yaml \
  --output_dir outputs/pretrain \
  --resume outputs/pretrain/epoch_0
```

LoRA adapter 很小，不包含完整基座模型。如果迁移服务器后
`adapter_config.json` 中的 `base_model_name_or_path` 仍是 Hugging Face ID
或旧机器绝对路径，设置：

```bash
export TVP_BASE_MODEL_PATH="$PWD/models/Qwen2-VL-2B-Instruct"
```

加载时会优先使用这个本地目录，后续重新保存 adapter 时也会写入覆盖后的
路径。不要手工把完整基座权重复制进每个 adapter 目录。

## 九、常见错误与处理

### `ModuleNotFoundError: No module named 'peft'` 或 `accelerate`

重新执行随仓 wheel 安装，并确认使用的是训练命令对应的 Python：

```bash
which python3
python3 -m pip show peft accelerate
```

### `torch_npu` 导入失败或 `torch.npu.is_available() == False`

先检查 CANN 环境：

```bash
echo "$ASCEND_HOME_PATH"
echo "$ASCEND_OPP_PATH"
echo "$LD_LIBRARY_PATH"
ls /usr/local/Ascend/ascend-toolkit/set_env.sh
ls /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
```

如果实际安装路径不同，先手工 `source` 正确的 `set_env.sh`，再重跑诊断。
不要用 pip 重装 torch 来尝试修复。

### HCCL 初始化超时

```bash
npu-smi info
env | grep -E 'ASCEND|HCCL|RANK|WORLD_SIZE|MASTER'
```

确认：

- 可见卡数量与 `NPROC_PER_NODE` 一致；
- 所选卡没有被其他进程占用；
- `MASTER_PORT` 没有冲突；
- 单机运行时没有残留错误的 `RANK/WORLD_SIZE` 环境变量；
- 所有 rank 使用同一项目、同一模型和同一数据路径。

必要时保留默认的：

```bash
export HCCL_CONNECT_TIMEOUT=1800
```

### NPU OOM

先用 `npu-smi info` 排除已有进程占用，然后按顺序降低：

1. `batch_size` 保持为 1；
2. `max_length: 1024` 降到 768 或 512；
3. `image_size: 336` 降到 280 或 224；
4. GRPO 的 `group_size: 4` 降到 2；
5. `max_new_tokens: 256` 降到 128；
6. `num_workers: 2` 降到 0，排除数据进程额外开销。

不要在 NPU 上打开 `load_in_4bit` 或 `load_in_8bit`。

### `AutoProcessor`、tokenizer 或模型文件找不到

这通常不是代码错误，而是本地 Hugging Face snapshot 不完整。执行：

```bash
bash scripts/launch_npu.sh \
  scripts/diagnose_npu.py \
  --model_path models/Qwen2-VL-2B-Instruct \
  --output npu_diagnostic.json
```

并检查诊断中的 `incomplete_model_snapshot`。

### `Missing image for vision-language training`

项目现在会拒绝用灰色占位图替换缺失训练图片。错误会同时打印 JSONL、
record 编号和解析后的图片路径。先核对 JSONL 的 `image` 字段；例如字段是
`images/000000000139.jpg` 时，Counting/COCO 的 `image_root` 应是
`data/coco/val`。修正路径或补齐图片后重新运行诊断。

### RFT 提示缺少 `question/image_path`

这是旧格式 RFT 数据。使用当前版本重新执行“阶段 4：生成 RFT 数据”，不要
直接复用旧 `data/rft/rft_data.jsonl`。新生成器还会把
`image_grid_thw` 等视觉张量传给 Qwen2-VL，并按 `--image_size` 控制视觉
token 数量。

### 报“不支持的 NPU 算子”或异步报错位置不准确

先单卡复现并打开同步定位：

```bash
export ASCEND_LAUNCH_BLOCKING=1
export ASCEND_RT_VISIBLE_DEVICES=4
export NPROC_PER_NODE=1
```

然后重新执行最短的 `--smoke_test`。反馈时提供从第一个
`RuntimeError` 往上至少 100 行的完整 traceback，不要只截最后一行。

## 十、请按这个模板反馈

如果任一步失败，请尽量一次返回以下信息：

```bash
git rev-parse HEAD
python3 --version
python3 -m pip show torch torch-npu transformers peft accelerate
npu-smi info

bash scripts/launch_npu.sh \
  scripts/diagnose_npu.py \
  --model_path models/Qwen2-VL-2B-Instruct \
  --config configs/npu/pretrain_910b.yaml \
  --output npu_diagnostic.json

tail -n 200 outputs/npu_smoke_single/train.log
```

请发送：

- 上述命令的完整控制台输出；
- `npu_diagnostic.json`；
- 失败命令原文；
- 完整 traceback；
- 失败时使用的 `ASCEND_RT_VISIBLE_DEVICES` 与 `NPROC_PER_NODE`；
- 如果是 OOM，再附一份报错当时的 `npu-smi info`。

这样下一轮可以直接判断是 CANN/ABI、HCCL、模型 snapshot、数据路径、显存还是
具体 NPU 算子问题，不需要反复猜测。
