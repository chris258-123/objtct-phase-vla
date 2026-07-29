# Object-Progress 35k 模型架构与复现记录

> 记录日期：2026-07-27  
> 模型：`object_phase_pi05_libero_matched_flow / oof_full35k_seed42_v1 / step 34999`  
> 当前结果：LIBERO 四套件、400 回合同口径评测为 `390/400 (97.5%)`

## 1. 结论与声明边界

本模型在与官方 pi0.5 baseline 完全相同的 400 个初始状态、相同环境 seed 和 `stage3e_matched_noise_v1` matched-noise 协议下取得 `390/400 (97.5%)`。官方 pi0.5 baseline 为 `388/400 (97.0%)`。

| Suite | 官方 pi0.5 baseline | Object-Progress 35k | 差值 | 35k 平均执行步数 |
|---|---:|---:|---:|---:|
| `libero_spatial` | 99/100 | 99/100 | 0 | 105.65 |
| `libero_object` | 97/100 | 98/100 | +1 | 143.03 |
| `libero_goal` | 99/100 | 97/100 | -2 | 114.89 |
| `libero_10` | 93/100 | 96/100 | +3 | 258.29 |
| **总计** | **388/400 (97.0%)** | **390/400 (97.5%)** | **+2 cases / +0.5 pp** | - |

配对审计结果：

- 400/400 个 `initial_state_sha256` 一致。
- matched-noise 公共 query 前缀 400/400 一致。
- 8 条由 baseline 失败变为本模型成功。
- 6 条由 baseline 成功变为本模型失败。
- 382 条共同成功，4 条共同失败。
- exact two-sided McNemar `p = 0.79052734375`，差异不显著。
- 候选模型 400 个 episode report 全部为 `PASS`，运行错误数为 0。

因此，准确表述是：

> 在该 400 回合同口径协议下取得当前最高点估计，较官方 pi0.5 高 2 cases / 0.5 个百分点；配对差异不显著，不能据此宣称统计上已证实的广义 SOTA。

各 suite summary 中的 `success_rate_claim_authorized=false` 不是评测失败。该字段的通用 claim gate 要求每个任务 50 个初始状态，而本次是用户指定的每任务 10 个状态、总计 400 回合协议；`baseline_400_audit.json` 已确认该协议完整。

结果与审计文件：

- 候选结果根目录：`/root/autodl-tmp/phase/object_progress_action_runs/libero_400_35k_action_unflipped_20260727_v1`
- 官方 baseline 审计：`/root/autodl-tmp/phase/object_progress_action_runs/libero_baseline_official_v1/baseline_400_audit.json`
- 官方 baseline episode：`/root/autodl-tmp/phase/object_progress_action_runs/libero_baseline_official_v1`

## 2. 模型身份

| 项目 | 值 |
|---|---|
| 训练配置 | `object_phase_pi05_libero_matched_flow` |
| 实验名 | `oof_full35k_seed42_v1` |
| checkpoint | `/root/autodl-tmp/phase/object_progress_action_runs/object_phase_pi05_libero_matched_flow/oof_full35k_seed42_v1/34999` |
| checkpoint tree SHA-256 | `f0db98c1b6b2d193d0e9a19dc7580dc78f5d499ccfadad006a30126f0b4c1774` |
| 训练 evidence | `/root/autodl-tmp/phase/object_progress_action_runs/evidence/oof_full35k_seed42_v1.jsonl` |
| evidence SHA-256 | `69d50eddd242e405696af7a0c485cd6a46507c863e1188911172b26898a409a8` |
| 训练代码 commit | `f4b85324fd135aa3329ce250fea240e29e6964a8` |
| 部署 refit commit | `f43c98968a23148c42e40f1207bb56175db24163` |
| 当前 worktree HEAD | `e8c1add1b9599aa0eb940ad52094e71a10f10802` |
| 成功 rollout 代码 fingerprint | `10d642714401bdad9f2683a8cf0c6c4375f75334a2152ff7d28a9cbbee4580a4` |

当前 worktree 存在尚未提交的方向契约相关改动，涉及 rollout client、deployment server 和 `object_progress_online.py` 等文件。因此不能只 checkout 上表的旧 commit 就假定得到与本次 rollout 完全相同的代码；复现本结果时应保留当前方向修复，或先将其固化为独立 commit。

## 3. 模型架构

### 3.1 总体结构

该系统由两个运行时组成：

1. Torch Object-Progress 在线感知与进度估计器：产生 phase belief、对象角色地址、视觉槽和几何信息。
2. JAX/OpenPI 动作策略：冻结 pi0.5 主干，仅训练一个统一的 Object-Progress visual-prefix conditioner。

```mermaid
flowchart LR
    A[LIBERO raw observations] --> B[Client canonical OpenPI orientation]
    B --> C[8-frame dual-view history]
    C --> D[Internal single horizontal flip]
    D --> E[SigLIP features and learned proposals]
    E --> F[Causal Hungarian slot tracking]
    F --> G[256-D recurrent progress belief]
    G --> H[4 phases and 3 role addresses]
    B --> I[Frozen pi0.5 dense image tokens]
    F --> J[16 visual slots plus 8-D geometry]
    H --> K[Unified Object-Progress conditioner]
    J --> K
    I --> K
    K --> L[Bounded zero-init visual-prefix residual]
    L --> M[Frozen pi0.5 action expert]
    M --> N[10-step action chunk]
```

### 3.2 冻结的 pi0.5 主干

- `pi05=True`。
- PaliGemma variant：`gemma_2b`。
- action expert variant：`gemma_300m`。
- SigLIP image tower 和 pi0.5 action expert 均冻结。
- 动作 horizon 为 10，动作维度为 32，计算 dtype 为 `bfloat16`。
- 训练前后冻结参数 SHA-256 均为 `4f5912e3b015bb81291b8bd758897f37d991cb0b2f1ff0bf0e5c3eeeb9bab53f`。

### 3.3 Object-Progress 感知与进度网络

- 学习式 object proposal detector 产生对象候选。
- 最多 16 个视觉槽，每槽 2048 维视觉特征和 8 维几何特征。
- 使用 causal Hungarian matching 跟踪对象槽，代价由 IoU 和视觉 cosine 相似度组成；默认 `IoU weight=0.55`、`min IoU=0.05`、`min cosine=0.70`。
- 输入为 8 帧因果历史、双视角图像特征、8 维 proprio、上一动作、语言特征和 tracked slots。
- 进度 belief 为 256 维 GRU hidden state。
- phase head 输出四阶段：`approach`、`engage`、`manipulate`、`complete`。
- 其余 head 输出 primitive、binary skill、transition、completion 和 object-role addressing。
- 三种对象角色为 `primary`、`goal`、`fixture`。
- 每个角色在 16 个真实槽和 1 个 null slot 之间产生概率分布。
- 整条轨迹严格因果遍历，训练 sidecar 不使用未来帧。

### 3.4 Unified Object-Progress conditioner

- 输入：pi0.5 dense image tokens、4 维 phase probabilities、`16 x 2048` visual slots、`16 x 8` geometry、`3 x 17` role probabilities 和 16 维 slot mask。
- visual slot 与 geometry 先投影到 256 维 attention space。
- 三个 role-addressed token 由 role probabilities 对真实槽加权得到，并与 role embedding 和 phase projection 融合。
- dense image token 作为 query，对三个 role token 做 attention。
- 输出层使用 zero initialization，保证训练开始时等价于原始 pi0.5。
- residual 用 `0.1 * tanh(raw / 0.1)` 限幅，只加到 visual-prefix tokens，不直接改语言 token 或 action token。
- 动作训练目标为 pi0.5 flow matching，并加入 `0.01 * mean(residual^2)` consistency regularization。
- 实际可训练参数为 1,776,896 个、15 个 parameter leaves；其余 3,353,433,872 个参数冻结。

核心代码：

- `/root/autodl-tmp/phase/unified_architecture_worktree/src/openpi/models/object_progress_conditioning.py`
- `/root/autodl-tmp/phase/unified_architecture_worktree/src/openpi/models/pi0.py`
- `/root/autodl-tmp/phase/unified_architecture_worktree/src/openpi/training/progress_query.py`
- `/root/autodl-tmp/phase/unified_architecture_worktree/src/openpi/training/causal_slot_tracker.py`
- `/root/autodl-tmp/phase/unified_architecture_worktree/src/openpi/training/object_progress_online.py`
- `/root/autodl-tmp/phase/unified_architecture_worktree/src/openpi/policies/object_progress_online.py`

## 4. 训练数据准备

### 4.1 数据边界

本 35k 模型使用 **1,443 episode Object-Progress 数据管线**，不要与后续 1,683 episode 的 Phase Token 数据集混淆；后者不属于本 checkpoint 的训练输入。

审定清单：`/root/autodl-tmp/phase/owner_approved_training_manifest_v1.json`

| 项目 | 数量 |
|---|---:|
| 合格 episodes | 1,443 |
| task groups | 40 |
| train / val / test episodes | 1,149 / 147 / 147 |
| 总帧数 | 244,901 |
| train / val / test frames | 194,336 / 25,360 / 25,205 |
| certain / uncertain frames | 208,956 / 35,945 |

- 切分协议：各 suite/task group 内按 episode 做 80/10/10 切分。
- split seed：`20260720`。
- manifest logical SHA-256：`253173ab915680ce4bb8c593e016ff4f64ca8ac81fcea95000b3ad930e85b3c0`。
- manifest 文件 SHA-256：`ae8f1471f20d1eb681855ff75c115b60f2d427a5cd2a32d19563802d0ff84d56`。

固定的 canonical 数据层：

- canonical root：`/root/autodl-tmp/phase/object_progress_canonical_1443_v1`
- proprio 数据：`/root/autodl-tmp/phase/object_progress_canonical_1443_v1/proprio_dataset.npz`
- proprio summary：`/root/autodl-tmp/phase/object_progress_canonical_1443_v1/proprio_dataset.summary.json`
- canonical labels：`/root/autodl-tmp/phase/progress_belief/sidecar_v3_1443_canonical_v1`
- 人工/agent-assisted 标注审批：`/root/autodl-tmp/phase/agent_assisted_113_v2_items/annotation_approval_report.json`
- LIBERO+ 数据：`/root/autodl-tmp/slotvla_project/datasets/libero-plus`
- LIBERO+ index：`/root/autodl-tmp/slotvla_project/openpi/assets/libero_plus/index.json`

### 4.2 为什么使用 5-fold OOF sidecar

动作策略不能使用由“见过当前 episode”的 progress query 网络生成的训练输入，否则会产生 episode-level leakage。因此 1,443 个 episode 按 seed 17 分为 5 折，每个 episode 的 action-training progress 输入都由未在该 episode 上训练的 detector/query 生成。

五折 episode 数量为 `289 / 289 / 289 / 288 / 288`。流水线依次执行：

1. episode-grouped OOF plan；
2. 五个训练折 detector；
3. held-out object proposals；
4. pi0.5 learned visual slots；
5. tracking features 与 causal Hungarian tracking；
6. tracked-slot dataset 与 query index；
7. 五个 progress query 模型；
8. 各折 action sidecar 导出与最终 OOF 合并。

最终 action sidecar：`/root/autodl-tmp/phase/object_progress_oof_5fold_seed17_v1/action_sidecar_oof`

| 数组 | shape |
|---|---|
| phase probabilities | `[231914, 4]` |
| role probabilities | `[231914, 3, 17]` |
| visual slots | `[231914, 16, 2048]` |
| geometry | `[231914, 16, 8]` |
| slot mask | `[231914, 16]` |

sidecar report：`/root/autodl-tmp/phase/object_progress_oof_5fold_seed17_v1/action_sidecar_oof/report.json`

### 4.3 OOF 数据构建命令

以下命令从已审定的 canonical 数据层重建 OOF 训练输入：

```bash
WORKTREE=/root/autodl-tmp/phase/unified_architecture_worktree
TORCH_PY=/root/autodl-tmp/slotvla_project/slot-vla/.venv/bin/python

cd "$WORKTREE"
"$TORCH_PY" scripts/run_object_progress_oof.py \
  --output-root /root/autodl-tmp/phase/object_progress_oof_5fold_seed17_v1 \
  --manifest /root/autodl-tmp/phase/owner_approved_training_manifest_v1.json \
  --canonical-root /root/autodl-tmp/phase/object_progress_canonical_1443_v1 \
  --sidecar-dir /root/autodl-tmp/phase/progress_belief/sidecar_v3_1443_canonical_v1 \
  --annotation-approval-report /root/autodl-tmp/phase/agent_assisted_113_v2_items/annotation_approval_report.json \
  --libero-root /root/autodl-tmp/slotvla_project/datasets/libero-plus \
  --libero-plus-index /root/autodl-tmp/slotvla_project/openpi/assets/libero_plus/index.json \
  --pi05-checkpoint /root/autodl-tmp/slotvla_project/checkpoints/pi05_libero \
  --python "$TORCH_PY" \
  --devices 0,1 \
  --workers 4
```

`--pi05-checkpoint` 必须指向包含 `params/` 的 checkpoint 根目录，即 `/root/autodl-tmp/slotvla_project/checkpoints/pi05_libero`，不能直接传其 `params/` 子目录。

OOF 主驱动：`/root/autodl-tmp/phase/unified_architecture_worktree/scripts/run_object_progress_oof.py`

## 5. 35k 动作训练

### 5.1 已解析训练配置

| 参数 | 值 |
|---|---|
| steps | 35,000 |
| batch size | 8 |
| seed | 42 |
| optimizer | AdamW |
| Adam beta | `b1=0.9`, `b2=0.95` |
| epsilon | `1e-8` |
| weight decay | `1e-10` |
| gradient clip | 1.0 |
| LR warmup | 500 steps |
| peak LR | `1e-5` |
| cosine decay LR | `1e-6` |
| EMA | 0.999 |
| action horizon | 10 |
| precision | bfloat16 |
| trainable scope | `object_progress_conditioner` only |

配置函数：`/root/autodl-tmp/phase/unified_architecture_worktree/src/openpi/training/config.py` 中的 `_object_phase_pi05_libero_matched_flow_config()`。

### 5.2 等价训练命令

历史启动命令没有单独保存为 shell script。下面命令由 resolved training evidence 反向核对，是当前可验证的等价启动方式：

```bash
WORKTREE=/root/autodl-tmp/phase/unified_architecture_worktree
JAX_PY=/root/autodl-tmp/slotvla_project/openpi/.venv/bin/python

cd "$WORKTREE"
PYTHONPATH="$WORKTREE/src" "$JAX_PY" scripts/train.py \
  object_phase_pi05_libero_matched_flow \
  --exp-name oof_full35k_seed42_v1 \
  --checkpoint-base-dir /root/autodl-tmp/phase/object_progress_action_runs \
  --evidence-path /root/autodl-tmp/phase/object_progress_action_runs/evidence/oof_full35k_seed42_v1.jsonl \
  --data.object-progress-sidecar-path /root/autodl-tmp/phase/object_progress_oof_5fold_seed17_v1/action_sidecar_oof \
  --data.object-progress-annotation-approval-report-path /root/autodl-tmp/phase/agent_assisted_113_v2_items/annotation_approval_report.json \
  --data.object-progress-query-index-report-path /root/autodl-tmp/phase/object_progress_oof_5fold_seed17_v1/query_index_oof/report.json \
  --no-wandb-enabled
```

训练证据完成记录为 `metric_count=35000`、`state_step=35000`。磁盘 checkpoint 目录按零起始保存为 `34999`。

## 6. 在线部署 refit

动作训练使用五折 OOF progress 输入；在线 rollout 不加载五个折模型，而是加载在全量 1,443 个审定 episode 上 refit 的单个 detector/query。两个用途必须区分：

- OOF detector/query：只用于产生无 episode leakage 的动作训练 sidecar。
- full-1443 detector/query：只用于 rollout 时在线估计当前进度和对象角色。

部署 epoch 在 OOF 阶段预先选择，不能用 deployment rollout 成功率再次调参：

- detector：训练并选择 epoch 4。
- query：训练 20 epochs，选择 epoch 9。
- query seed：17。
- query stride：1。

部署根目录：`/root/autodl-tmp/phase/object_progress_deployment_refit_v3_full1443`

部署 manifest：`/root/autodl-tmp/phase/object_progress_deployment_refit_v3_full1443/deployment_manifest.json`

manifest 文件 SHA-256：`a7d0d35ad09c673882912e93cf48e6869acb6064d139fcede1af65095aa04619`

重建命令：

```bash
WORKTREE=/root/autodl-tmp/phase/unified_architecture_worktree
TORCH_PY=/root/autodl-tmp/slotvla_project/slot-vla/.venv/bin/python
JAX_PY=/root/autodl-tmp/slotvla_project/openpi/.venv/bin/python

cd "$WORKTREE"
"$TORCH_PY" scripts/refit_object_progress_deployment.py \
  --output-root /root/autodl-tmp/phase/object_progress_deployment_refit_v3_full1443 \
  --oof-root /root/autodl-tmp/phase/object_progress_oof_5fold_seed17_v1 \
  --manifest /root/autodl-tmp/phase/owner_approved_training_manifest_v1.json \
  --canonical-root /root/autodl-tmp/phase/object_progress_canonical_1443_v1 \
  --sidecar-dir /root/autodl-tmp/phase/progress_belief/sidecar_v3_1443_canonical_v1 \
  --annotation-approval-report /root/autodl-tmp/phase/agent_assisted_113_v2_items/annotation_approval_report.json \
  --libero-root /root/autodl-tmp/slotvla_project/datasets/libero-plus \
  --libero-plus-index /root/autodl-tmp/slotvla_project/openpi/assets/libero_plus/index.json \
  --formal-evidence /root/autodl-tmp/phase/object_progress_action_runs/evidence/oof_full35k_seed42_v1.jsonl \
  --formal-checkpoint-root /root/autodl-tmp/phase/object_progress_action_runs/object_phase_pi05_libero_matched_flow/oof_full35k_seed42_v1 \
  --torch-python "$TORCH_PY" \
  --jax-python "$JAX_PY" \
  --workers 0
```

Refit 主驱动：`/root/autodl-tmp/phase/unified_architecture_worktree/scripts/refit_object_progress_deployment.py`

## 7. 推理与 LIBERO rollout

### 7.1 图像方向契约：必须保持

这是复现 390/400 的关键条件：

1. rollout client 先对 LIBERO 原图执行 `[::-1, ::-1]`，得到 canonical OpenPI orientation。
2. client **不要**传 `--horizontal-flip-input`。
3. deployment server 必须传 `--action-input-orientation canonical_unflipped`，动作策略图像分支不再额外水平翻转。
4. Object-Progress 的 history/detector/query 分支仍在 server 内部执行一次水平翻转，以匹配其训练资产；不要删除该变换。

早期 `6/400` 或 `0/50` 的运行使用了错误的 action-branch orientation，不能用来判断 checkpoint 34999 本身失效。

### 7.2 启动 deployment server

公共环境变量：

```bash
WORKTREE=/root/autodl-tmp/phase/unified_architecture_worktree
JAX_PY=/root/autodl-tmp/slotvla_project/openpi/.venv/bin/python
TORCH_PY=/root/autodl-tmp/slotvla_project/slot-vla/.venv/bin/python
MANIFEST=/root/autodl-tmp/phase/object_progress_deployment_refit_v3_full1443/deployment_manifest.json
CHECKPOINT=/root/autodl-tmp/phase/object_progress_action_runs/object_phase_pi05_libero_matched_flow/oof_full35k_seed42_v1/34999
WORKER_DIR=/root/autodl-tmp/phase/object_progress_deployment_refit_v3_full1443/worker

cd "$WORKTREE"
```

GPU 0 / port 8440：

```bash
CUDA_VISIBLE_DEVICES=0 "$JAX_PY" scripts/serve_object_progress_deployment.py \
  --deployment-manifest "$MANIFEST" \
  --checkpoint-dir "$CHECKPOINT" \
  --torch-python "$TORCH_PY" \
  --torch-worker scripts/object_progress_torch_worker.py \
  --worker-dir "$WORKER_DIR" \
  --base-config pi05_libero \
  --host 127.0.0.1 \
  --port 8440 \
  --torch-device cuda:0 \
  --action-input-orientation canonical_unflipped
```

GPU 1 / port 8441：

```bash
CUDA_VISIBLE_DEVICES=1 "$JAX_PY" scripts/serve_object_progress_deployment.py \
  --deployment-manifest "$MANIFEST" \
  --checkpoint-dir "$CHECKPOINT" \
  --torch-python "$TORCH_PY" \
  --torch-worker scripts/object_progress_torch_worker.py \
  --worker-dir "$WORKER_DIR" \
  --base-config pi05_libero \
  --host 127.0.0.1 \
  --port 8441 \
  --torch-device cuda:0 \
  --action-input-orientation canonical_unflipped
```

`CUDA_VISIBLE_DEVICES=1` 后，该进程看到的唯一 GPU 仍编号为 `cuda:0`，因此第二个命令中的 `--torch-device` 也应为 `cuda:0`。

### 7.3 运行一个完整 suite

以下是 `libero_spatial` 的实际命令形态：

```bash
RUN_ROOT=/root/autodl-tmp/phase/object_progress_action_runs/libero_400_35k_action_unflipped_20260727_v1

"$JAX_PY" examples/libero/stage3e_rollout_client.py \
  --host 127.0.0.1 \
  --port 8440 \
  --condition object_progress_35k_action_unflipped_10case \
  --deployment-manifest "$MANIFEST" \
  --client-mode object_progress_online_v2 \
  --output-dir "$RUN_ROOT/libero_spatial" \
  --suite libero_spatial \
  --task-start 0 \
  --task-stop 10 \
  --initial-state-start 0 \
  --initial-state-stop 10 \
  --seed 7 \
  --wait-steps 10 \
  --replan-steps 5
```

其余套件只替换 `--suite`、`--output-dir` 和可用 server port：

| Suite | 推荐 port | 最大 policy steps |
|---|---:|---:|
| `libero_spatial` | 8440 | 220 |
| `libero_object` | 8441 | 280 |
| `libero_goal` | 8440 | 300 |
| `libero_10` | 8441 | 520 |

四个 suite 均保持 `task 0:10`、`initial state 0:10`、seed 7、wait 10、replan 5。不要在 client 命令中加入 `--horizontal-flip-input`。

核心推理代码：

- `/root/autodl-tmp/phase/unified_architecture_worktree/scripts/serve_object_progress_deployment.py`
- `/root/autodl-tmp/phase/unified_architecture_worktree/scripts/object_progress_torch_worker.py`
- `/root/autodl-tmp/phase/unified_architecture_worktree/examples/libero/stage3e_rollout_client.py`
- `/root/autodl-tmp/phase/unified_architecture_worktree/src/openpi/policies/object_progress_online.py`

## 8. 评测协议

| 项目 | 固定值 |
|---|---|
| suites | `libero_spatial`, `libero_object`, `libero_goal`, `libero_10` |
| tasks per suite | 10 |
| initial states per task | 10 |
| total episodes | 400 |
| seed | 7 |
| wait steps | 10 |
| replan steps | 5 |
| noise | `stage3e_matched_noise_v1` |
| client horizontal flip | false |
| client mode | `object_progress_online_v2` |
| action input orientation | `canonical_unflipped` |

评测的关键证据不是只有汇总成功率。每个 `initial_XX.json` 同时记录 initial-state hash、每次 query 的 noise hash、动作序列 hash、执行步数、协议和 deployment identity，可用于逐 episode 配对审计。

## 9. 关键产物索引

| 类型 | 路径 |
|---|---|
| 审定训练 manifest | `/root/autodl-tmp/phase/owner_approved_training_manifest_v1.json` |
| canonical 数据 | `/root/autodl-tmp/phase/object_progress_canonical_1443_v1` |
| canonical label sidecar | `/root/autodl-tmp/phase/progress_belief/sidecar_v3_1443_canonical_v1` |
| OOF 根目录 | `/root/autodl-tmp/phase/object_progress_oof_5fold_seed17_v1` |
| action-training OOF sidecar | `/root/autodl-tmp/phase/object_progress_oof_5fold_seed17_v1/action_sidecar_oof` |
| 35k checkpoint | `/root/autodl-tmp/phase/object_progress_action_runs/object_phase_pi05_libero_matched_flow/oof_full35k_seed42_v1/34999` |
| 35k training evidence | `/root/autodl-tmp/phase/object_progress_action_runs/evidence/oof_full35k_seed42_v1.jsonl` |
| full-1443 deployment refit | `/root/autodl-tmp/phase/object_progress_deployment_refit_v3_full1443` |
| deployment manifest | `/root/autodl-tmp/phase/object_progress_deployment_refit_v3_full1443/deployment_manifest.json` |
| 390/400 rollout | `/root/autodl-tmp/phase/object_progress_action_runs/libero_400_35k_action_unflipped_20260727_v1` |
| 388/400 official baseline | `/root/autodl-tmp/phase/object_progress_action_runs/libero_baseline_official_v1` |
| baseline audit | `/root/autodl-tmp/phase/object_progress_action_runs/libero_baseline_official_v1/baseline_400_audit.json` |
| OpenPI worktree | `/root/autodl-tmp/phase/unified_architecture_worktree` |

## 10. 当前仍需固化的复现事项

1. 将本次成功所依赖的 orientation 修复提交到 Git，并记录最终 commit；当前仅有 rollout code fingerprint，worktree 仍为 dirty。
2. 保留 `deployment_manifest.json`、35k checkpoint、training evidence 和逐 episode report，四者共同定义本次结果，不能只保留 checkpoint。
3. 如需对外宣称统计意义上的提升，应扩大独立初始状态或 seed，并预先固定评测协议；当前 McNemar 检验不支持“显著优于 pi0.5”的结论。
4. 对外表格应注明这是每任务 10 个初始状态、共 400 回合的 matched-noise 配对协议，不能与不同状态数、不同噪声或不同步数预算的结果直接比较。

