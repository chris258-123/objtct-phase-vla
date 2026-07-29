# 换机迁移：Object-Progress 35k

本仓库只保存代码、文本实验记录和小型 JSON；**不保存 checkpoint、数据集、`.npy/.npz`、视频或运行中的 trace**。因此迁移由两部分组成：clone 代码仓库，再从私有存储/旧机器复制同一套 artifacts。

## 1. Clone 与环境

```bash
git clone --recurse-submodules git@github.com:chris258-123/objtct-phase-vla.git
cd objtct-phase-vla
./scripts/setup_object_progress_machine.sh
cp configs/object_progress.env.example configs/object_progress.env  # setup 未自动创建时
$EDITOR configs/object_progress.env
```

`setup_object_progress_machine.sh` 固定使用 `uv.lock` 建立 Python 环境并初始化 `third_party/libero`。若 Torch 必须使用与 JAX 不同的 CUDA 环境，在 `configs/object_progress.env` 中将 `TORCH_PYTHON` 指向那个解释器。

## 2. 必须从私有 artifact 存储恢复的目录

建议将下列对象恢复到一个不在 Git checkout 内的 `ARTIFACT_ROOT`，然后按 `configs/object_progress.env` 填写路径。

| 环境变量 | 必需内容 |
|---|---|
| `PI05_LIBERO_CHECKPOINT` | 官方 `pi05_libero` checkpoint，包含 `params/` 与 `assets/` |
| `LIBERO_PLUS_ROOT` / `LIBERO_PLUS_INDEX` | LIBERO+ 原始数据与其 index |
| `OBJECT_PROGRESS_CHECKPOINT` | 35k action checkpoint，正式 step 为 `34999` |
| `OBJECT_PROGRESS_DEPLOYMENT` | `deployment_refit_v3_full1443`：query、detector、reports、deployment manifest |
| `OBJECT_PROGRESS_CANONICAL_ROOT` | canonical 1443 的 `proprio_dataset.npz` 与 `features_pi05/` |
| `OBJECT_PROGRESS_SIDECAR` | `sidecar_v3_1443_canonical_v1` 标签 sidecar |
| `OBJECT_PROGRESS_OOF_ROOT` | 5-fold OOF 结果，包含 `action_sidecar_oof/`、`query_index_oof/` |
| `OBJECT_PROGRESS_ANNOTATION_REPORT` | `annotation_approval_report.json` |

正式 35k 数据是 **LIBERO+ + 1,443 条 episode 的 phase/object-progress 标签 + OOF action sidecar**。它不是后续 1,683 episode Phase Token 路线的数据集。

## 3. 路径检查、训练与推理

```bash
source configs/object_progress.env
$JAX_PYTHON scripts/validate_object_progress_setup.py --mode train
./scripts/train_object_progress_35k.sh

# 一个终端启动 server；另一个终端运行 400-case benchmark。
./scripts/serve_object_progress_release.sh
./scripts/run_object_progress_35k_rollout.sh
```

`run_object_progress_35k_rollout.sh` 固定正式比较口径：4 suites × 10 tasks × 10 initial states、seed 7、wait 10、action horizon 10、replan 5、matched noise、canonical-unflipped action input。输出写到 `RUN_ROOT`，不会污染 Git。

部署 manifest 保存的是原机器的绝对 artifact/runtime 路径，作为历史 35k release identity 保留。迁移 launcher 通过新的环境变量给 server 提供实际文件路径，并跳过该 manifest 中的机器路径检查；不要将其误解为在新机器上重新生成的 deployment refit。若要重新训练/重新 refit，则以当前 checkout 和新的 artifact 根目录运行相应构建脚本，并产生一个新的实验目录。

## 4. 版本分支

- `main`：当前正式 Object-Progress 35k 路线；400-case 结果为 390/400，比较对象为官方 pi0.5 388/400。
- `experiment/por`：Object-addressed progress / POR 早期路线。
- `experiment/phase-action-conditioning`：Phase-only、Phase MoE、Phase Token 研究快照。
- `experiment/torfa`：TORFA 路线。
- `experiment/sif`：SIF gated residual 路线。
- `experiment/action-horizon-h12`：H12/R8 探索；不属于 390/400 的正式口径。

`experiments/` 只包含已经结束的文本日志与 JSON 归档；正在写入的 rollout 不会被提交。
