# Object-Progress 35k 的 RTX 4090 推理显存可行性验证

> 日期：2026-07-28  
> 目标模型：`object_phase_pi05_libero_matched_flow / oof_full35k_seed42_v1 / 34999`  
> 目标问题：当前在线 Object-Progress 部署链路能否在 24 GB RTX 4090 上运行，以及 history SigLIP micro-batch 是否能降低峰值显存。

## 1. 实验结论

本次实验支持以下结论：

1. 当前 Object-Progress 35k 的 **batch-8 history 原实现通过了约 20.4 GB JAX allocator 上限测试**。
2. 正式 deployment server、batch-8 history、动作推理和真实 Torch Object-Progress worker 同时运行时，`nvidia-smi` 采样到的两进程合计峰值为 **20,898 MiB**。
3. 典型 RTX 4090 报告总显存约为 `24,564 MiB`。按容量直接比较，本次完整链路峰值仍有约 **3,666 MiB** 余量。
4. 因此，“当前模型必然无法在 4090 上运行”的判断不成立；本次结果已经较强地验证了 **4090 容量可行性**。
5. 但本实验是在 RTX PRO 6000 Blackwell 98 GB 卡上使用受限 JAX allocator 模拟容量，并不是实体 RTX 4090 测试。不同 GPU 架构、CUDA kernel workspace、驱动和显示进程仍可能改变边界，因此不能写成“已完成 4090 硬件认证”。
6. 简单把 history SigLIP 从 batch 8 改成 micro-batch 2/1 **没有降低当前 JAX 峰值**。micro-batch 2 在宽限额下比 batch 8 多约 228 MB，micro-batch 1 多约 835 MB；在更紧的约 20.4 GB 池中二者都 OOM，而 batch 8 通过。
7. micro-batch 2 的输出与 batch 8 完全一致，但稳态 history 编码时间约为 batch 8 的 3 倍。micro-batch 1 更慢，并出现 batch-shape 相关的小数值差异。

当前最合理的工程判断是：

- **先在实体 4090 上直接测试当前 batch-8 实现，不要先改网络。**
- 若还需要优化，优先实现“缓存历史 embedding、每步只编码新增 base/wrist 帧”，而不是简单循环执行 8 次 micro-batch。
- 缓存版本仍需单独测显存和数值一致性；本次实验没有证明缓存方案的具体峰值。

---

## 2. 背景与待验证假设

当前在线链路额外执行：

```python
base_tokens, base_pooled = _embed_images(model, base)    # batch=8
_, wrist_pooled = _embed_images(model, wrist)           # batch=8
```

代码位置：

`/root/autodl-tmp/phase/unified_architecture_worktree/src/openpi/policies/object_progress_online.py`

与原生 pi0.5 相比，它没有复制第二套 SigLIP 参数，但增加了：

- 两个 batch-8 SigLIP 前向。
- history encoder 对应的 XLA executable。
- history activation/operator workspace。
- action inference 与 history inference 两条编译路径的 allocator 压力。
- 额外的 Torch detector/query worker。

此前 98 GB GPU 上看到约 32.63 GiB 的 JAX 高水位，不能直接等同于模型权重，也不能直接推导 24 GB 卡必然 OOM。本实验通过独立冷进程和显式 allocator 上限验证该问题。

---

## 3. 实验环境

| 项目 | 值 |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition |
| GPU 总显存 | 97,887 MiB |
| Driver | 580.95.05 |
| JAX / jaxlib | 0.5.3 / 0.5.3 |
| OpenPI worktree commit | `e8c1add1b9599aa0eb940ad52094e71a10f10802` |
| 原生 checkpoint | `/root/autodl-tmp/slotvla_project/checkpoints/pi05_libero` |
| Object-Progress checkpoint | `/root/autodl-tmp/phase/object_progress_action_runs/object_phase_pi05_libero_matched_flow/oof_full35k_seed42_v1/34999` |
| Object-Progress checkpoint tree SHA-256 | `f0db98c1b6b2d193d0e9a19dc7580dc78f5d499ccfadad006a30126f0b4c1774` |

实验期间 worktree 已有未提交的 orientation/rollout 相关修改。它们属于当前成功评测口径，本实验没有修改这些生产文件；只新增了独立 benchmark 脚本。

benchmark 脚本：

`/root/autodl-tmp/phase/unified_architecture_worktree/scripts/benchmark_object_progress_inference_memory.py`

- 测量执行时脚本 SHA-256：`06e4fc1c73093654ead60a9fb37c988d7e77c0ae8d584f20bc52c19205308817`
- 当前脚本 SHA-256：`69db2c96bf77a7e9e7e02fe7ea678e8f8c78e1b1a0b1692a8ace988687a21a82`

两者的测量逻辑相同；实验后仅把 micro-batch 等价性报告状态从含糊的 `PASS` 改成 `EXACT` / `NUMERICAL_DIFFERENCE`，没有改变模型调用和显存统计逻辑。

---

## 4. 实验设计

### 4.1 四个冷启动 arm

每个 arm 在独立 Python 进程中重新加载 checkpoint，避免前一个 arm 的 allocator、XLA executable 和高水位污染后一个 arm。

| arm | checkpoint | 执行路径 |
|---|---|---|
| `native` | 官方 pi0.5 LIBERO | 当前双图 observation → action inference |
| `history_batch8` | Object-Progress 35k | base batch 8 + wrist batch 8 history → conditioned action inference |
| `history_microbatch2` | Object-Progress 35k | base/wrist 分别按 batch 2 循环 → conditioned action inference |
| `history_microbatch1` | Object-Progress 35k | base/wrist 分别按 batch 1 循环 → conditioned action inference |

每个 arm：

- 使用相同 seed 的 synthetic `uint8 [256,256,3]` 图像。
- 使用相同 8 帧双相机 history。
- 使用相同 state、prompt 和固定 action noise。
- history 与 action 均调用两次，第一次包含 XLA compile，第二次作为稳态时间参考。
- 记录 JAX `bytes_limit`、`bytes_in_use`、`peak_bytes_in_use`。
- 父进程以约 50 ms 间隔采样子进程的 `nvidia-smi used_memory`。
- batch-8 与 micro-batch 保存 history 输出，并比较 `visual_history` 和 `patch_tokens`。

### 4.2 两档 allocator 上限

测试卡有 97,887 MiB，因此使用以下 host-side fraction 构造目标内存池：

| host 环境变量 | JAX `bytes_limit` | 用途 |
|---|---:|---|
| `XLA_PYTHON_CLIENT_MEM_FRACTION=0.235` | 23,963,909,100 bytes，约 22.32 GiB | 约 23 GB 宽限额测试 |
| `XLA_PYTHON_CLIENT_MEM_FRACTION=0.20` | 20,394,816,611 bytes，约 18.99 GiB | 更紧的 4090 共存预算测试 |

两档均设置：

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=true
```

这使 BFC pool 成为显式边界。`nvidia-smi` 会显示整个预分配池，因此判断算子实际高水位时使用 JAX `peak_bytes_in_use`；判断 JAX 与 Torch 是否能在物理显存中共存时使用两进程 `nvidia-smi` 合计值。

注意：`MEM_FRACTION` 是当前 GPU 总显存的比例。本文的 `0.20` 只适用于这张 98 GB 测试卡。搬到 24 GB RTX 4090 后，`0.20` 只会得到约 4.8 GB，必然不够；4090 的等效起点约为 `0.82`。

### 4.3 完整在线链路

在更紧的约 20.4 GB JAX 池下启动正式：

```text
serve_object_progress_deployment.py
  + checkpoint 34999
  + SigLIP history batch 8
  + deployment-refit Torch worker
  + matched-noise action inference
```

随后通过正式 websocket 和 `object_progress_online_v2` client protocol 发送一个完整请求。请求包含双相机图像、8-D state、history、任务 prompt 和 matched rollout key；worker 实际生成 phase/roles/slots，动作策略返回 `[10,7]` action chunk。

---

## 5. 约 23 GB JAX 上限结果

所有 arm 均通过。

| arm | 状态 | JAX peak bytes | JAX peak GiB | 稳态 history | 稳态 action |
|---|---:|---:|---:|---:|---:|
| 原生 pi0.5 | PASS | 6,906,292,992 | 6.43 | 不适用 | 62.5 ms |
| history batch 8 | PASS | 20,191,107,328 | 18.81 | 45.8 ms | 73.6 ms |
| history micro-batch 2 | PASS | 20,419,275,520 | 19.02 | 135.8 ms | 64.6 ms |
| history micro-batch 1 | PASS | 21,026,056,960 | 19.58 | 248.8 ms | 71.1 ms |

这组数据验证了：

- 当前 batch-8 Object-Progress JAX 路径不需要 32.63 GiB 的不可压缩模型内存。
- allocator 实际峰值约为 18.81 GiB；此前 32.63 GiB 更符合动态 allocator 历史高水位/缓存/碎片，而非当前一次冷启动的必要峰值。
- 原生 pi0.5 实际峰值约为 6.43 GiB，与 OpenPI 官方“推理 >8 GB”的口径一致。

### 5.1 Micro-batch 数值对比

| arm | `visual_history` | `patch_tokens` | 判断 |
|---|---|---|---|
| micro-batch 2 | exact，max abs error 0 | exact，max abs error 0 | 与 batch 8 数值完全一致 |
| micro-batch 1 | max abs error 0.125 | max abs error 2.0 | 存在 batch-shape kernel 数值差异 |

micro-batch 1 的平均绝对误差较小，但不能称为 bit-exact，也未验证下游 query/action 输出完全不变。

---

## 6. 约 20.4 GB JAX 上限边界结果

| arm | 状态 | peak/failure bytes | 与 pool 的关系 |
|---|---:|---:|---|
| 原生 pi0.5 | PASS | 6,906,292,992 | 余量充分 |
| history batch 8 | PASS | 20,245,894,656 | 距上限约 148.9 MB |
| history micro-batch 2 | OOM | 20,378,971,904 | 再申请 18 MiB 失败 |
| history micro-batch 1 | OOM | 20,382,226,944 | 再申请 18 MiB 失败 |

batch-8 在紧限额下触发了 XLA rematerialization，峰值略高于宽限额实验，但仍完成 history 和 action 两次调用，稳态时间为：

```text
history batch 8: 49.8 ms
action inference: 68.2 ms
```

这组边界实验反驳了“micro-batch 必然降低峰值”的假设。当前实现中，micro-batch 的不同 shape executable、持久 buffer 或 allocator 布局造成的总压力没有下降。实验只证明结果，不对具体 XLA 内部原因作确定归因。

---

## 7. 完整 JAX + Torch 在线请求

更紧的约 20.4 GB JAX 池下，正式 server 和 worker 同时运行结果：

| 进程 | `nvidia-smi` 峰值 |
|---|---:|
| JAX pi0.5 + history encoder | 20,106 MiB |
| Torch detector/query worker | 792 MiB |
| 同一采样时刻合计峰值 | **20,898 MiB** |

在线请求结果：

```text
status: PASS
action shape: [10, 7]
action finite: true
object_progress_state: episode/request identity 正确
phase/role/slot summary: 正常返回
matched noise SHA-256: 正常返回
```

首次完整请求耗时 `26.56 s`，包含首次 history/action XLA compile，不代表稳态控制延迟。稳态分段时间见上一节。

与典型 RTX 4090 的 `24,564 MiB` 比较：

```text
24,564 MiB - 20,898 MiB = 3,666 MiB
```

这个余量可以覆盖一定程度的 CUDA context/driver 差异，但不能覆盖所有 GPU 架构差异，因此结论是“较强可行性证据”，不是实体卡认证。

---

## 8. 对 4090 部署的直接建议

### 8.1 首次实体 4090 测试

建议从以下环境开始：

```bash
export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE=true
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.82
```

`0.82` 是为了在约 24 GB 设备上得到接近本实验 `20,106 MiB` 的 JAX 进程 reservation，同时给约 792 MiB Torch worker 和系统留出余量。不同驱动下应以启动后 JAX 报告的 `bytes_limit` 和 `nvidia-smi` 为准，不把 `0.82` 当作跨机器绝对常量。

如果显存边界仍不稳定，可以在实体 4090 上依次尝试 `0.81`、`0.80`，但本实验中约 20.4 GB pool 只剩约 149 MB allocator 余量，继续降低很可能 OOM。不要误填 host 实验使用的 `0.20`。

### 8.2 上线前预热

机器人开始运动前完成：

1. 启动正式 JAX server 和 Torch worker。
2. 用与真实部署相同 shape 的 8 帧双相机 history 做一次请求。
3. 检查 action `[10,7]`、phase/role/slot 和 matched-noise/provenance。
4. 记录 JAX `bytes_limit`、JAX peak 和两进程 `nvidia-smi`。
5. 预热完成后再允许动作下发，避免把 20–30 秒首次 compile 延迟带入控制回路。

### 8.3 实体 4090 验收门

至少满足：

- 正式 server + worker 冷启动成功。
- 连续多个 episode 和不同 prompt 不触发新 shape OOM。
- 运行不少于 100 次在线 query，显存不持续增长。
- 总显存峰值留有至少约 1 GiB 工程余量；若 GPU 同时负责显示，应留更多。
- action、phase、roles、slots 与 98 GB 参考运行在允许误差内。
- timeout、worker reset 和 episode reset 后显存不持续增长。

### 8.4 后续优化优先级

1. 缓存每一帧的 base/wrist pooled embedding，每步只编码新增帧。
2. 当前 base 的 patch tokens 同样只对新增 current base 计算。
3. 固定 shape 的 ring buffer，避免因 history 有效长度变化重新编译。
4. 将缓存版本与 batch-8 输出做逐字段数值对比。
5. 重跑本报告相同的 23 GB、20.4 GB 和完整 worker 共存测试。

简单 micro-batch 1/2 不应作为当前默认优化，因为本次证据显示它更慢且不省峰值。

---

## 9. 复现命令

### 9.1 约 23 GB JAX 上限

```bash
cd /root/autodl-tmp/phase/unified_architecture_worktree

/root/autodl-tmp/slotvla_project/openpi/.venv/bin/python \
  scripts/benchmark_object_progress_inference_memory.py \
  --arm all \
  --output-dir /root/autodl-tmp/phase/object_progress_memory_benchmark_23gb_20260728_v1 \
  --memory-fraction 0.235 \
  --repeats 2 \
  --poll-seconds 0.05
```

### 9.2 约 20.4 GB JAX 边界

```bash
cd /root/autodl-tmp/phase/unified_architecture_worktree

/root/autodl-tmp/slotvla_project/openpi/.venv/bin/python \
  scripts/benchmark_object_progress_inference_memory.py \
  --arm all \
  --output-dir /root/autodl-tmp/phase/object_progress_memory_benchmark_20gb_20260728_v1 \
  --memory-fraction 0.20 \
  --repeats 2 \
  --poll-seconds 0.05
```

第二条命令整体返回 FAIL 是预期结果，因为 micro-batch 1/2 被边界实验故意压到 OOM；其中 `native` 和 `history_batch8` arm 为 PASS。

---

## 10. 原始结果与审计文件

### 10.1 约 23 GB 结果

- 根目录：`/root/autodl-tmp/phase/object_progress_memory_benchmark_23gb_20260728_v1`
- 汇总：`/root/autodl-tmp/phase/object_progress_memory_benchmark_23gb_20260728_v1/summary.json`
- summary SHA-256：`6b3b04cb32839d4adbc647665ab3c9143c49aef644b53725b565000e77f25b1f`
- 各 arm JSON：同目录下 `native.json`、`history_batch8.json`、`history_microbatch2.json`、`history_microbatch1.json`
- 数值对比数组：同目录下 `*_history_outputs.npz`

### 10.2 约 20.4 GB 结果

- 根目录：`/root/autodl-tmp/phase/object_progress_memory_benchmark_20gb_20260728_v1`
- 汇总：`/root/autodl-tmp/phase/object_progress_memory_benchmark_20gb_20260728_v1/summary.json`
- summary SHA-256：`67df39747d5ee7686e3d9545eb483d87070788413f7b33531f5b663eb60814e1`

### 10.3 完整在线链路

- client 结果：`/root/autodl-tmp/phase/object_progress_memory_benchmark_20gb_20260728_v1/full_online/client_result.json`
- client 结果 SHA-256：`58000a27af557dec3b0ec4b52cbcb0bfae24e1df7b84b397b6df54f04a924763`
- GPU 采样：`/root/autodl-tmp/phase/object_progress_memory_benchmark_20gb_20260728_v1/full_online/gpu_samples.txt`
- GPU 采样 SHA-256：`5340395ba15eeb939a618134a31578b8043ae1cf2418dfc0631e9d3b980b2e2b`
- server 日志：`/root/autodl-tmp/phase/object_progress_memory_benchmark_20gb_20260728_v1/full_online/server.log`

---

## 11. 最终判断边界

可以据此表述：

> Object-Progress 35k 的当前 batch-8 在线实现已经在约 20.4 GB JAX allocator 上限下完成冷启动、history 编码和动作推理；正式 Torch worker 共存时总进程峰值为 20,898 MiB。因此 24 GB RTX 4090 运行该模型具有较强可行性，之前 32.63 GiB 的高水位不能视为模型的硬性显存需求。

暂时不能表述：

> 已经在实体 RTX 4090 上完成长期稳定性认证。

还需要一张实际 4090 按第 8 节执行冷启动、100 次以上 query 和多 episode reset soak test，才能关闭硬件差异这一项残余风险。
