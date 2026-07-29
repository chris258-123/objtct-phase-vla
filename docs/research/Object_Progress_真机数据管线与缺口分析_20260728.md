# Object-Progress / Phase 真机数据管线与缺口分析

> 日期：2026-07-28  
> 适用项目：OpenPI / pi0.5 + LIBERO+ + Phase Token + Object-Progress  
> 当前目标：在不破坏现有仿真训练和评测链路的前提下，建立可审计、可复现、可安全部署的真机数据管线。

## 1. 结论先行

当前项目已经具备一条较完整的**仿真数据到条件动作模型**的链路，包括 LIBERO+ 数据读取、episode 级 manifest、Phase 标注与 Phase Query、Object-Progress 的检测/slot/跟踪/query、5-fold OOF 预测、action sidecar、冻结基座训练、部署 refit，以及在线推理所需的 8 帧历史输入。

但它还不是一条真机数据管线。当前最关键的缺口不是再增加一个模型模块，而是补齐以下 P0 基础设施：

1. 真机原始数据记录器，以及不可变的 raw episode 格式。
2. 相机内外参、图像朝向、机器人坐标系和软件版本的 calibration manifest。
3. 真机 state/action 与当前 pi0.5 输入输出之间的显式适配器。
4. 相机、机器人状态、控制命令之间的时间同步与偏差审计。
5. 同时记录 commanded action 与 measured/executed action。
6. 真机数据的 episode 级切分、独立归一化统计、OOF 条件预测和发布 manifest。
7. 安全事件、人工接管、失败原因、成功判定和正式真机评测协议。

建议采用三层数据架构：

```text
不可变原始采集层 raw
        ↓ 校准、同步、清洗、语义适配
机器人无关标准层 canonical
        ↓ 检测、slot、track、phase/progress query、OOF
训练/评测发布层 release + sidecars
```

不要把真机原始信号直接伪装成 LIBERO 数值。即使 state 恰好是 8 维、action 恰好是 7 维，只要坐标系、单位、动作定义或控制周期不同，直接复用 LIBERO normalization 和 action transform 都会产生错误。

---

## 2. 当前已经有什么

### 2.1 LIBERO+ 原始训练数据

当前 LIBERO+ 数据位于：

- 数据根目录：`/root/autodl-tmp/slotvla_project/datasets/libero-plus`
- 数据索引：`/root/autodl-tmp/slotvla_project/openpi/assets/libero_plus/index.json`
- 训练读取器：`/root/autodl-tmp/phase/unified_architecture_worktree/src/openpi/training/libero_plus.py`
- policy transform：`/root/autodl-tmp/phase/unified_architecture_worktree/src/openpi/policies/libero_policy.py`

已核实的数据规模：

| 项目 | 数量 |
|---|---:|
| episode | 1,683 |
| 原始 frame | 287,283 |
| action-eligible row | 272,136 |
| task group | 40 |
| action horizon | 10 |

`action-eligible row` 少于原始 frame，是因为每个 episode 的最后 9 帧无法组成长度为 10 的完整 action chunk。

原始 HDF5 主要字段：

```text
actions                    [T, 7] float64
obs/agentview_rgb           [T, 256, 256, 3] uint8
obs/eye_in_hand_rgb         [T, 256, 256, 3] uint8
obs/agentview_depth         [T, 256, 256] uint8
obs/eye_in_hand_depth       [T, 256, 256] uint8
obs/agentview_seg           [T, 256, 256] uint8
obs/eye_in_hand_seg         [T, 256, 256] uint8
obs/ee_states               [T, 6] float64
obs/gripper_states          [T, 2] float64
obs/joint_states            [T, 7] float64
dones                       [T]
rewards                     [T]
```

当前送入策略的数据约定是：

```python
state = concat(ee_states[6], gripper_states[2])  # [8]
actions = actions[t:t + 10]                     # [10, 7]
```

### 2.2 当前策略和在线 Object-Progress 输入契约

普通策略输入：

| 字段 | 当前契约 |
|---|---|
| base RGB | HWC、`uint8` |
| wrist RGB | HWC、`uint8` |
| state | 8-D |
| prompt | 非空自然语言指令 |
| 模型 action horizon | 10 |
| 当前 LIBERO 执行动作 | 取 action 的前 7 维 |

Object-Progress 在线条件还需要：

```text
history/base                  [8, 256, 256, 3] uint8
history/wrist                 [8, 256, 256, 3] uint8
history/state                 [8, 8]
history/valid                 [8] bool
previous_action_executed      [7]
```

对应实现：

- 在线策略：`/root/autodl-tmp/phase/unified_architecture_worktree/src/openpi/policies/object_progress_online.py`
- 在线训练接口：`/root/autodl-tmp/phase/unified_architecture_worktree/src/openpi/training/object_progress_online.py`
- LIBERO rollout client：`/root/autodl-tmp/phase/unified_architecture_worktree/examples/libero/stage3e_rollout_client.py`

roles、slots、track 和 progress/phase 条件由 detector/query worker 在线生成。这个接口可以保留，但真机必须向它提供语义一致的历史帧、状态和“上一条实际执行动作”。

### 2.3 Object-Progress 35k 数据管线

已有资产：

| 环节 | 路径 |
|---|---|
| owner-approved 1,443 episode manifest | `/root/autodl-tmp/phase/owner_approved_training_manifest_v1.json` |
| canonical 数据 | `/root/autodl-tmp/phase/object_progress_canonical_1443_v1` |
| canonical label/sidecar | `/root/autodl-tmp/phase/progress_belief/sidecar_v3_1443_canonical_v1` |
| 5-fold OOF | `/root/autodl-tmp/phase/object_progress_oof_5fold_seed17_v1` |
| OOF action sidecar | `/root/autodl-tmp/phase/object_progress_oof_5fold_seed17_v1/action_sidecar_oof` |
| 35k checkpoint | `/root/autodl-tmp/phase/object_progress_action_runs/object_phase_pi05_libero_matched_flow/oof_full35k_seed42_v1/34999` |
| full-data deployment refit | `/root/autodl-tmp/phase/object_progress_deployment_refit_v3_full1443` |
| 完整复现记录 | `/root/autodl-tmp/research/papers/Object_Progress_35k_模型架构与复现记录_20260727.md` |

这部分可复用的方法论和代码思路包括：

- 经审批的 episode manifest 和内容 hash。
- episode 级数据切分。
- detector/proposal、SigLIP slot、因果 tracking。
- progress query index 和标签 sidecar。
- episode-grouped 5-fold OOF query prediction。
- action sidecar 与基础动作数据解耦。
- 冻结基座、只训练条件模块的证据记录。
- 全量数据 deployment refit。
- rollout identity 和 replay trace。

### 2.4 Phase full-1683 数据管线

已有资产：

| 环节 | 路径/状态 |
|---|---|
| full manifest | `/root/autodl-tmp/phase/runs/full_training_manifest_reannotated_1683_v2.json` |
| manifest report | `/root/autodl-tmp/phase/runs/full_training_manifest_reannotated_1683_v2.report.json` |
| episode split | 1,349 / 167 / 167 |
| Phase Query | `/root/autodl-tmp/phase/stage1/p4_full1683_v2/checkpoints/p4_query_t8_language_seed_42.pt` |
| Phase sidecars | `/root/autodl-tmp/phase/action_conditioning/full1683_v2/{raw,official}_{predicted,oracle,shuffled}` |
| Phase Token adapter | `/root/autodl-tmp/phase/action_conditioning/full1683_v2/formal_5k_seed42_oracle_heavy_v3/adapter_ema_step_5000.npz` |

可复用能力：

- 四阶段 phase vocabulary 和标注工具。
- predicted / oracle / shuffled 对照。
- Phase Query 训练与温度校准。
- Phase Token adapter 和离线验证方式。

需要注意：Phase 分支目前没有 Object-Progress 那种已经审计过的 OOF 完整链路。用于真机 action training 的 predicted phase 也必须按 episode 分组产生 OOF 结果，不能用在同一 episode 上训练过的 query 模型回填训练标签。

此外，Phase 与 Object-Progress 当前基于不同工作树/冻结基座开展过实验，不能仅凭模块名称相似就假设 checkpoint 可以互换。真机发布前要固定唯一的 base checkpoint hash。

### 2.5 OpenPI 中已有的真机参考能力

当前仓库不是从零开始：

- 小型自定义真机数据可参考 LeRobot 格式。
- 大型数据集可参考 RLDS。
- DROID 示例：`/root/autodl-tmp/phase/unified_architecture_worktree/examples/droid`
- ALOHA 真机示例：`/root/autodl-tmp/phase/unified_architecture_worktree/examples/aloha_real/README.md`
- 远端推理：`/root/autodl-tmp/phase/unified_architecture_worktree/docs/remote_inference.md`
- normalization 统计脚本：`/root/autodl-tmp/phase/unified_architecture_worktree/scripts/compute_norm_stats.py`

DROID 示例也明确体现了一个关键问题：其动作表示可为 7-D joint velocity 加 gripper，而当前 LIBERO policy 面向的是 7-D 笛卡尔风格动作。两者维度接近但语义不同，不能直接替换。

---

## 3. 现有能力、可复用程度与缺口矩阵

| 能力 | 当前状态 | 真机是否可直接使用 | 需要补充 |
|---|---|---:|---|
| 双 RGB 视觉输入 | 已有 base/wrist | 部分 | 相机驱动、同步、内外参、朝向 manifest |
| 8-D state | LIBERO 已有 | 否 | 真机 state adapter、坐标系、单位、范围测试 |
| 7-D action + horizon 10 | LIBERO 已有 | 否 | controller adapter、控制频率、动作语义、逆变换测试 |
| 8 帧因果 history | 已有 | 部分 | 真机 ring buffer、时间戳和 stale-frame 处理 |
| language prompt | 已有 | 是 | 任务模板、规范化 prompt 和版本 |
| episode manifest/hash | 已有 | 是 | 真机 source file、calibration、软件版本 hash |
| episode 级 split | 已有 | 是 | 加入场景/物体/站点/操作者 group 约束 |
| Phase 标注/Query | 仿真已有 | 部分 | 真机 vocabulary 映射、真机标注、OOF 预测 |
| Object role/slot/track | 仿真已有 | 部分 | 真机域 detector 验证、遮挡和反光失效集 |
| Progress Query | 仿真已有 | 部分 | 真机标注、域适配、episode-grouped OOF |
| action sidecar | 已有 | 是 | 增加 source/calibration/query checkpoint identity |
| normalization | 仅 LIBERO stats | 否 | 真机独立 state/action stats |
| remote inference | 框架已有 | 部分 | 时延预算、watchdog、断线和超时安全策略 |
| rollout trace | 仿真已有 | 部分 | 保存原始视频/关键帧，不能只留 image hash |
| 成功率评测 | LIBERO 已有 | 否 | 真机 reset、成功判定、盲评和 matched trial 协议 |
| 安全与接管 | 未形成数据规范 | 否 | e-stop、intervention、limit violation schema |
| raw-to-release 一键构建 | 未形成 | 否 | 编排脚本、阶段报告、失败即停止的质量门 |

---

## 4. 目标真机数据血缘

```mermaid
flowchart TD
    A[Teleoperation / Human Demonstration] --> B[Immutable Raw Episode]
    C[Robot and Camera Calibration] --> B
    B --> D[Raw Validation]
    D --> E[Time Synchronization]
    E --> F[Robot-specific State/Action Adapter]
    E --> G[Camera Orientation / Rectify / Resize]
    F --> H[Canonical Episode Dataset]
    G --> H
    H --> I[Episode-level Grouped Split]
    H --> J[Phase / Object / Progress Annotation]
    J --> K[Episode-grouped OOF Query Predictions]
    I --> K
    K --> L[Training Sidecars]
    H --> M[Real-robot Norm Stats]
    L --> N[Frozen-base Adapter Training]
    M --> N
    N --> O[Full-data Deployment Refit]
    O --> P[Shadow Mode]
    P --> Q[Safety-limited Canary Rollout]
    Q --> R[Frozen Formal Evaluation]
```

每一层都必须能够从 manifest 追溯到上一层的输入、代码版本、参数和 hash。raw 层不可修改；修复同步或标签时产生新的 canonical/release 版本，而不是覆盖旧数据。

---

## 5. 第一层：不可变真机原始采集格式

### 5.1 推荐目录结构

以下是建议新增的目录，不代表目前已经存在：

```text
/root/autodl-tmp/real_robot_data/
  raw/
    robot_manifest.json
    calibration/
      base_camera.json
      wrist_camera.json
      robot_frames.json
      controller.json
    episodes/
      episode_000001/
        episode.json
        timestamps.npz
        base_rgb.mp4
        wrist_rgb.mp4
        robot_state.npz
        actions_commanded.npz
        actions_executed.npz
        teleop_input.npz
        safety_events.jsonl
        operator_events.jsonl
        checksums.json
```

视频也可以保存成逐帧无损图像，但必须固定编码、颜色空间和 frame-to-timestamp 对应关系。若使用有损视频，应记录 codec 参数，并在采集后做完整解码检查。

### 5.2 `robot_manifest.json`

至少包含：

```json
{
  "schema_version": "real_raw_v1",
  "robot_id": "TO_BE_FILLED",
  "robot_model": "TO_BE_FILLED",
  "station_id": "TO_BE_FILLED",
  "controller_mode": "TO_BE_FILLED",
  "robot_software_version": "TO_BE_FILLED",
  "firmware_version": "TO_BE_FILLED",
  "nominal_control_hz": 0,
  "state_definition": "TO_BE_FILLED",
  "action_definition": "TO_BE_FILLED",
  "coordinate_frame_definition": "calibration/robot_frames.json",
  "calibration_fingerprint": "sha256:TO_BE_FILLED"
}
```

### 5.3 `episode.json`

每个 episode 至少记录：

```json
{
  "schema_version": "real_episode_v1",
  "episode_id": "episode_000001",
  "robot_id": "TO_BE_FILLED",
  "station_id": "TO_BE_FILLED",
  "operator_hash": "TO_BE_FILLED",
  "task_id": "TO_BE_FILLED",
  "task_instruction_raw": "TO_BE_FILLED",
  "task_prompt_normalized": "TO_BE_FILLED",
  "collection_start_timestamp_ns": 0,
  "control_hz": 0,
  "base_camera_hz": 0,
  "wrist_camera_hz": 0,
  "calibration_fingerprint": "sha256:TO_BE_FILLED",
  "initial_state_id": "TO_BE_FILLED",
  "scene_version": "TO_BE_FILLED",
  "object_set_version": "TO_BE_FILLED",
  "status": "success|failure|aborted",
  "termination_reason": "TO_BE_FILLED",
  "intervention_count": 0,
  "quality_flags": []
}
```

### 5.4 强制记录的数据流

| 数据流 | 必须内容 | 说明 |
|---|---|---|
| base RGB | 图像、单调时间戳、frame index | 固定相机或主视角 |
| wrist RGB | 图像、单调时间戳、frame index | 手眼相机 |
| joint state | position、velocity，建议增加 effort | 保留原始单位和 joint 名称 |
| end-effector state | pose、twist、frame ID | 不要只保存变换后的 6-D state |
| gripper state | position、velocity/force（若有） | 保存左右指或原始执行器量 |
| commanded action | 下发给控制器的原始命令 | 与模型动作分开 |
| executed/measured action | 实际运动反推或控制器反馈 | Object-Progress 的 previous action 应优先来自这里 |
| controller state | mode、sequence ID、accept/reject | 用于定位控制器丢包和限幅 |
| teleop input | 操作者设备原始输入 | 若数据由遥操作采集 |
| safety event | e-stop、碰撞、限位、超时 | 独立时间戳事件流 |
| operator event | 接管、暂停、重试、人工标记 | 不应混入成功 demonstration |

所有时间戳使用同一单调时钟域，或记录可验证的跨时钟映射。只记录文件写入时间不能满足同步要求。

### 5.5 原始采集质量门

每个 episode 采集完成后自动检查：

- 所有时间戳严格单调，无重复 frame ID。
- 视频能完整解码，帧数与 timestamp 数一致。
- state、commanded action、executed action 全部为有限值。
- 图像与最近 robot state 的偏差低于配置阈值。
- calibration fingerprint 存在且能解析到不可变校准文件。
- `status`、`termination_reason`、success label 均已填写。
- 每个文件都有 SHA-256；episode 目录生成后设为只读或对象存储锁定。
- 出现 e-stop、接管、控制超时的 episode 必须保留，但默认不能进入纯 imitation target。

同步阈值应由实际控制频率和相机频率确定，不能在不知道硬件参数时写死。第一轮采集必须先测量延迟分布，再冻结阈值。

---

## 6. 相机和坐标系契约

### 6.1 相机 manifest

每个相机记录：

```text
camera_serial
raw_encoding / color_space
native_width / native_height
camera_timestamp_source
optical_rotation
is_horizontally_mirrored
crop rectangle
resize interpolation
intrinsics + distortion
extrinsics and parent frame
final canonical transform
calibration timestamp
transform fingerprint
```

当前 LIBERO 成功推理使用的是特定仿真方向契约：client 先转成 OpenPI canonical orientation；action 分支走 `canonical_unflipped`；Object-Progress detector/query 历史分支内部再进行一次水平翻转。真机不能机械复用 LIBERO 的 `[::-1, ::-1]` 或 flip 逻辑。

真机接入时要用带文字和不对称标记的测试板做一次端到端测试，并保存：

1. 相机原始图。
2. canonical policy 输入图。
3. Object-Progress worker 实际收到的图。
4. detector 框和 slot 可视化结果。

只有四者朝向都经过人工确认后，才能冻结 camera transform fingerprint。

### 6.2 机器人坐标系

必须定义并版本化：

- `world` / `robot_base` / `end_effector` / `tool_center_point` / `camera_base` / `camera_wrist`。
- 所有位移的单位，推荐 canonical 使用米。
- 所有角度的单位，推荐 canonical 使用弧度。
- 旋转表示及转换顺序：rotation vector、Euler 或 quaternion。
- Euler 情况下的轴顺序、intrinsic/extrinsic 约定。
- gripper 开合方向、零点、范围和饱和值。
- action 是在 base frame、world frame 还是 tool frame 表达。

所有 SE(3) 变换都应使用经过测试的结构化变换库，不使用字段拼接或临时符号翻转。

---

## 7. 第二层：机器人无关 canonical episode

### 7.1 建议的标准行

为了最大程度复用当前模型，第一版 canonical row 建议包含：

```text
sample_id
episode_id
step_index
timestamp_ns
prompt
observation/image                 uint8   [256, 256, 3]
observation/wrist_image           uint8   [256, 256, 3]
observation/state                 float32 [state_dim]
actions_commanded                 float32 [10, action_dim]
actions_executed                  float32 [10, action_dim]
history/base                      uint8   [8, 256, 256, 3]
history/wrist                     uint8   [8, 256, 256, 3]
history/state                     float32 [8, state_dim]
history/valid                     bool    [8]
previous_action_executed          float32 [action_dim]
success                           bool
terminal_reason                   string
intervention                      bool
source/calibration_fingerprint    string
source/raw_episode_sha256         string
```

`history/*` 可以在读取时按时间索引生成，不一定复制存储；但生成规则必须版本化，而且必须只使用当前时间及以前的数据，禁止未来帧泄漏。

### 7.2 与当前 8-D state 对齐的推荐表示

若希望最大程度复用当前 LIBERO-facing pi0.5，canonical 8-D state 可以定义为：

```text
[x, y, z, rx, ry, rz, gripper_left, gripper_right]
```

前提是明确：

- `x,y,z` 相对哪个 frame。
- `rx,ry,rz` 的旋转表示。
- meter/radian 单位。
- 两个 gripper 值的物理意义和范围。
- state 的采样时刻与图像时刻如何对齐。

真实机器人原始 joint state、完整 gripper telemetry 仍必须保留。8-D 只是模型视图，不能成为唯一数据副本。

### 7.3 推荐的 7-D action 表示

若机器人控制器支持笛卡尔增量控制，第一版可选择：

```text
[delta_x, delta_y, delta_z,
 delta_rx, delta_ry, delta_rz,
 gripper_command]
```

必须从以下选项中固定一个，不允许数据集内混用：

- 单步增量。
- 速度命令。
- 绝对目标 pose。

同时固定控制周期、frame、单位、rotation convention、gripper 语义、clip 范围和 deadband。模型 action 到 controller command 的变换必须存在可测试的逆变换或 round-trip 检查。

若实际机器人只能接受 joint velocity/position，则有两条路线：

1. 在部署 adapter 中通过 IK/Jacobian 将 canonical Cartesian action 转成 joint command。
2. 改成机器人原生 action head，并重新定义数据、normalization 和训练配置。

第一条更利于保留当前 checkpoint，但需要可靠 IK、奇异位形处理和安全限幅；第二条改动更大，但可能更符合控制器实际能力。最终选择必须在确定机器人型号和控制接口后冻结。

### 7.4 commanded 与 executed 必须分开

训练 demonstration 的主要 target 通常来自专家 commanded action，但在线历史条件中的 `previous_action` 应优先表示机器人实际执行的动作。两者差异用于发现：

- 控制器限幅。
- 碰撞或接触造成的未达运动。
- 网络丢包/重复命令。
- IK 失败。
- 安全过滤器修改动作。

每个 release 应报告 commanded-executed 的误差分布。差异过大的 step 不应悄悄进入普通 imitation target。

### 7.5 时间对齐与 action chunk

建议以控制 tick 为 canonical step：

1. 选择 tick 时刻之前最近的有效 base/wrist frame，禁止使用未来帧。
2. 通过插值或最近邻得到同一时刻的 state，插值策略按字段定义。
3. action chunk 为当前 tick 开始的 10 个动作。
4. episode 末尾不足 10 步的数据，按当前 LIBERO 口径默认丢弃，或使用 mask；两种方式只能选择一种并写入 schema version。
5. 8 帧 history 按真实时间/固定 tick 生成，并携带 valid mask。
6. 超过 stale threshold 的图像或 state 使该 row 无效，不能继续复用上一帧而不留标记。

### 7.6 Canonicalization 质量门

- 图像方向测试板通过，输出图像尺寸和 dtype 精确匹配。
- raw → canonical → raw 的 state/action round-trip 在容差内。
- state/action 单位和范围检查通过。
- 旋转跨越边界时无跳变或已采用连续表示。
- commanded/executed 偏差统计已生成。
- history 因果性测试通过，不引用未来 timestamp。
- horizon 10 的索引和 terminal 边界测试通过。
- `sample_id` 由稳定字段确定，重复构建结果一致。
- 所有输出可回溯到 raw episode hash 和 calibration fingerprint。

### 7.7 存储格式选择

短期、小规模单机器人数据建议先落 LeRobot，原因是 OpenPI 已有参考实现且迭代快。规模扩大、需要跨机构共享或已有 TensorFlow/RLDS 生态时再增加 RLDS exporter。

无论选择哪种存储，raw/canonical 的语义契约保持不变。LeRobot 或 RLDS 只是序列化格式，不应该负责猜测坐标系和动作定义。

---

## 8. 第三层：Phase / Object-Progress 标签与 sidecar

### 8.1 真机需要新增的标注对象

建议为每个 episode/step 建立版本化 sidecar：

```text
task phase
phase boundary confidence
active object role
object proposal / box / mask
slot embedding reference
track ID
object progress belief
success / failure
failure taxonomy
intervention interval
annotation source: human | heuristic | model
annotator or model checkpoint hash
```

### 8.2 Phase 标签

当前四阶段 vocabulary 可以作为起点，但要先验证它是否覆盖真机任务。例如真机中的抓取失败后重抓、等待控制器、人工接管等状态，可能无法直接映射成原来的单调 phase。

推荐规则：

- task phase 描述任务语义，不把网络延迟等系统状态硬塞进 phase。
- retry/recovery 使用独立事件或扩展状态标记。
- phase boundary 允许置信区间，不要求人为标到单帧绝对准确。
- 先对 20–50 条真机 episode 做双人复标，检查一致性后再批量标注。
- Phase Query 的训练、校准和 action sidecar 必须使用 episode-grouped OOF。

### 8.3 Object-Progress 标签

现有 detector → proposal → SigLIP slot → causal track → progress query 的结构可以复用，但必须先做真机域审计：

- 透明、反光、纯色和小物体。
- 机械臂或夹爪遮挡。
- wrist camera 快速运动造成的模糊。
- 光照、曝光和白平衡变化。
- 同类多物体的 identity switch。
- 物体出画再进入时的 track 恢复。

首版至少保存 detector/query 的可视化抽样集和 failure set。若仿真训练的 detector/query 在真机域不足，不应直接让 action adapter 吸收全部域差异；应先补真机标注和 query/domain adapter。

### 8.4 OOF 要求

真机训练数据上的 predicted phase/progress 必须按 episode 或更严格的场景组产生 OOF：

```text
fold split
  → 用其他 folds 训练 query
  → 仅预测 held-out fold
  → 合并所有 held-out predictions
  → 生成 action sidecar
```

不能随机按 frame 切分；同一 episode 的相邻帧高度相关，会造成严重泄漏。如果相同初始布置或同一采集 session 重复出现，建议进一步按 `scene_id/object_set_id/session_id` 分组。

### 8.5 发布产物

每个真机训练 release 至少包含：

```text
release_manifest.json
split_manifest.json
canonical_schema.json
norm_stats.json
phase_sidecar_oof/
object_progress_sidecar_oof/
action_sidecar_oof/
quality_report.json
source_hashes.json
calibration_fingerprints.json
code_revision.json
```

---

## 9. 真机训练管线

### 9.1 推荐顺序

1. 冻结 raw schema、相机/机器人 calibration 和 action/state contract。
2. 采集 expert teleoperation demonstration；不要把当前模型自主 rollout 的动作直接当作专家 imitation target。
3. 通过质量门构建 canonical dataset。
4. 按 episode + task/scene/object/session 分组切分 train/val/test。
5. 冻结 test set，调参过程中不得查看或重标后回流。
6. 重新计算真机 state/action normalization。
7. 构建真机 phase/object-progress 人工标签与 OOF query predictions。
8. 生成 action sidecar，并记录所有上游 checkpoint/hash。
9. 优先训练机器人 action/state adapter、Phase/conditioner 或 LoRA。
10. 完成离线评测和 shuffled/uniform/no-condition 对照后，再做 full-data deployment refit。
11. 先 shadow mode，再 safety-limited canary，最后正式评测。

### 9.2 normalization

当前 LIBERO stats 位于：

`/root/autodl-tmp/slotvla_project/checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json`

真机应使用自己的统计量，除非 representation、单位、坐标系、控制周期和范围都被证明与某个预训练机器人完全一致。仅仅 shape 相同不构成复用理由。

建议统计并发布：

- state/action 每一维的 mean、std、quantile、min/max。
- train split 独立统计，不能使用 val/test。
- commanded 和 executed 分别统计。
- 各任务及总体的分布，检查是否被某个任务主导。
- clip rate 和超范围样本列表。

可以复用现有 `scripts/compute_norm_stats.py` 的框架，但需要让它读取新的 real-robot data config。

### 9.3 仿真与真机混训

LIBERO+ 可以作为视觉/动作先验保留，但不要简单把两种 row 混在一起。需要：

- 显式 `source_domain` / dataset ID。
- 按数据源配置采样权重。
- 每个 domain 使用正确的 transforms 和 norm stats。
- 记录每个 batch 的 domain composition。
- 分别报告 sim 和 real validation，避免平均值掩盖退化。

早期推荐先冻结 pi0.5 base，训练小型 robot adapter/conditioner；只有在真机数据量、覆盖度和评测证据足够时，才考虑更大范围微调。

### 9.4 训练证据包

每次正式训练必须保存：

- base checkpoint SHA-256。
- frozen/trainable parameter 清单和数量。
- train config、随机种子、代码 commit/worktree dirty 状态。
- release manifest、split、norm stats、sidecar hash。
- 每步/每 epoch 的训练和验证指标。
- OOF 构建报告。
- oracle/predicted/shuffled/uniform 或 no-condition 对照。
- 最终 checkpoint 与 deployment refit 的身份关系。

---

## 10. 真机推理与安全管线

### 10.1 在线数据流

```text
cameras + robot telemetry
  → timestamped ring buffers
  → causal synchronization
  → canonical image/state adapter
  → 8-frame Object-Progress history
  → remote/local pi0.5 inference
  → canonical action chunk
  → robot controller adapter
  → workspace/rate/velocity/force limits
  → controller
  → executed action feedback + trace logger
```

真机与推理服务器之间可以使用现有 remote inference 方案，但模型显存只是部署条件之一。还必须量化：capture、编码、传输、模型、动作解码和控制器接受命令的端到端延迟。

### 10.2 必须具备的运行时保护

- 硬件 e-stop 与软件 watchdog。
- workspace、joint、速度、加速度、jerk、gripper force 限制。
- stale observation 拒绝，不能继续执行旧 action chunk。
- inference timeout 后进入 hold/stop，不继续复用上一动作。
- action sequence ID，防止乱序和重复执行。
- 碰撞/力矩阈值与控制器 fault 捕获。
- 人工接管优先级高于模型命令。
- 明确的 safe home、reset 和 task setup 流程。
- 每次 rollout 绑定 model/config/calibration/dataset release identity。

### 10.3 Shadow mode

正式控制前，先让模型只预测、不下发动作：

- 同步记录专家实际动作和模型建议动作。
- 检查 action range、方向、gripper 极性、延迟和 temporal smoothness。
- 回放模型 action，做坐标系和 inverse transform 审计。
- 对潜在越界动作运行 safety filter 统计。

shadow mode 通过后才允许低速、有限 workspace、单任务 canary。

### 10.4 Rollout trace

当前部分回放痕迹以 image hash 为主，真机正式 trace 应至少保存：

- base/wrist 原始或可审计视频。
- 模型实际输入帧和 timestamps。
- prompt、state、history valid mask。
- phase/object/progress 在线输出。
- raw model action、反归一化 action、safety-filtered action。
- controller commanded 和 executed action。
- 推理各阶段 latency。
- intervention/safety/termination 事件。
- 所有模型、transform、calibration 的 hash。

---

## 11. 真机评测协议

当前 35k 模型在 matched 400 个 LIBERO 初始状态上为 390/400，官方 pi0.5 baseline 为 388/400。这能说明当前仿真口径下性能持平略高，但不能替代真机评测，也不能直接证明 sim-to-real SOTA。

真机正式评测建议满足：

- 在训练和调参前冻结任务、物体、场景和初始状态集合。
- baseline 与新模型使用相同 reset protocol 和 matched trials。
- trial 顺序随机化或交错，降低电池、温度、光照和操作者漂移。
- 成功条件对每个 task 预先写成可判定规则。
- 评测者盲于模型身份，或使用独立自动 evaluator 加人工复核。
- failure、aborted、safety stop、人工接管均有固定计分口径。
- 报告逐任务成功数、总成功率、置信区间和 paired case 转移。
- 保存每个 trial 的视频、初始状态 ID 和 rollout trace。
- 正式 test set 不能用于 Phase/Progress 标注器训练或 calibration 调参。

除成功率外，建议同时报告：

- intervention rate。
- safety stop rate。
- 平均完成时间和 action 数。
- grasp/release 等关键 phase 的条件成功率。
- detector/track/query failure rate。
- commanded-executed action deviation。
- 端到端 latency 的 p50/p95/p99。

---

## 12. 当前明确缺失的内容

### P0：开始正式采集前必须补齐

1. 真机 raw recorder。
2. `robot_manifest.json` 和 per-camera calibration manifest。
3. 统一单调时钟或可校验的跨设备时钟同步。
4. robot-specific state adapter。
5. robot-specific action adapter 和 action 语义文档。
6. model action ↔ controller action 的 round-trip/inverse test。
7. commanded/executed action 双路记录。
8. safety、intervention、termination 事件 schema。
9. 自动 raw validation 和 checksum 工具。
10. 图像 orientation 测试及冻结 fingerprint。

### P1：开始训练前必须补齐

1. raw → canonical builder。
2. 真机 index 和 episode/grouped split builder。
3. 真机 normalization stats。
4. 真机 Phase 标注和一致性审计。
5. 真机 Object role/progress 标注和 detector/query 域审计。
6. 真机 episode-grouped OOF Phase/Progress release。
7. domain-shift 报告，包括图像、state、action、query confidence。
8. release manifest、source hash 和质量报告。
9. 单一 raw-to-release 编排入口。
10. 失败/接管 episode 从 imitation target 中剔除或单独建模的规则。

### P2：模型控制真机前必须补齐

1. shadow inference client。
2. stale observation、timeout、断线和 sequence ID 处理。
3. workspace/joint/velocity/force safety filter。
4. 可恢复的 safe home/reset 流程。
5. 保存视频和动作全链路的 rollout recorder。
6. canary 发布门和回滚策略。
7. matched real-world evaluation harness。
8. 成功判定、独立评测和统计报告脚本。
9. 数据保留、操作者匿名化和隐私策略。

### 当前工程风险

- 已有 Phase 和 Object-Progress 实验来自不同分支/工作树和冻结基座，发布前必须统一依赖和 checkpoint identity。
- 当前有图像 orientation 相关的未提交修改；真机接入前应形成单独提交和回归测试，避免“运行目录里碰巧正确”。
- 当前不存在单一、可审计的真机 raw-to-release 命令。
- 现有 rollout trace 不能完全替代原始视频，难以事后检查感知失效和同步问题。

---

## 13. 推荐实施阶段与验收门

下面的 episode 数是启动建议，不是性能保证。

### R0：Schema 与硬件校准

目标：20 条左右 dry-run episode，不训练模型。

完成内容：

- recorder、timestamps、calibration、checksums。
- 双相机方向和同步验证。
- state/action adapter 与 round-trip test。
- commanded/executed logging。
- e-stop、接管和 fault 事件回放。

验收：20 条 episode 全部通过 raw validation；随机抽取 5 条可从 raw 确定性重建 canonical；图像朝向和动作正负方向由人工签字确认。

### R1：单任务最小闭环

目标：一个简单任务，约 50–100 条高质量专家 demonstration。

完成内容：

- 固定任务 prompt、reset、success 判定。
- 创建 train/val/冻结 test split。
- 生成真机 norm stats。
- 先做 base pi0.5/当前 35k checkpoint 的 shadow mode。
- 训练最小 robot adapter 或 LoRA，并做低速 canary。

验收：无坐标系/夹爪极性错误；离线动作指标、shadow safety 指标和 canary 安全门全部通过。

### R2：3–5 个任务和受控变化

目标：约 200–500 条 demonstration，覆盖物体位置、光照和初始状态变化。

完成内容：

- 真机 Phase/Object-Progress 标注。
- episode-grouped OOF query predictions。
- predicted/oracle/shuffled/no-condition 对照。
- detector/track failure set。
- matched baseline vs conditioned model 小规模评测。

验收：conditioner 的收益不是由标签泄漏造成；关键感知失败已有量化；所有 test trial 有完整 trace。

### R3：多任务扩展

目标：扩大任务、物体、场景、session 和操作者覆盖。

完成内容：

- 数据主动采样，重点补 failure 和稀有 phase。
- 评估 sim+real 混训与 real-only adapter。
- 版本化 dataset release 和可复现训练。
- 更严格的 station/session held-out evaluation。

验收：新 release 可从 raw 一键重建；旧正式 test set 不被污染；跨 session 性能和安全指标稳定。

### R4：正式真机评测

目标：冻结模型、数据、代码、校准和评测协议后运行正式 trial。

验收：baseline 和新模型使用 matched initial states；有独立成功判定、paired case 审计、置信区间、全部视频及 trace；评测中不在线改模型或阈值。

---

## 14. 建议新增的项目目录和命令边界

以下目录是建议设计，尚未实现：

```text
/root/autodl-tmp/phase/real_robot/
  schemas/
    raw_episode_v1.schema.json
    canonical_v1.schema.json
    safety_event_v1.schema.json
  configs/
    robots/<robot_id>.yaml
    cameras/<camera_serial>.yaml
    tasks/<task_id>.yaml
  recorder/
    record_episode.py
    finalize_episode.py
  calibration/
    calibrate_cameras.py
    validate_orientation.py
    validate_robot_frames.py
  adapters/
    state_adapter.py
    action_adapter.py
    image_adapter.py
  build/
    validate_raw.py
    build_canonical.py
    build_index.py
    build_grouped_splits.py
    compute_real_norm_stats.py
  annotations/
    build_phase_labels.py
    build_object_progress_labels.py
    build_oof_sidecars.py
  deployment/
    shadow_client.py
    robot_rollout_client.py
    safety_filter.py
    rollout_recorder.py
  evaluation/
    build_trial_manifest.py
    score_trials.py
    audit_matched_cases.py
  tests/
    test_time_alignment.py
    test_image_orientation.py
    test_state_action_roundtrip.py
    test_history_causality.py
    test_episode_boundaries.py
```

建议最终只有少数正式入口：

```text
record episode
validate raw release
build canonical release
build OOF sidecars
train adapter
run shadow/canary
score frozen evaluation
```

每个入口都输出机器可读 report，并在质量门失败时返回非零状态，避免靠人工查看日志判断是否可发布。

---

## 15. 第一个可执行版本的 Definition of Done

当以下项目全部满足时，才可以认为“真机数据管线 V1 已完成”，而不仅是“可以录视频”：

- [ ] 每个 episode 有完整 metadata、单调 timestamps 和 SHA-256。
- [ ] base/wrist RGB、完整 robot state、commanded/executed action 均已记录。
- [ ] camera calibration、robot frame、controller contract 有版本和 fingerprint。
- [ ] 图像方向端到端测试通过。
- [ ] state/action adapter 有 round-trip、单位、范围和正负方向测试。
- [ ] raw 数据不可变，修复通过新 canonical release 完成。
- [ ] canonical row 满足当前双图、8-D state、7-D action、horizon 10、history 8 契约，或已明确版本化新的契约。
- [ ] history 构建严格因果，无未来帧。
- [ ] split 在 episode/session/scene 层面无泄漏。
- [ ] norm stats 只使用真机 train split 计算。
- [ ] Phase/Object-Progress predicted sidecar 使用 OOF，而非 in-sample prediction。
- [ ] 训练记录 base hash、trainable scope、release hash 和 sidecar hash。
- [ ] shadow mode 已验证 action 方向、范围和延迟。
- [ ] safety filter、watchdog、e-stop、接管和 safe reset 均通过测试。
- [ ] canary rollout 保存输入、条件、原始动作、过滤动作、执行动作和视频。
- [ ] 正式 test set、成功条件和 matched trial manifest 在训练前冻结。

---

## 16. 推荐的近期工作顺序

按风险和依赖关系，下一步不应立刻大规模采集，而应依次完成：

1. 确定机器人型号、控制器接口、控制频率、相机型号和遥操作设备。
2. 冻结 canonical action/state 语义，并实现 robot adapter。
3. 实现 raw recorder、calibration manifest 和 validation。
4. 用 20 条 dry-run 验证同步、图像方向和动作 round-trip。
5. 实现 raw → canonical → norm stats 的最小闭环。
6. 单任务采集 50–100 条 expert demonstration，并冻结第一版 test split。
7. 先运行当前 checkpoint 的 shadow mode，再训练真机 adapter。
8. 数据规模足够后，补真机 Phase/Object-Progress 标注和 OOF sidecar。
9. 最后进入 canary 和 matched formal evaluation。

其中第 1 项的硬件信息还未在当前项目中固定，因此本文保留了 `TO_BE_FILLED` 字段。其余 schema 和数据血缘可以先按硬件无关方式实现。

---

## 17. 关键现有文件索引

| 内容 | 路径 |
|---|---|
| 当前 35k 架构与复现记录 | `/root/autodl-tmp/research/papers/Object_Progress_35k_模型架构与复现记录_20260727.md` |
| LIBERO+ reader | `/root/autodl-tmp/phase/unified_architecture_worktree/src/openpi/training/libero_plus.py` |
| LIBERO policy transform | `/root/autodl-tmp/phase/unified_architecture_worktree/src/openpi/policies/libero_policy.py` |
| Object-Progress online policy | `/root/autodl-tmp/phase/unified_architecture_worktree/src/openpi/policies/object_progress_online.py` |
| Object-Progress online training | `/root/autodl-tmp/phase/unified_architecture_worktree/src/openpi/training/object_progress_online.py` |
| LIBERO rollout client | `/root/autodl-tmp/phase/unified_architecture_worktree/examples/libero/stage3e_rollout_client.py` |
| norm stats 脚本 | `/root/autodl-tmp/phase/unified_architecture_worktree/scripts/compute_norm_stats.py` |
| DROID 转换参考 | `/root/autodl-tmp/phase/unified_architecture_worktree/examples/droid/convert_droid_data_to_lerobot.py` |
| DROID 训练参考 | `/root/autodl-tmp/phase/unified_architecture_worktree/examples/droid/README_train.md` |
| ALOHA 真机参考 | `/root/autodl-tmp/phase/unified_architecture_worktree/examples/aloha_real/README.md` |
| remote inference | `/root/autodl-tmp/phase/unified_architecture_worktree/docs/remote_inference.md` |
| LIBERO norm stats | `/root/autodl-tmp/slotvla_project/checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json` |

## 18. 最终判断

当前项目已经有成熟的**条件信号生成与训练管线骨架**，尤其是 Object-Progress 的 manifest、OOF、action sidecar 和 deployment refit 机制，这些是最有价值、最应该迁移到真机的部分。

真正缺失的是从物理世界到 canonical row 的可信入口，以及从模型 action 到真实控制器的可信出口。优先补齐 recorder、calibration、同步、state/action adapter、commanded/executed logging 和 safety/evaluation contract，之后现有 Phase/Object-Progress 管线才能在真机数据上产生可信结论。
