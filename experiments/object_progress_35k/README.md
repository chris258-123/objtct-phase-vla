# Object-Progress 35k：冻结实验归档

正式模型：`object_phase_pi05_libero_matched_flow / oof_full35k_seed42_v1 / step 34999`。

- 官方 pi0.5 matched-noise baseline：388/400（97.0%）。
- Object-Progress 35k：390/400（97.5%）。
- 差异：+2 cases / +0.5 pp；McNemar 双侧 `p=0.79052734375`，因此是当前点估计略高，**不是统计显著的广义 SOTA 声明**。

归档内容：

- `metadata/`：训练审批清单及可公开的小型数据管线 reports；
- `rollout_400/`：baseline 与 candidate 的全部 400 条 episode JSON、summary 和 client logs；
- `rollout_2000_n6/`：已结束的 2,000-case N=6 运行的 summary/logs；
- `memory_4090/`：不含模型的 4090 容量模拟报告；
- `deployment/`：deployment manifest、reports 与文本日志；
- `evidence_oof_full35k_seed42_v1.jsonl`：35k training evidence。

Checkpoint、features、sidecar arrays、traces 和视频均被排除。恢复位置和运行方式见 [`docs/MIGRATION.md`](../../docs/MIGRATION.md)。
