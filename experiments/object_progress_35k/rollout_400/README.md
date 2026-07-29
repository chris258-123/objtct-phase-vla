# 400-case matched-noise comparison

目录中保留同一 400 个初始状态的 baseline 与 candidate episode reports，以及每个 suite 的 block summary/client log。

| Suite | pi0.5 baseline | Object-Progress 35k |
|---|---:|---:|
| libero_spatial | 99/100 | 99/100 |
| libero_object | 97/100 | 98/100 |
| libero_goal | 99/100 | 97/100 |
| libero_10 | 93/100 | 96/100 |
| total | 388/400 | 390/400 |

初始状态、环境 seed 与 matched-noise 协议一致；详细方法见 `docs/research/Object_Progress_35k_模型架构与复现记录_20260727.md`。
