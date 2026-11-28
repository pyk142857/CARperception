# 20261128_01　前视连续失效下的 BEVFusion 历史补偿 GPU 验证

**执行人：CARperception 本地 Codex。BOSS 本次已下达执行指令，请在项目 RTX 4090 上实际运行并把结果提交至本仓库。** 任务从 `perception_lab/` 启动，复用 NVIDIA BEVFusion R50、FP32、nuScenes 和已验证的预处理。首轮只做推理验证，不训练、不安排消融和随机种子。

## 要回答的问题

前视相机连续三个关键帧致盲时，历史和健康邻视能否找回 40 m 内行人或自行车？用上一帧检测器自己的预测速度做过运动补偿后，当前 LiDAR 射线还能否减少残留误检？若能，代价是多少个原本正确的检测？

已有的两段 mini_val **清洁检测框代理**中，静态传播产生 4 次前视自行车旧位置误检，全部来自同一实例；加射线剩 2 次，用已有速度外推后剩 0 次。环视还观察到射线误删一个距当前行人真值 0.70 m 的历史框。这些是选对照的依据。此次报告只把前视致盲后重新计算的模型输出列为 GPU 结果。

## 数据与对照

| 项目 | 固定口径 |
|---|---|
| 实现与输入 | [GPU 入口](../tools/bev_ghosting_pilot/run_pilot.sh)。[mini_val 两段](../tools/bev_ghosting_pilot/examples/mini_val_events.json)用于跑通；[正式 val 三段](../tools/bev_ghosting_pilot/examples/val_events.json)为 scene-0276、scene-1070、scene-0638。按已固定的 token 运行，不因输出好坏换窗。 |
| 故障 | 每段四个关键帧。t0 正常，t1–t3 仅 CAM_FRONT 在图像归一化前全黑。另跑同片段全白饱和作为独立结果。两个模式均保留其他五路原图。 |
| 模型 | B 原版受损 R50；C 自车运动对齐上一帧的原始融合 BEV；D 在相同 C 上用当前单次 LiDAR 的射线验证；Cᵥ、Dᵥ 使用同一上帧预测速度平移候选。主比较 Dᵥ−Cᵥ，其次 Cᵥ−C、D−C 及各组相对 B 的得失。A 使用项目内有独立权重且点云预算相同的纯 LiDAR 检测器。A 的环境或接口有差异时可单独导出标准检测 JSON 再评分，记录真实模型名称；不影响 B/C/D/Cᵥ/Dᵥ 的执行。 |
| 时钟与几何 | 每次模型输入用当前单 sweep；历史只保存上一关键帧当时实际取得的 B 特征，不能递归使用修复输出或上一盲帧的清洁副本。计算所有实际使用的上一组传感器时间；最老观测超过 500,000 μs 时回退 B。校准采用各传感器自身采样位姿，射线使用当前原始点云的环号。NVIDIA R50 沿用项目修正后的原生几何中心。 |
| 观测机会 | 三个正式窗口按清单都只有第一盲帧能用干净 t0，第二、三盲帧应按时钟回退。报告 9 个盲帧的全量结果，同时单列实际启用历史的 3 帧；逐帧核对回退时 C、D、Cᵥ、Dᵥ 与 B 相同。只有 scene-0276 在可用步有目标相邻中心移动至少 2 m，该目标仍有右前相机几何覆盖。单个事件或没有机会的子集不能推断总体有效率。 |

## 执行入口

先读项目根目录 `AGENTS.md`，检查当前机器的 GPU、显存、两套现有 Python 环境、R50 配置/权重和原始样本位置。尽量复用本机已有部署。工具已以源码形式入库。下面在 **perception_lab** 目录运行，将 `DATA_ROOT` 指向本机含相应元数据和原始传感器文件的目录；mini 与 trainval 分开存储时分别传对应根目录。若已有可用的纯 LiDAR 配置/权重，通过 `LIDAR_CONFIG` 和 `LIDAR_CHECKPOINT` 一并传入，或按上表独立运行 A。

```bash
cd perception_lab
PILOT="$PWD/tools/bev_ghosting_pilot"
DATA_ROOT="$PWD/data/nuscenes"
RESULTS="$PWD/runs/bev_ghosting_20261128"

for split in mini_val val; do
  for level in black white; do
    for motion in ego velocity; do
      PILOT_EVENTS="$PILOT/examples/${split}_events.json" \
      PILOT_LEVEL="$level" PILOT_MOTION="$motion" \
        bash "$PILOT/run_pilot.sh" "$DATA_ROOT" "$RESULTS/$split/$level/$motion" || exit 1
    done
  done
done
```

同一划分和致盲模式的两次运行共用权重、样本和当帧输入。对齐重复计算的 B，记录 GPU 上的数值偏差；若偏差足以改变 TP/FP，先定位或共享完全相同的原版输出再解释配对结果。首次运行会核对未改动的 BEV 重新解码能否复现原模型。原始预测、`metrics.json` 和 `replay.jsonl` 分目录保留。若本机只装了 mini，先完成 mini；正式 val 只需要清单中的 12 个关键帧的传感器文件及官方元数据。优先从已有数据盘、获授权的已有数据源或项目已有子集获取；若仍缺失，回报具体 token/文件并注明已完成范围。推理兼容问题由本地 Codex 修复并提交。

## 验收和回传

1. 把可分享材料写到 `perception_lab/reports/bev_ghosting_20261128/`，提交 `report.md`、逐帧配对明细和汇总 CSV/JSON、可复现命令。保留 GPU、源提交、配置/权重哈希、样本清单、实际输入预算和各组运行状态。原始数据、权重和稠密特征沿用项目的本地存储约定。
2. 前视区域和 360° 分开，行人和自行车分开，固定 score ≥0.2、中心距 <2 m、与自车水平距离 <40 m；列 GT 数、独立实例数、TP/FP/FN、Recall、旧位置 FP、无法判定的旧位置 FP。按同一实例/帧列出 Dᵥ 相对 Cᵥ 找回与误删的 TP，检查每次被移除的 FP 是否确属旧位置残留。未知、射线命中和穿越分别计数。保留无改善或恶化案例，尤其检查少量 LiDAR 回波的真行人。
3. 先判断 Cᵥ 相对 C 是否已解决问题，再判断 Dᵥ 是否仍有净收益。报告结论可为“可扩大验证”“当前没有额外收益”或“可判定机会不足”。小窗口不推断统计显著性，也不因此启动全量训练。如报告速度，给同卡、同精度、相同输入的同步实测和计时边界，避免把 Python 回放耗时写作 TensorRT 性能。
4. 更新项目任务状态与 README 报告入口，提交并推送到 CARperception，回传实际运行覆盖、结果链接、提交 SHA 与剩余阻塞。
