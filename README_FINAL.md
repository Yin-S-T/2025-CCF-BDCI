# DGraph 金融反欺诈竞赛项目

## 📁 项目结构

```
2025_BDCI_Analysis/
├── configs/                          # 模型配置文件
│   ├── dgraph_phase1.yaml           # TGN 配置
│   ├── dgraph_phase1_graphsage.yaml # GraphSAGE 配置
│   └── dgraph_phase1_dygformer.yaml # DyGFormer 配置
│
├── src/                              # 源代码
│   ├── data/                        # 数据加载
│   │   └── dataset.py               # Phase1数据集封装
│   ├── features/                    # 特征工程
│   │   ├── temporal.py              # 时序统计特征
│   │   ├── centrality.py            # 图中心性特征
│   │   └── temporal_windows.py      # 时间窗特征
│   ├── models/                      # 模型实现
│   │   ├── temporal_gnn.py          # TGN/DyGFormer
│   │   ├── graph_sage.py            # GraphSAGE
│   │   └── train_lightgbm.py        # LightGBM训练
│   ├── training/                    # 训练脚本
│   │   ├── pretrain_mae.py          # 自监督预训练
│   │   └── train_temporal.py        # 监督训练
│   ├── inference/                   # 推理脚本
│   │   ├── predict.py               # 单模型推理
│   │   ├── predict_stacking.py      # Stacking集成
│   │   └── predict_stacking_v2.py   # 高级Stacking
│   └── utils/                       # 工具函数
│       ├── config.py                # 配置加载
│       └── logging.py               # 日志工具
│
├── models/checkpoints/              # 模型权重（按轮次归档）
│   ├── fifth/                       # 第5轮（最佳 0.8191）
│   └── ...                          # 其他轮次
│
├── outputs/submissions/             # 提交文件（按轮次归档）
│   ├── fifth/                       # 第5轮结果
│   └── ...                          # 其他轮次
│
├── phase1/                          # 官方数据
│   └── phase1_gdata.npz
│
├── docs/                            # 文档
│   ├── optimization_plan.md         # 优化方案总览
│   ├── optimization_third_round.md  # 第3轮优化记录
│   ├── checkpoint_mapping.md        # 文件路径映射
│   └── training_workflow.md         # 训练流程
│
├── RESTORE_FIFTH_AND_FINAL.md       # 当前执行指南
└── README.md                         # 项目说明
```

---

## 🎯 最佳实践结果

**最高得分**：0.81910（第5轮 Stacking）

**最佳配置**：
- TGN（从头训练）+ GraphSAGE（预训练）+ DyGFormer（预训练）
- 特征：40维（17原始 + 23基础统计）
- 集成：简单加权（TGN 0.6 + GraphSAGE 0.4）

---

## 🚀 快速复现最佳结果

```bash
# 1. 训练（约2小时）
python -m src.training.pretrain_mae --config configs/dgraph_phase1_graphsage.yaml
python -m src.training.train_temporal --config configs/dgraph_phase1.yaml
python -m src.training.train_temporal --config configs/dgraph_phase1_graphsage.yaml

# 2. 集成
python -m src.inference.predict_stacking --config configs/dgraph_phase1.yaml

# 3. 提交
# outputs/submissions/phase1_stacking.npy
```

---

## 📝 经验教训

### ✅ 有效的优化
- 自监督预训练（GraphSAGE/DyGFormer）
- 基础统计特征（度数、时间、边类型）
- 简单 Stacking（Logistic元学习器）
- 早停 + Cosine LR

### ❌ 无效/有害的优化
- 时间窗特征（稀疏性太高，引入噪声）
- 图中心性（计算太慢，信息增益小）
- 树模型（过拟合验证集）
- 复杂 Stacking（LightGBM元学习器过拟合）

---

## 📞 联系与支持

项目创建：2025年11月  
最后更新：2025年11月9日

---



