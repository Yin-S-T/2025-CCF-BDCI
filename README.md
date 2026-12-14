# DGraph 金融反欺诈竞赛解决方案

## 项目简介

本项目为 2025 CCF BDCI "信也科技 DGraph 金融反欺诈图算法挑战赛"的完整解决方案。

**当前最佳成绩**：0.81910（Stacking集成）  

---

## 快速开始

### 环境配置

```bash
# 创建虚拟环境
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 安装依赖
pip install torch==2.4.0+cu121 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
pip install torch-geometric pandas scikit-learn pyyaml loguru
```

### 训练流程

```bash
# 1. 预训练（可选，GraphSAGE/DyGFormer使用）
python -m src.training.pretrain_mae --config configs/dgraph_phase1_graphsage.yaml

# 2. 监督训练
python -m src.training.train_temporal --config configs/dgraph_phase1.yaml          # TGN
python -m src.training.train_temporal --config configs/dgraph_phase1_graphsage.yaml # GraphSAGE
python -m src.training.train_temporal --config configs/dgraph_phase1_dygformer.yaml # DyGFormer

# 3. 推理
python -m src.inference.predict --config configs/dgraph_phase1.yaml

# 4. Stacking集成
python -m src.inference.predict_stacking --config configs/dgraph_phase1.yaml
```

---

## 项目结构

```
├── configs/          # 配置文件
├── src/
│   ├── data/         # 数据加载
│   ├── features/     # 特征工程
│   ├── models/       # 模型实现
│   ├── training/     # 训练脚本
│   ├── inference/    # 推理脚本
│   └── utils/        # 工具函数
├── phase1/           # 官方数据
├── models/checkpoints/  # 模型权重（.gitignore）
└── outputs/submissions/ # 提交文件（.gitignore）
```

---

## 最佳实践

### 第5轮配置（最高分 0.8191）

**特征**：
- 17维原始特征
- 23维统计特征（度数、时间、边类型分布）
- **总计40维**

**模型**：
- TGN（从头训练）：val_auc ~0.824
- GraphSAGE（预训练）：val_auc ~0.823
- DyGFormer（预训练）：val_auc ~0.825

**集成**：
- Logistic Regression 元学习器
- 验证集 AUC：~0.826
- 测试集得分：**0.8191**

---

## 后续优化建议

### 稳妥方案（风险低）
1. **多随机种子**：训练5个不同种子，简单平均（+0.003-0.008）
2. **超参微调**：learning_rate、positive_multiplier（+0.002-0.006）
3. **集成权重优化**：调整 TGN/GraphSAGE/DyGFormer 比例（+0.001-0.003）

### 探索方案（风险中）
1. **新模型架构**：GATv2、HGT（+0.005-0.012）
2. **精选特征**：只用7天/30天时间窗（+0.003-0.008）
3. **子图方法**：只对关键节点做精细建模（+0.005-0.010）

---

## 经验总结

### ✅ 成功经验
- 自监督预训练有效（GraphSAGE/DyGFormer）
- 简单 Stacking 优于单模型
- 早停和学习率调度必不可少
- 40维精选特征优于盲目扩展

### ❌ 失败教训
- 大图全局特征计算不可行（太慢）
- 稀疏时间窗特征引入噪声
- 树模型在图数据上容易过拟合
- 复杂集成（LGB元学习器）反而下降

---

## 文件说明

- `README.md` - 本文件
- `PROJECT_HANDOVER.md` - 详细交接文档
- `README_FINAL.md` - 实验总结
- `RESTORE_FIFTH_AND_FINAL.md` - 快速恢复指南



---

**最后更新**：2025年11月9日  
**项目状态**：已回滚到稳定版本（第5轮配置）  
**准备交接**：代码已清理，可供队友继续优化
