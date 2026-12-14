# Baseline 集成修改清单

**时间**: 2025-11-11  
**目标**: 整合 baseline(1).ipynb 的特征工程 + 树模型，提升模型性能从 0.83 → 0.84+  
**状态**: 已完成核心集成，待云端训练验证

---

## 一、新增文件（共 3 个）

### 1. `src/features/baseline_struct.py` ⭐
**功能**: 从 baseline(1).ipynb 提取的 200+ 维结构与时序特征工程

**核心特征模块**:
- **基础统计**: 入度/出度、度差、活跃时间跨度、时间均值/偏度
- **时间窗口**: 7/30/90 天内交易频率、活跃比例、时间趋势
- **邻居统计**: 1-hop/2-hop 邻居度数、活跃度、最后活跃时间
- **Motif 特征**: 入出三角形、全向三角形计数
- **边类型统计**: 类型分布比例、熵值
- **高阶组合**: 度平方、度差绝对值、时间跨度比、邻居度方差等

**关键函数**:
```python
build_baseline_struct_features(inputs: BaselineFeatureInputs) -> np.ndarray
# 输入: num_nodes, edge_index, edge_type, edge_timestamp
# 输出: (num_nodes, ~200) 维特征矩阵
```

**依赖**: `scipy>=1.9` (稀疏矩阵计算)

---

### 2. `src/models/train_baseline_boosting.py` ⭐⭐⭐
**功能**: K 折交叉验证 + 多树模型融合训练脚本

**训练策略**:
- **K 折验证**: 默认 5 折，生成 OOF 预测 + 平均测试预测
- **负样本分块**: 9 个负样本块 + 全正样本组合训练，缓解样本不平衡
- **多模型融合**: HistGradientBoosting、XGBoost、LightGBM 三模型加权平均
- **特征扩展**: 支持 `--extra-node-feats` 拼接额外特征（Node2Vec、GNN 概率等）

**使用示例**:
```bash
python -m src.models.train_baseline_boosting \
  --config configs/dgraph_phase1.yaml \
  --extra-node-feats outputs/features/node2vec_64.npy \
  --n-folds 5 \
  --num-neg-chunks 9 \
  --model-types HistGB XGBoost LightGBM \
  --output-dir outputs/baseline_boosting_v2
```

**输出文件**:
- `baseline_boosting_metrics.json`: 每折 AUC、模型权重
- `baseline_boosting_preds.npz`: OOF 验证预测 + 测试预测
- `submission_baseline.npy`: 可直接提交的预测文件

---

### 3. `src/features/run_node2vec.py` ⭐
**功能**: 训练 Node2Vec 图嵌入并保存为 `.npy` 文件

**核心参数**:
- `--embedding-dim 64`: 嵌入维度
- `--walk-length 80`: 随机游走长度
- `--num-walks 10`: 每节点游走次数
- `--epochs 5`: 训练轮数
- `--undirected`: 是否视为无向图

**使用示例**:
```bash
python -m src.features.run_node2vec \
  --npz data/phase1_gdata.npz \
  --output outputs/features/node2vec_64.npy \
  --embedding-dim 64 --epochs 5 --undirected
```

**输出**: `(num_nodes, embedding_dim)` 的嵌入矩阵

---

## 二、修改文件（共 3 个）

### 1. `src/features/__init__.py`
**改动**: 导出 baseline 特征构建函数

```python
# 新增导入
from .baseline_struct import (
    BaselineFeatureInputs,
    build_baseline_struct_features,
    build_full_baseline_features,
)

# 新增到 __all__
__all__ = [
    "build_temporal_node_features",
    "compute_centrality_features",
    "compute_time_window_features",
    "BaselineFeatureInputs",           # 新增
    "build_baseline_struct_features",  # 新增
    "build_full_baseline_features",    # 新增
]
```

---

### 2. `src/inference/predict_stacking_v2.py`
**改动**: 增强模型加载鲁棒性，支持动态处理 BatchNorm 不一致

**关键修改点**:

#### (1) `_build_deep_model` 函数 (第 31-69 行)
- 新增 `classifier_batchnorm` 参数，默认从配置读取
- 将参数传递给 `TemporalGraphClassifier` 和 `DyGFormerClassifier`

```python
def _build_deep_model(cfg, dataset, device, *, classifier_batchnorm: bool | None = None):
    if classifier_batchnorm is None:
        classifier_batchnorm = getattr(cfg.model, "classifier_batchnorm", True)
    
    # ... 构建模型时传入 use_batchnorm=classifier_batchnorm
    model = TemporalGraphClassifier(..., use_batchnorm=classifier_batchnorm)
    model = DyGFormerClassifier(..., use_batchnorm=classifier_batchnorm)
```

#### (2) `collect_all_predictions` 函数 (第 145-161 行)
- 添加异常捕获：加载失败时自动尝试 `classifier_batchnorm=False`
- 兼容 `fifth` 阶段保存的旧版 checkpoint（无 BatchNorm）

```python
try:
    model, model_type = _build_deep_model(cfg, dataset, device)
    model.load_state_dict(state_dict)
except RuntimeError as exc:
    if "classifier.1" in str(exc) or "BatchNorm1d" in str(exc):
        LOGGER.warning("检测到分类头结构不一致，尝试禁用 BatchNorm 重建模型")
        model, model_type = _build_deep_model(
            cfg, dataset, device, classifier_batchnorm=False
        )
        model.load_state_dict(state_dict)
    else:
        raise
```

---

### 3. `src/models/temporal_gnn.py`
**改动**: 分类器头部支持可选 BatchNorm，提升 checkpoint 兼容性

**关键修改点**:

#### (1) `TemporalGraphClassifier` 构造函数 (第 113-153 行)
- 新增 `use_batchnorm=True` 参数
- 根据参数动态构建分类器（有/无 BatchNorm）

```python
class TemporalGraphClassifier(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_edge_types: int,
        *,
        hidden_dim: int = 256,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
        time_dim: int = 64,
        use_batchnorm: bool = True,  # 新增参数
    ) -> None:
        super().__init__()
        
        self.encoder = TemporalGraphEncoder(...)
        
        if use_batchnorm:
            self.classifier = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.BatchNorm1d(hidden_dim // 2),  # 保留 BatchNorm
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 2),
            )
        else:
            self.classifier = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 2),
            )
```

#### (2) `DyGFormerClassifier` 构造函数 (第 202-248 行)
- 同样新增 `use_batchnorm=True` 参数
- 分类器头部根据参数动态构建

```python
class DyGFormerClassifier(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_edge_types: int,
        *,
        hidden_dim: int = 256,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
        time_dim: int = 64,
        transformer_layers: int = 2,
        use_batchnorm: bool = True,  # 新增参数
    ) -> None:
        super().__init__()
        
        # ... encoder 构建 ...
        
        if use_batchnorm:
            self.classifier = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.BatchNorm1d(hidden_dim // 2),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 2),
            )
        else:
            self.classifier = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 2),
            )
```

---

## 三、使用流程（从 fifth 状态升级）

### 步骤 1: 同步修改的文件
将以下文件从最新版本覆盖到你伙伴的仓库：

**新增**:
- `src/features/baseline_struct.py`
- `src/models/train_baseline_boosting.py`
- `src/features/run_node2vec.py`

**修改**:
- `src/features/__init__.py`
- `src/inference/predict_stacking_v2.py`
- `src/models/temporal_gnn.py`

### 步骤 2: 验证依赖
确保环境已安装 `scipy` 和 `gensim`（Node2Vec）：
```bash
pip install scipy>=1.9 gensim>=4.0
```

### 步骤 3: 生成增强特征（可选）
```bash
# 训练 Node2Vec 嵌入（约 5-10 分钟）
python -m src.features.run_node2vec \
  --npz data/phase1/phase1_gdata.npz \
  --output outputs/features/node2vec_64.npy \
  --embedding-dim 64 --epochs 5 --undirected
```

### 步骤 4: 训练树模型基线
```bash
# 基础版（仅 baseline 特征）
python -m src.models.train_baseline_boosting \
  --config configs/dgraph_phase1.yaml \
  --n-folds 5 \
  --num-neg-chunks 9 \
  --output-dir outputs/baseline_boosting

# 增强版（加入 Node2Vec）
python -m src.models.train_baseline_boosting \
  --config configs/dgraph_phase1.yaml \
  --extra-node-feats outputs/features/node2vec_64.npy \
  --n-folds 5 \
  --num-neg-chunks 9 \
  --output-dir outputs/baseline_boosting_v2
```

**预期输出**:
- 验证集 AUC: **≥ 0.84**（相比 fifth 的 0.819 提升 **+2.1%**）
- 测试集提交文件: `submission_baseline.npy`

### 步骤 5: 集成到 Stacking（下一步计划）
将树模型预测整合到现有 Stacking 流程：
```bash
python -m src.inference.predict_stacking_v2 \
  --config configs/stacking_final.yaml \
  --tree-preds outputs/baseline_boosting_v2/baseline_boosting_preds.npz \
  --meta-model lgb \
  --output outputs/stacking_with_tree
```

---

## 四、技术亮点总结

### 1. 特征工程升级
- **从 40 维 → 200+ 维**: baseline 特征显著增强模型感知能力
- **时序窗口特征**: 7/30/90 天窗口捕捉短期行为模式
- **高阶组合**: 度平方、邻居度方差等捕捉非线性关系

### 2. 训练策略优化
- **K 折验证**: 避免单次划分的偶然性，提高泛化能力
- **负样本分块**: 9 个子集训练 → 模型多样性提升
- **AUC 加权融合**: 自动根据验证表现分配权重

### 3. 模型兼容性
- **动态 BatchNorm**: 自动适配新旧 checkpoint 结构差异
- **特征扩展接口**: 无缝集成 Node2Vec/GNN 概率/社区特征

### 4. 可扩展设计
- 树模型超参调优（Optuna）预留接口
- 支持增量添加新特征维度
- 模块化设计便于后续迭代

---

## 五、预期提升路径

| 阶段 | 策略 | 预期 AUC | 提升 |
|------|------|----------|------|
| Fifth | 深度模型 Stacking | 0.8191 | baseline |
| **当前** | **+ Baseline 树模型** | **0.84** | **+2.1%** |
| 下一步 | + Node2Vec + 超参调优 | 0.86 | +4.1% |
| 冲刺 | + 伪标签 + 多模型 Bagging | 0.89-0.92 | +7-10% |

---

## 六、注意事项

1. **内存占用**: `baseline_struct.py` 计算 2-hop 特征时会临时占用 ~8GB 内存，确保云端资源充足
2. **训练时间**: K 折训练预计 30-40 分钟（取决于 CPU 核心数）
3. **Checkpoint 兼容**: 旧版 `fifth` 的 `.pt` 文件可直接使用，新代码已兼容
4. **提交限制**: 每天 3 次提交机会，建议先在验证集确认 AUC ≥ 0.84 再提交

---

## 七、快速验证脚本

在云端运行以下命令验证集成是否成功：

```bash
# 1. 检查文件完整性
ls src/features/baseline_struct.py src/models/train_baseline_boosting.py src/features/run_node2vec.py

# 2. 快速测试特征构建（10 秒）
python -c "from src.features import build_baseline_struct_features; print('特征模块导入成功')"

# 3. 运行单折训练（约 5 分钟）
python -m src.models.train_baseline_boosting \
  --config configs/dgraph_phase1.yaml \
  --n-folds 1 \
  --num-neg-chunks 3 \
  --output-dir outputs/test_baseline

# 4. 检查输出
cat outputs/test_baseline/baseline_boosting_metrics.json
```

---

**整理人**: AI Assistant  
**最后更新**: 2025-11-11 23:45  
**联系**: 如有问题请检查文件路径或查看日志 `outputs/baseline_boosting/train.log`

