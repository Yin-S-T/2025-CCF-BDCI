@echo off
REM ============================================================================
REM 完整训练流程脚本：Baseline 特征 + 树模型 + 超参调优 + Stacking
REM Windows 批处理版本
REM ============================================================================
REM 
REM 使用方法:
REM   scripts\run_full_pipeline.bat [mode]
REM
REM mode 参数:
REM   quick   - 快速验证（单折训练，3 轮调优）
REM   full    - 完整流程（5 折训练，50 轮调优）
REM   test    - 仅测试导入和环境
REM
REM ============================================================================

setlocal enabledelayedexpansion

set MODE=%1
if "%MODE%"=="" set MODE=full

cd /d "%~dp0\.."
set PROJECT_ROOT=%CD%

echo ============================================
echo  DGraph 金融反欺诈完整训练流程
echo  模式: %MODE%
echo  工作目录: %PROJECT_ROOT%
echo ============================================

REM ============================================================================
REM 阶段 0: 环境检查
REM ============================================================================
echo.
echo [阶段 0/6] 环境检查...

set REQUIRED_FILES=src\features\baseline_struct.py src\models\train_baseline_boosting.py src\features\run_node2vec.py src\models\tune_boosting_hyperparams.py configs\dgraph_phase1.yaml

for %%f in (%REQUIRED_FILES%) do (
    if not exist "%%f" (
        echo ❌ 缺少必要文件: %%f
        echo 请先运行 FILE_SYNC_CHECKLIST.md 中的同步步骤
        exit /b 1
    )
)

python -c "from src.features import build_baseline_struct_features, build_full_baseline_features; from src.models.temporal_gnn import TemporalGraphClassifier, DyGFormerClassifier; print('✅ Python 模块导入正常')"
if errorlevel 1 (
    echo ❌ Python 导入失败，请检查代码同步状态
    exit /b 1
)

python -c "import scipy; import sklearn; import lightgbm; import xgboost; import optuna; print('✅ 所有依赖已安装（含 Optuna）')" 2>nul
if errorlevel 1 (
    echo ⚠️  部分依赖缺失，建议安装: pip install optuna
)

if "%MODE%"=="test" (
    echo ✅ 环境测试通过，退出
    exit /b 0
)

REM ============================================================================
REM 配置参数
REM ============================================================================
if "%MODE%"=="quick" (
    set N_FOLDS=1
    set NUM_NEG_CHUNKS=3
    set N_TRIALS=3
    set NODE2VEC_EPOCHS=1
    echo ⚡ 快速验证模式（单折训练 + 3 轮调优）
) else (
    set N_FOLDS=5
    set NUM_NEG_CHUNKS=9
    set N_TRIALS=50
    set NODE2VEC_EPOCHS=5
    echo 🚀 完整训练模式（5 折训练 + 50 轮调优）
)

set DATA_NPZ=data\phase1\phase1_gdata.npz
set CONFIG=configs\dgraph_phase1.yaml

REM ============================================================================
REM 阶段 1: 生成 Node2Vec 嵌入
REM ============================================================================
echo.
echo [阶段 1/6] 生成 Node2Vec 图嵌入...

set NODE2VEC_OUTPUT=outputs\features\node2vec_64.npy

if exist "%NODE2VEC_OUTPUT%" (
    echo ⏭️  Node2Vec 嵌入已存在，跳过: %NODE2VEC_OUTPUT%
) else (
    python -m src.features.run_node2vec --npz "%DATA_NPZ%" --output "%NODE2VEC_OUTPUT%" --embedding-dim 64 --walk-length 80 --num-walks 10 --epochs %NODE2VEC_EPOCHS% --undirected --workers 8
    
    echo ✅ Node2Vec 嵌入已保存: %NODE2VEC_OUTPUT%
)

REM ============================================================================
REM 阶段 2: 基线树模型训练（无超参调优）
REM ============================================================================
echo.
echo [阶段 2/6] 训练基线树模型（默认超参数）...

set BASELINE_OUTPUT=outputs\baseline_boosting_v1

python -m src.models.train_baseline_boosting --config "%CONFIG%" --extra-node-feats "%NODE2VEC_OUTPUT%" --n-folds %N_FOLDS% --num-neg-chunks %NUM_NEG_CHUNKS% --model-types HistGB XGBoost LightGBM --output-dir "%BASELINE_OUTPUT%" --random-seed 2025

echo ✅ 基线模型训练完成

REM ============================================================================
REM 阶段 3: 超参数调优（可选，需要 Optuna）
REM ============================================================================
echo.
echo [阶段 3/6] 超参数调优（Optuna）...

set HYPEROPT_OUTPUT=outputs\hyperopt

python -c "import optuna" 2>nul
if not errorlevel 1 (
    for %%M in (HistGB XGBoost LightGBM) do (
        echo   调优模型: %%M ^(n_trials=%N_TRIALS%^)
        
        python -m src.models.tune_boosting_hyperparams --config "%CONFIG%" --model-type %%M --extra-node-feats "%NODE2VEC_OUTPUT%" --n-trials %N_TRIALS% --cv-folds 3 --output-dir "%HYPEROPT_OUTPUT%" --random-seed 2025
        
        echo   ✅ %%M 调优完成，最佳参数已保存
    )
) else (
    echo ⏭️  Optuna 未安装，跳过超参调优步骤
)

REM ============================================================================
REM 阶段 4: 使用最优超参重新训练
REM ============================================================================
echo.
echo [阶段 4/6] 使用调优后的最优超参重新训练...

set TUNED_OUTPUT=outputs\baseline_boosting_v2_tuned

if exist "%HYPEROPT_OUTPUT%\LightGBM_best_params.json" (
    echo   使用调优后的超参数配置
    
    python -m src.models.train_baseline_boosting --config "%CONFIG%" --extra-node-feats "%NODE2VEC_OUTPUT%" --n-folds %N_FOLDS% --num-neg-chunks %NUM_NEG_CHUNKS% --model-types HistGB XGBoost LightGBM --output-dir "%TUNED_OUTPUT%" --random-seed 2025
    
    echo ✅ 调优后模型训练完成
) else (
    echo ⏭️  未找到调优结果，使用基线模型
    set TUNED_OUTPUT=%BASELINE_OUTPUT%
)

REM ============================================================================
REM 阶段 5: Stacking 集成（树模型 + GNN 模型）
REM ============================================================================
echo.
echo [阶段 5/6] Stacking 二级集成...

set STACKING_OUTPUT=outputs\stacking_final

set HAS_GNN=0
for %%C in (models\checkpoints\dgraph_phase1_tgn.pt models\checkpoints\dgraph_phase1_graphsage.pt models\checkpoints\dgraph_phase1_dygformer.pt) do (
    if exist "%%C" set HAS_GNN=1
)

if %HAS_GNN%==1 (
    echo   检测到 GNN checkpoint，启用混合 Stacking
    
    python -m src.inference.predict_stacking_v2 --config "%CONFIG%" --tree-preds "%TUNED_OUTPUT%\baseline_boosting_preds.npz" --meta-model lgb --output "%STACKING_OUTPUT%"
    
    echo ✅ Stacking 集成完成（树模型 + GNN 模型）
) else (
    echo   未检测到 GNN checkpoint，仅使用树模型
    
    if not exist "%STACKING_OUTPUT%" mkdir "%STACKING_OUTPUT%"
    copy "%TUNED_OUTPUT%\submission_baseline.npy" "%STACKING_OUTPUT%\submission.npy"
    echo ✅ 已将树模型输出复制为最终提交文件
)

REM ============================================================================
REM 阶段 6: 生成提交文件和总结报告
REM ============================================================================
echo.
echo [阶段 6/6] 生成最终提交文件...

set SUBMISSION_FILE=%STACKING_OUTPUT%\submission.npy
set SUMMARY_FILE=%STACKING_OUTPUT%\training_summary.json

if exist "%SUBMISSION_FILE%" (
    python -c "import numpy as np; submission = np.load('%SUBMISSION_FILE%'); print(f'✅ 提交文件已生成: %SUBMISSION_FILE%'); print(f'   形状: {submission.shape}'); print(f'   预测均值: {submission[:, 1].mean():.6f}'); print(f'   预测标准差: {submission[:, 1].std():.6f}')"
) else (
    echo ❌ 未找到提交文件: %SUBMISSION_FILE%
    exit /b 1
)

REM ============================================================================
REM 完成
REM ============================================================================
echo.
echo ============================================
echo  ✅ 完整流程执行完毕！
echo ============================================
echo.
echo 关键输出:
echo   - Node2Vec 嵌入: %NODE2VEC_OUTPUT%
echo   - 基线模型预测: %BASELINE_OUTPUT%\baseline_boosting_preds.npz
echo   - 调优后模型预测: %TUNED_OUTPUT%\baseline_boosting_preds.npz
echo   - 最终提交文件: %SUBMISSION_FILE%
echo.
echo 下一步操作:
echo   1. 检查验证集 AUC: type %TUNED_OUTPUT%\baseline_boosting_metrics.json
echo   2. 提交预测文件: %SUBMISSION_FILE%
echo.
echo ============================================

endlocal

