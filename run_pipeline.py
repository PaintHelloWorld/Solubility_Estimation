"""
一键运行完整流程
"""
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

import os
from visualization import Visualizer

# 导入各模块
from data_processor import DataProcessor, INPUT_FILE_NAME, OUTPUT_FILE_NAME
from trainer import SolubilityTrainer
from evaluator import ModelEvaluator
from predictor import SolubilityPredictor


def create_directories():
    """创建必要的目录"""
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)


def check_input_file():
    """检查输入文件是否存在"""
    if not os.path.exists(INPUT_FILE_NAME):
        print(f"\n❌ 错误: 找不到输入文件 {INPUT_FILE_NAME}")
        print(f"请将原始数据文件放在 {INPUT_FILE_NAME}")
        print("或修改 data_processor.py 中的 INPUT_FILE_NAME 变量")
        return False
    return True


def main():
    create_directories()

    # 检查输入文件
    if not check_input_file():
        return

    # ============ Step 1: 数据处理 ============
    print("\n" + "="*60)
    print("Step 1: 数据处理")
    print("="*60)

    processor = DataProcessor()
    df = processor.process()

    summary = processor.get_summary()
    print(f"\n处理摘要: 成功 {summary['succeeded']} 条, 失败 {summary['failed']} 条")
    print(f"最终数据: {len(df)} 条有效记录")

    vis = Visualizer()  # 不加载模型
    vis.plot_solubility_distribution(df, save_path="results/distribution.png", show=False)
    vis.plot_feature_scatter_matrix(df, save_path="results/scatter_matrix.png", show=False)
    vis.plot_correlation_heatmap(df, save_path="results/correlation_heatmap.png", show=False)

    # ============ Step 2: 模型训练 ============
    print("\n" + "=" * 60)
    print("Step 2: 模型训练")
    print("=" * 60)

    trainer = SolubilityTrainer()
    results = trainer.train(df)  # 内部已保存 test_indices_
    trainer.print_results()

    # 交叉验证（修复见下文）
    print("\n进行交叉验证...")
    cv_results = trainer.cross_validate(df)  # 修复后调用
    print(f"5折交叉验证: R² = {cv_results['mean_r2']:.4f} ± {cv_results['std_r2']:.4f}")

    # 保存模型
    trainer.save_model("models/solubility_model.pkl")

    # ============ Step 3: 模型评估（仅用测试集） ============
    print("\n" + "=" * 60)
    print("Step 3: 模型评估（基于测试集）")
    print("=" * 60)

    # 提取测试集
    test_df = df.iloc[trainer.test_indices_]

    evaluator = ModelEvaluator("models/solubility_model.pkl")
    print(evaluator.get_detailed_report(test_df))  # 传入测试集而非全量数据

    # 保存残差图
    vis = Visualizer(model_path="models/solubility_model.pkl")
    vis.plot_residuals(test_df, save_path="results/residuals.png", show=False)

    # ============ Step 4: 预测示例 ============
    print("\n" + "="*60)
    print("Step 4: 预测示例")
    print("="*60)

    predictor = SolubilityPredictor("models/solubility_model.pkl")

    # 测试几个常见化合物
    test_compounds = [
        ("乙醇", "CCO"),
        ("正丁烷", "CCCC"),
        ("苯", "c1ccccc1"),
        ("阿司匹林", "CC(=O)OC1=CC=CC=C1C(=O)O"),
        ("咖啡因", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"),
    ]

    print("\n预测结果:")
    print("-" * 70)
    print(f"{'化合物':<12} {'SMILES':<35} {'预测 logS':>12} {'实测 logS':>12}")
    print("-" * 70)

    # 如果有实测值，也显示出来
    for name, sm in test_compounds:
        preds, errors = predictor.predict_from_smiles(sm)
        if preds[0] is not None:
            # 尝试从数据集中查找实测值
            actual = None
            if 'measured_sol' in df.columns:
                match = df[df['SMILES'] == sm]
                if not match.empty:
                    actual = match.iloc[0]['measured_sol']

            pred_str = f"{preds[0]:>12.4f}"
            actual_str = f"{actual:>12.4f}" if actual is not None else " " * 12
            print(f"{name:<12} {sm:<35} {pred_str} {actual_str}")
        else:
            print(f"{name:<12} {sm:<35} {'计算失败':>12} {'':>12}")

    print("\n" + "="*60)
    print("✅ 所有步骤完成!")
    print("="*60)


if __name__ == "__main__":
    main()