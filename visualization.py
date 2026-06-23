import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.metrics import r2_score

# 设置中文字体（确保系统有对应字体）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class Visualizer:
    """可视化工具（生成报告所需图表）"""

    def __init__(self, model_path: str = None):
        """
        如果提供 model_path，则加载模型用于残差图绘制；
        若不提供，则仅用于数据探索性绘图。
        """
        self.model = None
        self.scaler = None
        self.feature_columns = None
        self.target_column = 'measured_sol'

        if model_path:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.feature_columns = model_data['feature_columns']
            self.target_column = model_data.get('target_column', 'measured_sol')

    def plot_solubility_distribution(self, df: pd.DataFrame, save_path: str = None, show: bool = True):
        """
        4.1 实测溶解度分布（直方图 + 密度曲线）
        """
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(df['measured_sol'], kde=True, bins=30, color='steelblue', edgecolor='black', alpha=0.7, ax=ax)
        ax.axvline(df['measured_sol'].mean(), color='red', linestyle='--', label=f'均值 = {df["measured_sol"].mean():.2f}')
        ax.set_xlabel('实测 logS')
        ax.set_ylabel('频数')
        ax.set_title('化合物水溶性实测值分布')
        ax.legend()
        self._save_or_show(fig, save_path, show)

    def plot_feature_scatter_matrix(self, df: pd.DataFrame, save_path: str = None, show: bool = True):
        """
        4.2 特征与目标变量关系（散点图矩阵）
        仅显示每个特征与 measured_sol 的关系，并添加平滑曲线。
        """
        feature_cols = ['MW', 'AP', 'RB', 'clogP', 'hbd', 'hba']
        n_features = len(feature_cols)
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        for i, feat in enumerate(feature_cols):
            ax = axes[i]
            sns.regplot(x=df[feat], y=df['measured_sol'], scatter_kws={'alpha':0.5, 's':20},
                        line_kws={'color':'red'}, lowess=True, ax=ax)
            ax.set_xlabel(feat)
            ax.set_ylabel('实测 logS')
            ax.set_title(f'{feat} vs logS')

        plt.tight_layout()
        self._save_or_show(fig, save_path, show)

    def plot_correlation_heatmap(self, df: pd.DataFrame, save_path: str = None, show: bool = True):
        """
        4.3 特征相关性热力图（包含目标变量）
        """
        cols = ['MW', 'AP', 'RB', 'clogP', 'hbd', 'hba', 'measured_sol']
        corr = df[cols].corr()
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5, ax=ax)
        ax.set_title('特征与目标变量相关性热力图')
        self._save_or_show(fig, save_path, show)

    def plot_residuals(self, df: pd.DataFrame, save_path: str = None, show: bool = True):
        """
        4.4 模型残差分析图（需先加载模型）
        """
        if self.model is None:
            raise ValueError("需要加载模型才能绘制残差图，请传入 model_path")

        X = df[self.feature_columns]
        y_true = df[self.target_column].values
        X_scaled = self.scaler.transform(X)
        y_pred = self.model.predict(X_scaled)
        residuals = y_true - y_pred

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # 1. 实测 vs 预测
        ax1 = axes[0, 0]
        ax1.scatter(y_true, y_pred, alpha=0.6, s=20)
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='理想预测')
        ax1.set_xlabel('实测 logS')
        ax1.set_ylabel('预测 logS')
        ax1.set_title(f'实测 vs 预测 (R^2 = {r2_score(y_true, y_pred):.4f})')
        ax1.legend()

        # 2. 残差分布
        ax2 = axes[0, 1]
        ax2.hist(residuals, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
        ax2.axvline(0, color='red', linestyle='--')
        ax2.set_xlabel('残差 (实测 - 预测)')
        ax2.set_ylabel('频数')
        ax2.set_title('残差分布')

        # 3. 残差 vs 预测值
        ax3 = axes[1, 0]
        ax3.scatter(y_pred, residuals, alpha=0.6, s=20)
        ax3.axhline(0, color='red', linestyle='--')
        ax3.set_xlabel('预测值')
        ax3.set_ylabel('残差')
        ax3.set_title('残差 vs 预测值')

        # 4. 特征重要性
        ax4 = axes[1, 1]
        importance = self.model.feature_importances_
        features = self.feature_columns
        sorted_idx = np.argsort(importance)
        ax4.barh([features[i] for i in sorted_idx], [importance[i] for i in sorted_idx])
        ax4.set_xlabel('特征重要性')
        ax4.set_title('随机森林特征重要性')

        plt.tight_layout()
        self._save_or_show(fig, save_path, show)

    @staticmethod
    def _save_or_show(fig, save_path: str, show: bool):
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存至: {save_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)


# 方便单独运行测试
if __name__ == "__main__":
    # 示例：使用处理后的数据生成图表
    df = pd.read_csv("data/processed_compound_data.csv")

    vis = Visualizer(model_path="models/solubility_model.pkl")

    # 生成4.1
    vis.plot_solubility_distribution(df, save_path="results/distribution.png", show=False)

    # 生成4.2
    vis.plot_feature_scatter_matrix(df, save_path="results/scatter_matrix.png", show=False)

    # 生成4.3
    vis.plot_correlation_heatmap(df, save_path="results/correlation_heatmap.png", show=False)

    # 生成4.4（需要加载模型）
    vis.plot_residuals(df, save_path="results/residuals.png", show=False)

    print("所有可视化图表已生成！")