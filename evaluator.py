import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """模型评估器（无可视化）"""

    def __init__(self, model_path: str):
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)

        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_columns = model_data['feature_columns']
        self.target_column = model_data.get('target_column', 'measured_sol')
        self.y_true = None
        self.y_pred = None
        self.residuals = None

    def evaluate(self, df: pd.DataFrame) -> dict:
        """评估模型"""
        X = df[self.feature_columns]
        y_true = df[self.target_column].values

        X_scaled = self.scaler.transform(X)
        y_pred = self.model.predict(X_scaled)

        self.y_true = y_true
        self.y_pred = y_pred
        self.residuals = y_true - y_pred

        metrics = {
            'r2': r2_score(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'within_1_log': np.mean(np.abs(y_true - y_pred) <= 1.0),
            'within_0_5_log': np.mean(np.abs(y_true - y_pred) <= 0.5),
            'n_samples': len(df)
        }

        logger.info(f"评估完成: R² = {metrics['r2']:.4f}, RMSE = {metrics['rmse']:.4f}")
        return metrics

    def get_detailed_report(self, df: pd.DataFrame) -> str:
        """生成详细报告"""
        metrics = self.evaluate(df)

        report = f"""
╔══════════════════════════════════════════════════════════════╗
║                 溶解度预测模型评估报告                         ║
╠══════════════════════════════════════════════════════════════╣
║  样本数:        {metrics['n_samples']}                         
║  R² (决定系数):  {metrics['r2']:.4f}                          
║  RMSE (均方根误差): {metrics['rmse']:.4f} log units           
║  MAE (平均绝对误差): {metrics['mae']:.4f} log units           
║  误差≤1.0 log的比例: {metrics['within_1_log']:.1%}            
║  误差≤0.5 log的比例: {metrics['within_0_5_log']:.1%}          
╚══════════════════════════════════════════════════════════════╝
        """
        return report