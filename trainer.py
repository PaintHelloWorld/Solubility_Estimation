import pandas as pd
import pickle
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.pipeline import make_pipeline
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# ================ 常量定义 ================
FEATURE_COLUMNS = ['MW', 'AP', 'RB', 'clogP', 'hbd', 'hba']
TARGET_COLUMN = 'measured_sol'


class SolubilityTrainer:
    """溶解度预测模型训练器"""

    def __init__(self, feature_columns: list = None, target_column: str = None):
        self.feature_columns = feature_columns or FEATURE_COLUMNS
        self.target_column = target_column or TARGET_COLUMN
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        self.training_results = None
        self.train_indices_ = None
        self.test_indices_ = None

    def train(self, df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> dict:
        """
        训练模型，并保存训练/测试集的索引。
        """
        X = df[self.feature_columns]
        y = df[self.target_column]

        indices = np.arange(len(df))
        train_idx, test_idx = train_test_split(
            indices, test_size=test_size, random_state=random_state
        )

        self.train_indices_ = train_idx
        self.test_indices_ = test_idx

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.model = RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
            verbose=0
        )
        self.model.fit(X_train_scaled, y_train)

        y_train_pred = self.model.predict(X_train_scaled)
        y_test_pred = self.model.predict(X_test_scaled)

        results = {
            'train': self._calculate_metrics(y_train, y_train_pred),
            'test': self._calculate_metrics(y_test, y_test_pred),
            'feature_importance': dict(zip(self.feature_columns, self.model.feature_importances_)),
            'n_samples': len(df),
            'n_train': len(X_train),
            'n_test': len(X_test),
            'n_features': len(self.feature_columns)
        }

        self.is_trained = True
        self.training_results = results

        logger.info(f"训练完成! 测试集 R² = {results['test']['r2']:.4f}, RMSE = {results['test']['rmse']:.4f}")
        return results

    def _calculate_metrics(self, y_true, y_pred) -> dict:
        return {
            'r2': r2_score(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'within_1_log': np.mean(np.abs(y_true - y_pred) <= 1.0),
            'within_0_5_log': np.mean(np.abs(y_true - y_pred) <= 0.5)
        }

    def cross_validate(self, df: pd.DataFrame, cv: int = 5) -> dict:
        """使用 Pipeline 进行正确的交叉验证（无数据泄漏）"""
        X = df[self.feature_columns].values
        y = df[self.target_column].values

        pipeline = make_pipeline(
            StandardScaler(),
            RandomForestRegressor(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        )

        scores = cross_val_score(pipeline, X, y, cv=cv, scoring='r2')
        logger.info(f"{cv}折交叉验证: R² = {scores.mean():.4f} ± {scores.std():.4f}")

        return {
            'r2_scores': scores.tolist(),
            'mean_r2': scores.mean(),
            'std_r2': scores.std()
        }

    def save_model(self, filepath: str = "models/solubility_model.pkl"):
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用 train()")
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'training_results': self.training_results
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        logger.info(f"模型已保存到: {filepath}")

    def print_results(self):
        if self.training_results is None:
            print("请先训练模型")
            return
        results = self.training_results
        print("\n" + "=" * 60)
        print("模型训练结果")
        print("=" * 60)
        print(f"样本总数: {results['n_samples']}")
        print(f"训练集: {results['n_train']} 条, 测试集: {results['n_test']} 条")
        print(f"特征数: {results['n_features']}")
        print()
        print("性能指标:")
        print(f"  训练集 R²: {results['train']['r2']:.4f}, RMSE: {results['train']['rmse']:.4f}")
        print(f"  测试集 R²: {results['test']['r2']:.4f}, RMSE: {results['test']['rmse']:.4f}")
        print(f"  测试集 MAE: {results['test']['mae']:.4f}")
        print(f"  测试集 误差≤1.0 log: {results['test']['within_1_log']:.1%}")
        print(f"  测试集 误差≤0.5 log: {results['test']['within_0_5_log']:.1%}")
        print()
        print("特征重要性:")
        for feat, imp in sorted(results['feature_importance'].items(), key=lambda x: -x[1]):
            print(f"  {feat}: {imp:.4f}")
        print("=" * 60)


if __name__ == "__main__":
    df = pd.read_csv("data/processed_compound_data.csv")
    trainer = SolubilityTrainer()
    trainer.train(df)
    trainer.print_results()
    cv_results = trainer.cross_validate(df)
    print(f"\n交叉验证: R² = {cv_results['mean_r2']:.4f} ± {cv_results['std_r2']:.4f}")
    trainer.save_model()