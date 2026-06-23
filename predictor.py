import pandas as pd
import pickle
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, Crippen
from typing import Union, List, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SolubilityPredictor:
    """溶解度预测器"""

    def __init__(self, model_path: str):
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)

        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_columns = model_data['feature_columns']

    def _smiles_to_features(self, smiles: str) -> Optional[List[float]]:
        """从SMILES计算特征"""
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None

            features = []

            # MW
            features.append(Descriptors.MolWt(mol))

            # AP
            total_atoms = mol.GetNumAtoms()
            aromatic_atoms = sum(1 for atom in mol.GetAtoms() if atom.GetIsAromatic())
            features.append(aromatic_atoms / total_atoms if total_atoms > 0 else 0.0)

            # RB
            features.append(Lipinski.NumRotatableBonds(mol))

            # clogP
            features.append(Crippen.MolLogP(mol))

            # hbd
            features.append(Descriptors.NumHDonors(mol))

            # hba
            features.append(Descriptors.NumHAcceptors(mol))

            return features

        except Exception as e:
            logger.warning(f"计算特征失败 (SMILES: {smiles[:30]}...): {e}")
            return None

    def predict_from_smiles(self, smiles: Union[str, List[str]]) -> Tuple[List[Optional[float]], List[Optional[str]]]:
        """从SMILES预测溶解度"""
        if isinstance(smiles, str):
            smiles = [smiles]

        predictions = []
        errors = []

        for sm in smiles:
            features = self._smiles_to_features(sm)

            if features is None:
                predictions.append(None)
                errors.append(f"无法解析SMILES: {sm}")
                continue

            features_scaled = self.scaler.transform([features])
            pred = self.model.predict(features_scaled)[0]
            predictions.append(pred)
            errors.append(None)

        return predictions, errors

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """批量预测"""
        X = df[self.feature_columns]
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)

        df_pred = df.copy()
        df_pred['predicted_logS'] = predictions
        return df_pred


if __name__ == "__main__":
    predictor = SolubilityPredictor("models/solubility_model.pkl")

    test_smiles = ["CCO", "CCCC", "c1ccccc1"]
    preds, errors = predictor.predict_from_smiles(test_smiles)

    for sm, pred in zip(test_smiles, preds):
        print(f"SMILES: {sm:15} → logS = {pred:.4f}" if pred is not None else f"SMILES: {sm} → 失败")