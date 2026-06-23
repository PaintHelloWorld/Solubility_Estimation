"""
数据处理器 - 从SMILES计算分子描述符
"""

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, Crippen
from typing import Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# ================ 常量定义 ================
# 输入输出文件名称（可在此修改）
INPUT_FILE_NAME = "data/original_compound_data.csv"  # 输入文件名，包含原始化合物数据
OUTPUT_FILE_NAME = "data/processed_compound_data.csv"  # 输出文件名，保存处理后的数据

# 列名常量定义（与你的rdkit_calculator保持一致）
COMPOUND_NAME_COLUMN = "compound_name"  # 化合物名称标识列
SMILES_COLUMN = "SMILES"
ACTUAL_SOLUBILITY_COLUMN = "measured_sol"  # 实验测得的溶解度（标签）
ESOL_SOLUBILITY_COLUMN = "ESOL_predicted_sol"  # ESOL方法预测的溶解度

# 特征列名（用于模型训练）
FEATURE_COLUMNS = ['MW', 'AP', 'RB', 'clogP', 'hbd', 'hba']


class DataProcessor:
    """数据处理器 - 从SMILES计算分子描述符"""

    def __init__(self):
        self.processed_data = None
        self.failed_count = 0
        self.succeeded_count = 0
        self.failed_indices = []  # 记录处理失败的索引

    def get_input_file(self, input_file_name: str) -> pd.DataFrame:
        """读取输入CSV文件"""
        df = pd.read_csv(input_file_name)
        logger.info(f"1. {input_file_name} 已读取完成！")
        return df

    def calculate_one_molecular_descriptors(self, smiles: str) -> Optional[
        Tuple[float, float, float, float, float, float]]:
        """
        计算一个分子的6个描述符

        Returns:
            (mw, ap, rb, clogp, hbd, hba) 或 None（计算失败时）
        """
        try:
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                return None

            # 1. 分子量 MW
            mw = Descriptors.MolWt(molecule)

            # 2. 芳香性比例 AP
            total_atoms = molecule.GetNumAtoms()
            aromatic_atoms = sum(1 for atom in molecule.GetAtoms() if atom.GetIsAromatic())
            ap = aromatic_atoms / total_atoms if total_atoms > 0 else 0.0

            # 3. 可旋转键数 RB
            rb = Lipinski.NumRotatableBonds(molecule)

            # 4. 脂水分配系数 clogP
            clogp = Crippen.MolLogP(molecule)

            # 5. 氢键供体数 hbd
            hbd = Descriptors.NumHDonors(molecule)

            # 6. 氢键受体数 hba
            hba = Descriptors.NumHAcceptors(molecule)

            return mw, ap, rb, clogp, hbd, hba

        except Exception as e:
            logger.warning(f"计算失败: {e}")
            return None

    def calculate_all_molecular_descriptors(self, df: pd.DataFrame) -> pd.DataFrame:
        """批量计算所有分子的描述符"""
        mw_list = []
        ap_list = []
        rb_list = []
        clogp_list = []
        hbd_list = []
        hba_list = []

        self.succeeded_count = 0
        self.failed_count = 0
        self.failed_indices = []

        for idx, row in df.iterrows():
            smiles = row[SMILES_COLUMN]
            result = self.calculate_one_molecular_descriptors(smiles)

            if result is not None:
                mw, ap, rb, clogp, hbd, hba = result
                mw_list.append(mw)
                ap_list.append(ap)
                rb_list.append(rb)
                clogp_list.append(clogp)
                hbd_list.append(hbd)
                hba_list.append(hba)
                self.succeeded_count += 1
            else:
                # 计算失败，填充NaN
                mw_list.append(None)
                ap_list.append(None)
                rb_list.append(None)
                clogp_list.append(None)
                hbd_list.append(None)
                hba_list.append(None)
                self.failed_count += 1
                self.failed_indices.append(idx)
                logger.warning(f"第 {idx + 1} 行化合物处理失败 (SMILES: {smiles})")

        # 添加描述符列
        df['MW'] = mw_list
        df['AP'] = ap_list
        df['RB'] = rb_list
        df['clogP'] = clogp_list
        df['hbd'] = hbd_list
        df['hba'] = hba_list

        logger.info(f"2. {len(df)}条化合物数据计算完成（成功{self.succeeded_count}，失败{self.failed_count}）！")

        return df

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """清理数据：删除计算失败的化合物"""
        # 删除特征列中有NaN的行
        df_clean = df.dropna(subset=FEATURE_COLUMNS)

        # 检查溶解度列是否有NaN
        if ACTUAL_SOLUBILITY_COLUMN in df_clean.columns:
            df_clean = df_clean.dropna(subset=[ACTUAL_SOLUBILITY_COLUMN])

        removed = len(df) - len(df_clean)
        if removed > 0:
            logger.info(f"清理数据: 删除了 {removed} 行无效数据")

        return df_clean

    def save_output_file(self, df: pd.DataFrame, output_file_name: str) -> None:
        """保存处理后的数据"""
        df.to_csv(output_file_name, index=False, encoding='utf-8-sig')
        logger.info(f"3. {output_file_name} 已保存完成！")

    def process(self, input_file: str = None, output_file: str = None) -> pd.DataFrame:
        """
        完整的处理流程

        Args:
            input_file: 输入文件路径，默认使用 INPUT_FILE_NAME
            output_file: 输出文件路径，默认使用 OUTPUT_FILE_NAME

        Returns:
            pd.DataFrame: 处理后的数据
        """
        input_file = input_file or INPUT_FILE_NAME
        output_file = output_file or OUTPUT_FILE_NAME

        try:
            # 1. 读取数据
            df = self.get_input_file(input_file)
        except FileNotFoundError:
            logger.error(f"找不到文件 {input_file}，请确保文件名及文件路径正确。")
            raise
        except Exception as e:
            logger.error(f"读取文件失败: {e}")
            raise

        try:
            # 2. 计算描述符
            df = self.calculate_all_molecular_descriptors(df)
        except Exception as e:
            logger.error(f"计算描述符失败: {e}")
            raise

        try:
            # 3. 清理数据
            df_clean = self.clean_data(df)

            # 4. 保存数据
            self.save_output_file(df_clean, output_file)

            self.processed_data = df_clean
            return df_clean

        except Exception as e:
            logger.error(f"保存文件失败: {e}")
            raise

    def get_summary(self) -> dict:
        """获取处理摘要"""
        return {
            'total_processed': self.succeeded_count + self.failed_count,
            'succeeded': self.succeeded_count,
            'failed': self.failed_count,
            'failed_indices': self.failed_indices
        }


def main():
    """可以单独运行"""
    processor = DataProcessor()
    df = processor.process()

    # 打印摘要
    summary = processor.get_summary()
    print("\n" + "=" * 50)
    print("处理完成！摘要:")
    print(f"  成功处理: {summary['succeeded']} 条")
    print(f"  处理失败: {summary['failed']} 条")
    if summary['failed'] > 0:
        print(f"  失败索引: {summary['failed_indices'][:10]}{'...' if len(summary['failed_indices']) > 10 else ''}")
    print(f"  最终数据: {len(processor.processed_data)} 条有效记录")
    print("=" * 50)


if __name__ == "__main__":
    main()