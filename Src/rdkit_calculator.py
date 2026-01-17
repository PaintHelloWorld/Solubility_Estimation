import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, Crippen

# ================ 常量定义 ================
# 输入输出文件名称
INPUT_FILE_NAME = "original_compound_data.csv"  # 输入文件名，包含原始化合物数据
OUTPUT_FILE_NAME = "processed_compound_data.csv"  # 输出文件名，保存处理后的数据

# 列名常量定义（论文原文的CSV文件就是这么写的，也可以通过修改这些参数来调整）
COMPOUND_NAME_COLUMN = "Compound ID"  # 化合物名称标识列
ACTUAL_SOLUBILITY_COLUMN = "measured log(solubility:mol/L)"  # 实验测得的溶解度（目标变量）
ESOL_SOLUBILITY_COLUMN = "ESOL predicted log(solubility:mol/L)"  # ESOL方法预测的溶解度
SMILES_COLUMN = "SMILES"  # 化学结构表示（Simplified Molecular Input Line Entry System）


# ================ 函数定义 ================
def get_input_file(INPUT_FILE_NAME: str) -> pd.DataFrame:
    df = pd.read_csv(INPUT_FILE_NAME)
    print(f"1.{INPUT_FILE_NAME}已读取完成！")
    return df

def calculate_one_molecular_descriptors(smiles: str) -> tuple[float, float, float, float]:
    molecule = Chem.MolFromSmiles(smiles)

    mw = Descriptors.MolWt(molecule)# 1.mw
    total_atoms = molecule.GetNumAtoms()
    aromatic_atoms = sum(
        1 for atom in molecule.GetAtoms() if atom.GetIsAromatic())  # atom.GetIsAromatic() 返回True如果原子是芳香性的
    ap = aromatic_atoms / total_atoms# 2.ap
    rb = Lipinski.NumRotatableBonds(molecule)# 3.rb
    clogp = Crippen.MolLogP(molecule)# 4.clogp

    return mw, ap, rb, clogp

def calculate_all_molecular_descriptors(df: pd.DataFrame) -> None:
    mw_list = []  # 存储分子量
    ap_list = []  # 存储芳香性比例
    rb_list = []  # 存储可旋转键数
    clogp_list = []  # 存储clogP值

    processed_count = 0  # 成功处理的化合物数
    failed_count = 0  # 处理失败的化合物数
    
    for idx, row in df.iterrows():

        smiles = row[SMILES_COLUMN]
        try:
            mw, ap, rb, clogp = calculate_one_molecular_descriptors(smiles)
            mw_list.append(mw)
            ap_list.append(ap)
            rb_list.append(rb)
            clogp_list.append(clogp)

            processed_count += 1
        except Exception as e:
            print(f"  {e}: 第 {idx + 1} 行化合物处理失败 (SMILES: {smiles})")

            failed_count += 1

    df['MW'] = mw_list  # 分子量
    df['AP'] = ap_list  # 芳香性比例
    df['RB'] = rb_list  # 可旋转键数
    df['clogP'] = clogp_list  # 脂水分配系数

    print(f"2.{len(df)}条化合物数据计算已完成（成功{processed_count}，失败{failed_count}）！")
    
def save_output_file(df: pd.DataFrame, OUTPUT_FILE_NAME: str) -> None:
    df.to_csv(OUTPUT_FILE_NAME, index=False, encoding='utf-8-sig') # index=False: 不保存行索引
    print(f"3.{OUTPUT_FILE_NAME}已保存完成！")

def main():
    try:
        df = get_input_file(INPUT_FILE_NAME)
    except FileNotFoundError:
        print(f"找不到文件{INPUT_FILE_NAME}，请确保文件名及文件路径正确。")
        return
    except Exception as e:
        print(f"未知错误：{e}")
        return

    try:
        calculate_all_molecular_descriptors(df)
    except Exception as e:
        print(f"未知错误：{e}")
        return

    try:
        save_output_file(df, OUTPUT_FILE_NAME)
    except Exception as e:
        print(f"未知错误：{e}")
        return

if __name__ == "__main__":
    main()