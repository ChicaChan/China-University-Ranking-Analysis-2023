# 数据加载和预处理示例代码

import pandas as pd
import numpy as np

def load_university_data(file_path):
    """
    加载软科大学排名数据

    Parameters:
    file_path (str): 数据文件路径

    Returns:
    pd.DataFrame: 清洗后的数据框
    """
    # 加载数据
    df = pd.read_csv(file_path, encoding='utf-8')

    # 数据清洗
    # 1. 去除学校名称前后空格
    df['学校名称'] = df['学校名称'].str.strip()

    # 2. 标准化985/211字段
    df['是否985'] = df['是否985'].map({'是': 1, '否': 0, np.nan: 0})
    df['是否211'] = df['是否211'].map({'是': 1, '否': 0, np.nan: 0})

    # 3. 处理缺失值
    numeric_columns = ['总分', '办学层次', '学科水平', '办学资源',
                      '师资规模与结构', '人才培养', '科学研究',
                      '服务社会', '高端人才', '重大项目与成果',
                      '国际竞争力']

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    return df

# 使用示例
if __name__ == "__main__":
    data = load_university_data("data_storage/data.csv")
    print(f"数据规模: {data.shape}")
    print(f"缺失值统计:\n{data.isnull().sum()}")