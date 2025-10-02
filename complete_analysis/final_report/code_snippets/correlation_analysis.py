# 相关性分析关键代码

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

def analyze_correlations(df):
    """
    执行相关性分析

    Parameters:
    df (pd.DataFrame): 数据框

    Returns:
    dict: 相关性分析结果
    """
    # 选择数值型变量
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    # 计算相关性矩阵
    corr_matrix = df[numeric_cols].corr()

    # 找出与排名相关性最强的因素
    if '2023排名' in corr_matrix.columns:
        ranking_corr = corr_matrix['2023排名'].sort_values()

        print("与排名相关性最强的因素:")
        print(ranking_corr.head(10))

        # 师资力量与排名的关系
        faculty_corr = ranking_corr.get('师资规模与结构', None)
        if faculty_corr:
            print(f"\n师资力量与排名相关性: {faculty_corr:.3f}")

    # 强相关性对识别
    strong_correlations = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) > 0.7:  # 强相关性阈值
                strong_correlations.append({
                    'var1': corr_matrix.columns[i],
                    'var2': corr_matrix.columns[j],
                    'correlation': corr_val
                })

    return {
        'correlation_matrix': corr_matrix,
        'strong_correlations': strong_correlations,
        'ranking_correlations': ranking_corr if '2023排名' in corr_matrix.columns else None
    }

def plot_correlation_heatmap(corr_matrix, save_path=None):
    """
    绘制相关性热图

    Parameters:
    corr_matrix (pd.DataFrame): 相关性矩阵
    save_path (str): 保存路径
    """
    plt.figure(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='RdBu_r',
                center=0, square=True, linewidths=.5,
                cbar_kws={"shrink": .8})

    plt.title('变量间相关性热图', fontsize=16, pad=20)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()

# 使用示例
if __name__ == "__main__":
    # 加载数据
    df = pd.read_csv("data_storage/data.csv")

    # 执行相关性分析
    results = analyze_correlations(df)

    # 绘制热图
    plot_correlation_heatmap(results['correlation_matrix'])