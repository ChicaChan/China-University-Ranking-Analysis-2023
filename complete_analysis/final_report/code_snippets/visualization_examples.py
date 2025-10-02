# 可视化示例代码

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def create_ranking_distribution(df):
    """
    创建排名分布图
    """
    plt.figure(figsize=(12, 6))

    # 创建排名区间
    df['排名区间'] = pd.cut(df['2023排名'],
                         bins=[0, 50, 100, 200, 300, 500, 1000],
                         labels=['前50', '51-100', '101-200',
                               '201-300', '301-500', '500+'])

    # 绘制条形图
    ranking_counts = df['排名区间'].value_counts().sort_index()
    bars = plt.bar(ranking_counts.index, ranking_counts.values,
                   color=['#FF6B6B', '#4ECDC4', '#45B7D1',
                         '#FFA07A', '#98D8C8', '#F7DC6F'])

    plt.title('2023软科排名分布情况', fontsize=16, fontweight='bold')
    plt.xlabel('排名区间', fontsize=12)
    plt.ylabel('高校数量', fontsize=12)
    plt.grid(axis='y', alpha=0.3)

    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{int(height)}', ha='center', va='bottom')

    plt.tight_layout()
    return plt.gcf()

def create_geographic_distribution(df):
    """
    创建地理分布图
    """
    # 统计各省市高校数量和平均分
    geo_stats = df.groupby('省市').agg({
        '学校名称': 'count',
        '总分': 'mean'
    }).round(2)
    geo_stats.columns = ['高校数量', '平均总分']
    geo_stats = geo_stats.sort_values('高校数量', ascending=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # 高校数量前10省市
    top_10_count = geo_stats.head(10)
    bars1 = ax1.bar(range(len(top_10_count)), top_10_count['高校数量'],
                    color='skyblue')
    ax1.set_xlabel('省市', fontsize=12)
    ax1.set_ylabel('高校数量', fontsize=12)
    ax1.set_title('各省市高校数量排名（前10）', fontsize=14)
    ax1.set_xticks(range(len(top_10_count)))
    ax1.set_xticklabels(top_10_count.index, rotation=45)

    # 添加数值标签
    for i, bar in enumerate(bars1):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{int(height)}', ha='center', va='bottom')

    # 平均分前10省市
    top_10_score = geo_stats.sort_values('平均总分', ascending=False).head(10)
    bars2 = ax2.bar(range(len(top_10_score)), top_10_score['平均总分'],
                    color='lightcoral')
    ax2.set_xlabel('省市', fontsize=12)
    ax2.set_ylabel('平均总分', fontsize=12)
    ax2.set_title('各省市高校平均总分排名（前10）', fontsize=14)
    ax2.set_xticks(range(len(top_10_score)))
    ax2.set_xticklabels(top_10_score.index, rotation=45)

    # 添加数值标签
    for i, bar in enumerate(bars2):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 2,
                f'{height:.1f}', ha='center', va='bottom')

    plt.tight_layout()
    return fig

def create_interactive_scatter(df):
    """
    创建交互式散点图 - 师资力量vs排名
    """
    # 过滤有效数据
    valid_data = df.dropna(subset=['师资规模与结构', '2023排名', '总分'])

    fig = px.scatter(valid_data,
                    x='师资规模与结构',
                    y='总分',
                    color='学校类型',
                    size='2023排名',
                    hover_data=['学校名称', '省市'],
                    title='师资力量与总分关系 (气泡大小表示排名)',
                    labels={
                        '师资规模与结构': '师资规模与结构得分',
                        '总分': '总分',
                        '学校类型': '高校类型'
                    })

    fig.update_layout(
        title_font_size=16,
        xaxis_title_font_size=14,
        yaxis_title_font_size=14,
        legend_title_font_size=14
    )

    return fig

# 使用示例
if __name__ == "__main__":
    # 加载数据
    df = pd.read_csv("data_storage/data.csv")

    # 创建静态图表
    fig1 = create_ranking_distribution(df)
    fig1.savefig("ranking_distribution.png", dpi=300, bbox_inches='tight')

    fig2 = create_geographic_distribution(df)
    fig2.savefig("geographic_distribution.png", dpi=300, bbox_inches='tight')

    # 创建交互式图表
    fig3 = create_interactive_scatter(df)
    fig3.write_html("interactive_scatter.html")

    plt.show()