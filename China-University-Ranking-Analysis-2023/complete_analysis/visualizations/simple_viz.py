# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

# 设置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

# 加载数据
data_path = "F:/项目/数分项目/2023软科排名分析/data_storage/data.csv"
output_dir = "F:/项目/数分项目/2023软科排名分析/complete_analysis/visualizations/static"

data = pd.read_csv(data_path, encoding='utf-8')
data['学校名称'] = data['学校名称'].str.strip()

# 创建完整数据集
numeric_cols = ['总分', '办学层次', '人才培养', '办学资源', '国际竞争',
               '学科水平', '师资力量', '服务社会', '科学研究', '重大项目', '高端人才']
data_complete = data.dropna(subset=numeric_cols)

os.makedirs(output_dir, exist_ok=True)

print(f"加载数据: {data.shape[0]} 所高校")
print(f"完整数据: {data_complete.shape[0]} 所高校")

# 1. 概览仪表板
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('2023年软科排名数据概览仪表板', fontsize=16, fontweight='bold')

# 排名分布
axes[0, 0].hist(data['排名'], bins=30, color='#2E86AB', alpha=0.7)
axes[0, 0].set_title('高校排名分布')
axes[0, 0].set_xlabel('排名')
axes[0, 0].set_ylabel('高校数量')

# 总分分布
axes[0, 1].hist(data_complete['总分'], bins=30, color='#A23B72', alpha=0.7)
axes[0, 1].set_title('高校总分分布')
axes[0, 1].set_xlabel('总分')
axes[0, 1].set_ylabel('高校数量')

# 省市分布
province_counts = data['省市'].value_counts().head(10)
axes[0, 2].barh(range(len(province_counts)), province_counts.values, color='#F18F01')
axes[0, 2].set_yticks(range(len(province_counts)))
axes[0, 2].set_yticklabels(province_counts.index)
axes[0, 2].set_title('各省市高校数量TOP10')

# 学校类型分布
type_counts = data['学校类型'].value_counts()
axes[1, 0].pie(type_counts.values, labels=type_counts.index, autopct='%1.1f%%', startangle=90)
axes[1, 0].set_title('高校类型分布')

# 师资力量与排名关系
axes[1, 1].scatter(data_complete['师资力量'], data_complete['排名'], alpha=0.6)
z = np.polyfit(data_complete['师资力量'], data_complete['排名'], 1)
p = np.poly1d(z)
axes[1, 1].plot(data_complete['师资力量'], p(data_complete['师资力量']), "r--")
corr = data_complete['师资力量'].corr(data_complete['排名'])
axes[1, 1].set_title(f'师资力量与排名关系 (r={corr:.3f})')
axes[1, 1].set_xlabel('师资力量')
axes[1, 1].set_ylabel('排名')

# 关键指标对比
key_metrics = ['师资力量', '人才培养', '科学研究', '学科水平']
means = [data_complete[col].mean() for col in key_metrics]
axes[1, 2].bar(key_metrics, means, color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D'])
axes[1, 2].set_title('关键指标平均得分')
axes[1, 2].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'overview_dashboard.png'), dpi=300, bbox_inches='tight')
plt.close()

# 2. 相关性热图
plt.figure(figsize=(12, 10))
corr_matrix = data_complete[['排名', '总分', '师资力量', '人才培养', '科学研究', '学科水平', '国际竞争', '办学资源']].corr()

sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='RdBu_r', center=0, square=True, linewidths=0.5)
plt.title('关键指标相关性热图', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'), dpi=300, bbox_inches='tight')
plt.close()

# 3. 地理分布
province_stats = []
for province in data['省市'].unique():
    province_data = data[data['省市'] == province]
    stats = {
        '省市': province,
        '高校总数': len(province_data),
        '前100高校数': len(province_data[province_data['排名'] <= 100])
    }
    province_stats.append(stats)

province_df = pd.DataFrame(province_stats).sort_values('高校总数', ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('各省市高校分布分析', fontsize=14, fontweight='bold')

# 高校总数
top15 = province_df.head(15)
axes[0].bar(range(len(top15)), top15['高校总数'], color='#2E86AB')
axes[0].set_xticks(range(len(top15)))
axes[0].set_xticklabels(top15['省市'], rotation=45)
axes[0].set_title('各省市高校总数 (TOP15)')
axes[0].set_ylabel('高校数量')

# 前100高校数
quality = province_df[province_df['前100高校数'] > 0].sort_values('前100高校数', ascending=False)
axes[1].bar(range(len(quality)), quality['前100高校数'], color='#A23B72')
axes[1].set_xticks(range(len(quality)))
axes[1].set_xticklabels(quality['省市'], rotation=45)
axes[1].set_title('各省市前100名高校数')
axes[1].set_ylabel('前100名高校数')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'geographic_distribution.png'), dpi=300, bbox_inches='tight')
plt.close()

# 4. 排名分布分析
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('排名分布深度分析', fontsize=14, fontweight='bold')

# 排名分布
axes[0, 0].hist(data['排名'], bins=40, color='#2E86AB', alpha=0.7)
axes[0, 0].axvline(data['排名'].mean(), color='red', linestyle='--', label=f'平均: {data["排名"].mean():.1f}')
axes[0, 0].set_title('高校排名分布')
axes[0, 0].set_xlabel('排名')
axes[0, 0].set_ylabel('高校数量')
axes[0, 0].legend()

# 排名区间
bins = [0, 50, 100, 200, 300, 600]
labels = ['前50名', '51-100名', '101-200名', '201-300名', '300名以后']
data['排名区间'] = pd.cut(data['排名'], bins=bins, labels=labels, include_lowest=True)
ranking_counts = data['排名区间'].value_counts().sort_index()

axes[0, 1].bar(range(len(ranking_counts)), ranking_counts.values, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57'])
axes[0, 1].set_xticks(range(len(ranking_counts)))
axes[0, 1].set_xticklabels(ranking_counts.index, rotation=45)
axes[0, 1].set_title('各排名区间分布')
axes[0, 1].set_ylabel('高校数量')

# 总分与排名关系
axes[1, 0].scatter(data_complete['总分'], data_complete['排名'], alpha=0.6)
z = np.polyfit(data_complete['总分'], data_complete['排名'], 1)
p = np.poly1d(z)
axes[1, 0].plot(data_complete['总分'], p(data_complete['总分']), "r--")
axes[1, 0].set_title('总分与排名关系')
axes[1, 0].set_xlabel('总分')
axes[1, 0].set_ylabel('排名')

# 不同类型高校排名分布
for i, school_type in enumerate(['综合', '理工', '师范']):
    type_data = data[data['学校类型'] == school_type]
    axes[1, 1].hist(type_data['排名'], bins=20, alpha=0.6, label=school_type)

axes[1, 1].set_title('不同类型高校排名分布')
axes[1, 1].set_xlabel('排名')
axes[1, 1].set_ylabel('高校数量')
axes[1, 1].legend()

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'ranking_distribution.png'), dpi=300, bbox_inches='tight')
plt.close()

# 5. 类型对比
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('高校类型对比分析', fontsize=14, fontweight='bold')

# 类型数量分布
type_counts = data['学校类型'].value_counts()
axes[0, 0].bar(type_counts.index, type_counts.values, color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#85A778'])
axes[0, 0].set_title('各类型高校数量')
axes[0, 0].set_ylabel('高校数量')
axes[0, 0].tick_params(axis='x', rotation=45)

# 平均排名对比
type_ranking = data_complete.groupby('学校类型')['排名'].mean().sort_values()
axes[0, 1].bar(type_ranking.index, type_ranking.values, color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#85A778'])
axes[0, 1].set_title('各类型平均排名')
axes[0, 1].set_ylabel('平均排名')
axes[0, 1].tick_params(axis='x', rotation=45)

# 总分箱线图
type_order = data_complete.groupby('学校类型')['总分'].median().sort_values(ascending=False).index
box_data = [data_complete[data_complete['学校类型'] == t]['总分'] for t in type_order]
bp = axes[1, 0].boxplot(box_data, labels=type_order, patch_artist=True)
colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#85A778']
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
axes[1, 0].set_title('各类型总分分布')
axes[1, 0].set_ylabel('总分')
axes[1, 0].tick_params(axis='x', rotation=45)

# 师资力量对比
type_faculty = data_complete.groupby('学校类型')['师资力量'].mean().sort_values(ascending=False)
axes[1, 1].bar(type_faculty.index, type_faculty.values, color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#85A778'])
axes[1, 1].set_title('各类型平均师资力量')
axes[1, 1].set_ylabel('师资力量得分')
axes[1, 1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'type_comparison.png'), dpi=300, bbox_inches='tight')
plt.close()

print("可视化生成完成!")
print(f"输出目录: {output_dir}")
print("生成的文件:")
print("- overview_dashboard.png")
print("- correlation_heatmap.png")
print("- geographic_distribution.png")
print("- ranking_distribution.png")
print("- type_comparison.png")