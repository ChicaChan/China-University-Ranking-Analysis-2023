#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
静态图表生成模块

创建时间：2025-10-02
版本：1.0
作者：数据分析助手
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
import os

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

# 颜色配置
COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72',
    'accent': '#F18F01',
    'success': '#C73E1D',
    'warning': '#85A778',
    'info': '#6C7B7F',
    'palette': ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#85A778', '#6C7B7F'],
    'university_types': {
        '综合': '#2E86AB',
        '理工': '#A23B72',
        '师范': '#F18F01',
        '农业': '#C73E1D',
        '林业': '#85A778'
    },
    'policy_types': {
        '985': '#8B0000',
        '211': '#DAA520',
        '双一流': '#4169E1',
        '普通': '#696969'
    }
}

def create_clustering_visualizations(data_complete, output_dir):
    """创建聚类分析可视化"""
    print("  - 生成聚类分析可视化...")

    if len(data_complete) == 0:
        print("    警告：没有完整数据用于聚类分析")
        return

    # 准备聚类数据
    cluster_features = ['师资力量', '人才培养', '科学研究', '学科水平', '国际竞争']
    X = data_complete[cluster_features].copy()

    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 执行K-means聚类
    n_clusters = 3
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(X_scaled)

    # 添加聚类标签
    data_with_clusters = data_complete.copy()
    data_with_clusters['聚类'] = clusters
    data_with_clusters['聚类标签'] = ['群体' + str(i+1) for i in clusters]

    # PCA降维
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    # 创建聚类可视化
    fig, axes = plt.subplots(2, 2, figsize=(18, 16))
    fig.suptitle('高校聚类分析可视化', fontsize=16, fontweight='bold')

    # 1. PCA聚类散点图
    colors = [COLORS['palette'][i] for i in clusters]
    scatter = axes[0, 0].scatter(X_pca[:, 0], X_pca[:, 1], c=colors, alpha=0.7, s=60)

    # 添加聚类中心
    centers_pca = pca.transform(kmeans.cluster_centers_)
    axes[0, 0].scatter(centers_pca[:, 0], centers_pca[:, 1],
                      c='red', marker='x', s=200, linewidths=3, label='聚类中心')

    axes[0, 0].set_xlabel(f'第一主成分 (解释方差: {pca.explained_variance_ratio_[0]:.2%})')
    axes[0, 0].set_ylabel(f'第二主成分 (解释方差: {pca.explained_variance_ratio_[1]:.2%})')
    axes[0, 0].set_title('基于PCA的高校聚类分布', fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 2. 聚类特征雷达图
    cluster_means = data_with_clusters.groupby('聚类')[cluster_features].mean()

    # 设置雷达图
    angles = np.linspace(0, 2 * np.pi, len(cluster_features), endpoint=False)
    angles = np.concatenate((angles, [angles[0]]))

    ax_radar = plt.subplot(2, 2, 2, projection='polar')
    for i in range(n_clusters):
        values = cluster_means.iloc[i].values
        values = np.concatenate((values, [values[0]]))

        ax_radar.plot(angles, values, 'o-', linewidth=2,
                     label=f'群体{i+1}', color=COLORS['palette'][i])
        ax_radar.fill(angles, values, alpha=0.25, color=COLORS['palette'][i])

    ax_radar.set_xticks(angles[:-1])
    ax_radar.set_xticklabels(cluster_features)
    ax_radar.set_title('各聚类群体特征对比', fontweight='bold', y=1.08)
    ax_radar.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

    # 3. 聚类箱线图对比
    cluster_data = []
    cluster_labels = []
    for feature in cluster_features:
        for cluster_id in range(n_clusters):
            cluster_subset = data_with_clusters[data_with_clusters['聚类'] == cluster_id]
            cluster_data.extend(cluster_subset[feature].values)
            cluster_labels.extend([f'{feature}\n群体{cluster_id+1}'] * len(cluster_subset))

    # 创建DataFrame用于seaborn
    box_df = pd.DataFrame({
        '特征群体': cluster_labels,
        '数值': cluster_data
    })

    # 提取特征名和群体信息
    box_df['特征'] = box_df['特征群体'].str.split('\n').str[0]
    box_df['群体'] = box_df['特征群体'].str.split('\n').str[1]

    sns.boxplot(data=box_df, x='特征', y='数值', hue='群体',
               palette=COLORS['palette'][:n_clusters], ax=axes[1, 0])
    axes[1, 0].set_title('各聚类群体指标分布对比', fontweight='bold')
    axes[1, 0].set_xlabel('评估指标')
    axes[1, 0].set_ylabel('得分')
    axes[1, 0].tick_params(axis='x', rotation=45)
    axes[1, 0].grid(True, alpha=0.3)

    # 4. 聚类与排名关系
    for i in range(n_clusters):
        cluster_subset = data_with_clusters[data_with_clusters['聚类'] == i]
        axes[1, 1].scatter(cluster_subset['总分'], cluster_subset['排名'],
                          label=f'群体{i+1}', color=COLORS['palette'][i],
                          alpha=0.7, s=60)

    axes[1, 1].set_xlabel('总分')
    axes[1, 1].set_ylabel('排名')
    axes[1, 1].set_title('聚类群体与排名总分关系', fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'static', 'cluster_analysis.png'),
               dpi=300, bbox_inches='tight')
    plt.close()

    # 创建详细聚类特征分析
    create_detailed_cluster_analysis(data_with_clusters, cluster_features, output_dir)

def create_detailed_cluster_analysis(data_with_clusters, cluster_features, output_dir):
    """创建详细聚类特征分析"""

    fig, axes = plt.subplots(2, 3, figsize=(20, 14))
    fig.suptitle('高校聚类群体详细特征分析', fontsize=16, fontweight='bold')

    n_clusters = data_with_clusters['聚类'].nunique()

    # 1. 各聚类排名分布
    for i in range(n_clusters):
        cluster_subset = data_with_clusters[data_with_clusters['聚类'] == i]
        axes[0, 0].hist(cluster_subset['排名'], bins=20, alpha=0.7,
                       label=f'群体{i+1}', color=COLORS['palette'][i])

    axes[0, 0].set_xlabel('排名')
    axes[0, 0].set_ylabel('高校数量')
    axes[0, 0].set_title('各聚类群体排名分布', fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 2. 各聚类总分分布
    for i in range(n_clusters):
        cluster_subset = data_with_clusters[data_with_clusters['聚类'] == i]
        axes[0, 1].hist(cluster_subset['总分'], bins=20, alpha=0.7,
                       label=f'群体{i+1}', color=COLORS['palette'][i])

    axes[0, 1].set_xlabel('总分')
    axes[0, 1].set_ylabel('高校数量')
    axes[0, 1].set_title('各聚类群体总分分布', fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 3. 聚类中高校类型分布
    cluster_type_counts = data_with_clusters.groupby(['聚类', '学校类型']).size().unstack(fill_value=0)

    x = np.arange(n_clusters)
    width = 0.15
    type_colors = [COLORS['university_types'].get(t, COLORS['info']) for t in cluster_type_counts.columns]

    for i, school_type in enumerate(cluster_type_counts.columns):
        axes[0, 2].bar(x + i * width, cluster_type_counts[school_type],
                      width, label=school_type, color=type_colors[i], alpha=0.8)

    axes[0, 2].set_xlabel('聚类群体')
    axes[0, 2].set_ylabel('高校数量')
    axes[0, 2].set_title('各聚类群体中高校类型分布', fontweight='bold')
    axes[0, 2].set_xticks(x + width * len(cluster_type_counts.columns) / 2)
    axes[0, 2].set_xticklabels([f'群体{i+1}' for i in range(n_clusters)])
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)

    # 4. 聚类中政策类型分布
    cluster_policy_counts = data_with_clusters.groupby(['聚类', '政策类型']).size().unstack(fill_value=0)

    policy_colors = [COLORS['policy_types'].get(p, COLORS['info']) for p in cluster_policy_counts.columns]

    for i, policy_type in enumerate(cluster_policy_counts.columns):
        axes[1, 0].bar(x + i * width, cluster_policy_counts[policy_type],
                      width, label=policy_type, color=policy_colors[i], alpha=0.8)

    axes[1, 0].set_xlabel('聚类群体')
    axes[1, 0].set_ylabel('高校数量')
    axes[1, 0].set_title('各聚类群体中政策类型分布', fontweight='bold')
    axes[1, 0].set_xticks(x + width * len(cluster_policy_counts.columns) / 2)
    axes[1, 0].set_xticklabels([f'群体{i+1}' for i in range(n_clusters)])
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # 5. 聚类地理分布
    cluster_province_counts = data_with_clusters.groupby(['聚类', '省市']).size().unstack(fill_value=0)
    top_provinces = cluster_province_counts.sum().nlargest(10).index

    cluster_top_provinces = cluster_province_counts[top_provinces]

    bottom = np.zeros(len(top_provinces))
    for i in range(n_clusters):
        axes[1, 1].bar(top_provinces, cluster_top_provinces.loc[i],
                      bottom=bottom, label=f'群体{i+1}',
                      color=COLORS['palette'][i], alpha=0.8)
        bottom += cluster_top_provinces.loc[i]

    axes[1, 1].set_xlabel('省市')
    axes[1, 1].set_ylabel('高校数量')
    axes[1, 1].set_title('各聚类群体地理分布 (TOP10省市)', fontweight='bold')
    axes[1, 1].set_xticklabels(top_provinces, rotation=45, ha='right')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    # 6. 聚类统计摘要
    cluster_summary = data_with_clusters.groupby('聚类').agg({
        '排名': ['mean', 'min', 'max'],
        '总分': ['mean', 'min', 'max'],
        '学校名称': 'count'
    }).round(1)

    # 显示统计表格
    axes[1, 2].axis('tight')
    axes[1, 2].axis('off')

    # 准备表格数据
    table_data = []
    for i in range(n_clusters):
        row = [
            f'群体{i+1}',
            f"{int(cluster_summary.loc[i, ('学校名称', 'count')])}所",
            f"{cluster_summary.loc[i, ('排名', 'mean')]:.1f}",
            f"{cluster_summary.loc[i, ('排名', 'min')]:.0f}-{cluster_summary.loc[i, ('排名', 'max')]:.0f}",
            f"{cluster_summary.loc[i, ('总分', 'mean')]:.1f}",
            f"{cluster_summary.loc[i, ('总分', 'min')]:.1f}-{cluster_summary.loc[i, ('总分', 'max')]:.1f}"
        ]
        table_data.append(row)

    table = axes[1, 2].table(cellText=table_data,
                           colLabels=['群体', '高校数', '平均排名', '排名范围', '平均总分', '总分范围'],
                           cellLoc='center',
                           loc='center')

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)

    # 设置表格样式
    for i in range(len(table_data)):
        for j in range(len(table_data[i])):
            table[(i+1, j)].set_facecolor(COLORS['palette'][i])
            table[(i+1, j)].set_alpha(0.3)

    axes[1, 2].set_title('聚类群体统计摘要', fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'static', 'detailed_cluster_analysis.png'),
               dpi=300, bbox_inches='tight')
    plt.close()

def create_ranking_distribution_visualizations(data, data_complete, output_dir):
    """创建排名分布分析可视化"""
    print("  - 生成排名分布分析可视化...")

    fig, axes = plt.subplots(2, 3, figsize=(20, 14))
    fig.suptitle('2023年软科排名分布深度分析', fontsize=16, fontweight='bold')

    # 1. 整体排名分布直方图
    axes[0, 0].hist(data['排名'], bins=50, color=COLORS['primary'], alpha=0.7, edgecolor='black')
    axes[0, 0].axvline(data['排名'].mean(), color='red', linestyle='--', linewidth=2, label=f'平均排名: {data["排名"].mean():.1f}')
    axes[0, 0].axvline(data['排名'].median(), color='orange', linestyle='--', linewidth=2, label=f'中位排名: {data["排名"].median():.1f}')
    axes[0, 0].set_xlabel('排名')
    axes[0, 0].set_ylabel('高校数量')
    axes[0, 0].set_title('高校排名整体分布', fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 2. 按排名区间分组分析
    ranking_bins = [0, 50, 100, 200, 300, 400, 500, 600]
    ranking_labels = ['前50名', '51-100名', '101-200名', '201-300名', '301-400名', '401-500名', '500名以后']

    data_binned = data.copy()
    data_binned['排名区间'] = pd.cut(data_binned['排名'], bins=ranking_bins, labels=ranking_labels, include_lowest=True)
    ranking_counts = data_binned['排名区间'].value_counts().sort_index()

    bars = axes[0, 1].bar(range(len(ranking_counts)), ranking_counts.values,
                         color=COLORS['palette'][:len(ranking_counts)], alpha=0.8)
    axes[0, 1].set_xticks(range(len(ranking_counts)))
    axes[0, 1].set_xticklabels(ranking_counts.index, rotation=45, ha='right')
    axes[0, 1].set_ylabel('高校数量')
    axes[0, 1].set_title('各排名区间高校数量分布', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)

    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        axes[0, 1].text(bar.get_x() + bar.get_width()/2., height,
                       f'{int(height)}', ha='center', va='bottom')

    # 3. 总分分布分析
    if len(data_complete) > 0:
        axes[0, 2].hist(data_complete['总分'], bins=30, color=COLORS['secondary'], alpha=0.7, edgecolor='black')
        axes[0, 2].axvline(data_complete['总分'].mean(), color='red', linestyle='--', linewidth=2,
                          label=f'平均总分: {data_complete["总分"].mean():.1f}')
        axes[0, 2].axvline(data_complete['总分'].median(), color='orange', linestyle='--', linewidth=2,
                          label=f'中位总分: {data_complete["总分"].median():.1f}')
        axes[0, 2].set_xlabel('总分')
        axes[0, 2].set_ylabel('高校数量')
        axes[0, 2].set_title('高校总分分布', fontweight='bold')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)

    # 4. 不同类型高校排名分布对比
    school_types = data['学校类型'].value_counts().index[:5]  # 取前5种类型
    for i, school_type in enumerate(school_types):
        type_data = data[data['学校类型'] == school_type]
        axes[1, 0].hist(type_data['排名'], bins=20, alpha=0.6,
                       label=school_type, color=COLORS['university_types'].get(school_type, COLORS['palette'][i]))

    axes[1, 0].set_xlabel('排名')
    axes[1, 0].set_ylabel('高校数量')
    axes[1, 0].set_title('不同类型高校排名分布对比', fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # 5. 排名与总分关系散点图
    if len(data_complete) > 0:
        scatter = axes[1, 1].scatter(data_complete['总分'], data_complete['排名'],
                                   c=data_complete['学校类型'].map(COLORS['university_types']),
                                   alpha=0.7, s=50)

        # 添加回归线
        z = np.polyfit(data_complete['总分'], data_complete['排名'], 1)
        p = np.poly1d(z)
        axes[1, 1].plot(data_complete['总分'], p(data_complete['总分']),
                       "r--", alpha=0.8, linewidth=2)

        # 计算相关系数
        corr = data_complete['总分'].corr(data_complete['排名'])
        axes[1, 1].text(0.05, 0.95, f'相关系数: {corr:.3f}', transform=axes[1, 1].transAxes,
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
                       fontsize=12, fontweight='bold')

        axes[1, 1].set_xlabel('总分')
        axes[1, 1].set_ylabel('排名')
        axes[1, 1].set_title('排名与总分关系分析', fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)

    # 6. 分位数分析
    if len(data_complete) > 0:
        # 计算各指标的分位数
        metrics = ['总分', '师资力量', '人才培养', '科学研究', '学科水平']
        percentiles = [25, 50, 75, 90, 95]

        percentile_data = []
        for metric in metrics:
            for p in percentiles:
                percentile_data.append([metric, p, np.percentile(data_complete[metric], p)])

        percentile_df = pd.DataFrame(percentile_data, columns=['指标', '分位数', '值'])

        # 创建分位数图
        for metric in metrics:
            metric_data = percentile_df[percentile_df['指标'] == metric]
            axes[1, 2].plot(metric_data['分位数'], metric_data['值'],
                           marker='o', linewidth=2, markersize=8, label=metric)

        axes[1, 2].set_xlabel('分位数 (%)')
        axes[1, 2].set_ylabel('得分')
        axes[1, 2].set_title('关键指标分位数分析', fontweight='bold')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'static', 'ranking_distribution.png'),
               dpi=300, bbox_inches='tight')
    plt.close()

def create_type_comparison_visualizations(data, data_complete, output_dir):
    """创建高校类型对比可视化"""
    print("  - 生成高校类型对比可视化...")

    fig, axes = plt.subplots(2, 3, figsize=(20, 14))
    fig.suptitle('高校类型全面对比分析', fontsize=16, fontweight='bold')

    # 1. 各类型高校数量分布
    type_counts = data['学校类型'].value_counts()
    colors_type = [COLORS['university_types'].get(t, COLORS['info']) for t in type_counts.index]

    bars = axes[0, 0].bar(type_counts.index, type_counts.values, color=colors_type, alpha=0.8)
    axes[0, 0].set_title('各类型高校数量分布', fontweight='bold')
    axes[0, 0].set_ylabel('高校数量')
    axes[0, 0].tick_params(axis='x', rotation=45)
    axes[0, 0].grid(True, alpha=0.3)

    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        axes[0, 0].text(bar.get_x() + bar.get_width()/2., height,
                       f'{int(height)}', ha='center', va='bottom')

    # 2. 各类型高校平均排名对比
    if len(data_complete) > 0:
        type_ranking = data_complete.groupby('学校类型')['排名'].mean().sort_values()
        colors_ranking = [COLORS['university_types'].get(t, COLORS['info']) for t in type_ranking.index]

        bars = axes[0, 1].bar(type_ranking.index, type_ranking.values, color=colors_ranking, alpha=0.8)
        axes[0, 1].set_title('各类型高校平均排名对比', fontweight='bold')
        axes[0, 1].set_ylabel('平均排名')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(True, alpha=0.3)

        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            axes[0, 1].text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.1f}', ha='center', va='bottom')

    # 3. 各类型高校总分箱线图
    if len(data_complete) > 0:
        type_order = data_complete.groupby('学校类型')['总分'].median().sort_values(ascending=False).index
        box_data = []
        box_colors = []
        for school_type in type_order:
            type_data = data_complete[data_complete['学校类型'] == school_type]['总分']
            box_data.append(type_data)
            box_colors.append(COLORS['university_types'].get(school_type, COLORS['info']))

        bp = axes[0, 2].boxplot(box_data, labels=type_order, patch_artist=True)
        for patch, color in zip(bp['boxes'], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        axes[0, 2].set_title('各类型高校总分分布对比', fontweight='bold')
        axes[0, 2].set_ylabel('总分')
        axes[0, 2].tick_params(axis='x', rotation=45)
        axes[0, 2].grid(True, alpha=0.3)

    # 4. 各类型高校在不同排名区间的分布
    ranking_bins = [0, 50, 100, 200, 300, 600]
    ranking_labels = ['前50名', '51-100名', '101-200名', '201-300名', '300名以后']

    data_with_bins = data.copy()
    data_with_bins['排名区间'] = pd.cut(data_with_bins['排名'], bins=ranking_bins, labels=ranking_labels, include_lowest=True)

    # 计算各类型在各排名区间的分布
    type_ranking_dist = pd.crosstab(data_with_bins['学校类型'], data_with_bins['排名区间'], normalize='index') * 100

    # 堆叠条形图
    bottom = np.zeros(len(type_ranking_dist.index))
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57']

    for i, ranking_range in enumerate(type_ranking_dist.columns):
        axes[1, 0].bar(type_ranking_dist.index, type_ranking_dist[ranking_range],
                      bottom=bottom, label=ranking_range, color=colors[i % len(colors)], alpha=0.8)
        bottom += type_ranking_dist[ranking_range]

    axes[1, 0].set_title('各类型高校排名区间分布比例', fontweight='bold')
    axes[1, 0].set_ylabel('比例 (%)')
    axes[1, 0].tick_params(axis='x', rotation=45)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # 5. 各类型高校关键指标雷达图
    if len(data_complete) > 0:
        key_metrics = ['师资力量', '人才培养', '科学研究', '学科水平', '国际竞争']
        type_means = data_complete.groupby('学校类型')[key_metrics].mean()

        # 选择前5种类型进行对比
        top_types = type_means.index[:5]

        angles = np.linspace(0, 2 * np.pi, len(key_metrics), endpoint=False)
        angles = np.concatenate((angles, [angles[0]]))

        ax_radar = plt.subplot(2, 3, 5, projection='polar')

        for i, school_type in enumerate(top_types):
            values = type_means.loc[school_type].values
            values = np.concatenate((values, [values[0]]))

            # 标准化数值
            max_vals = type_means.max().values
            max_vals = np.concatenate((max_vals, [max_vals[0]]))
            values_norm = values / max_vals

            ax_radar.plot(angles, values_norm, 'o-', linewidth=2,
                         label=school_type,
                         color=COLORS['university_types'].get(school_type, COLORS['palette'][i]))
            ax_radar.fill(angles, values_norm, alpha=0.25,
                         color=COLORS['university_types'].get(school_type, COLORS['palette'][i]))

        ax_radar.set_xticks(angles[:-1])
        ax_radar.set_xticklabels(key_metrics)
        ax_radar.set_title('各类型高校关键指标对比', fontweight='bold', y=1.08)
        ax_radar.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

    # 6. 政策支持情况对比
    policy_type_data = []
    for school_type in data['学校类型'].value_counts().index[:5]:
        type_data = data[data['学校类型'] == school_type]
        policy_stats = {
            '学校类型': school_type,
            '985数量': len(type_data[type_data['是否985'] == '985']),
            '211数量': len(type_data[type_data['是否211'] == '211']),
            '双一流数量': len(type_data[type_data['是否双一流'] == '双一流']),
            '总数量': len(type_data)
        }
        policy_stats['985比例'] = policy_stats['985数量'] / policy_stats['总数量'] * 100
        policy_stats['211比例'] = policy_stats['211数量'] / policy_stats['总数量'] * 100
        policy_stats['双一流比例'] = policy_stats['双一流数量'] / policy_stats['总数量'] * 100

        policy_type_data.append(policy_stats)

    policy_df = pd.DataFrame(policy_type_data)

    x = np.arange(len(policy_df))
    width = 0.25

    bars1 = axes[1, 2].bar(x - width, policy_df['985比例'], width, label='985比例',
                          color='#8B0000', alpha=0.8)
    bars2 = axes[1, 2].bar(x, policy_df['211比例'], width, label='211比例',
                          color='#DAA520', alpha=0.8)
    bars3 = axes[1, 2].bar(x + width, policy_df['双一流比例'], width, label='双一流比例',
                          color='#4169E1', alpha=0.8)

    axes[1, 2].set_xticks(x)
    axes[1, 2].set_xticklabels(policy_df['学校类型'], rotation=45, ha='right')
    axes[1, 2].set_ylabel('比例 (%)')
    axes[1, 2].set_title('各类型高校政策支持情况对比', fontweight='bold')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'static', 'type_comparison.png'),
               dpi=300, bbox_inches='tight')
    plt.close()

def create_all_static_visualizations(data, data_complete, output_dir):
    """生成所有静态可视化"""
    from geographic_plots import create_geographic_visualizations

    print("开始生成静态可视化...")

    # 1. 聚类分析可视化
    create_clustering_visualizations(data_complete, output_dir)

    # 2. 排名分布分析
    create_ranking_distribution_visualizations(data, data_complete, output_dir)

    # 3. 高校类型对比
    create_type_comparison_visualizations(data, data_complete, output_dir)

    # 4. 地理空间分析（从地理模块导入）
    create_geographic_visualizations(data, data_complete, output_dir)

    print("所有静态可视化生成完成！")

if __name__ == "__main__":
    print("静态可视化模块测试完成")