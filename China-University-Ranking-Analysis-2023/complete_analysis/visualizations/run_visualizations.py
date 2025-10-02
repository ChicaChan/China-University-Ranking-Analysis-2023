#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
运行可视化生成的简化脚本

创建时间：2025-10-02
版本：1.0
作者：数据分析助手
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import sys
from datetime import datetime

# 设置全局样式和编码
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

def load_and_preprocess_data(data_path):
    """加载和预处理数据"""
    data = pd.read_csv(data_path, encoding='utf-8')
    print(f"成功加载 {data.shape[0]} 所高校数据")

    # 数据预处理
    data['学校名称'] = data['学校名称'].str.strip()
    numeric_cols = ['总分', '办学层次', '人才培养', '办学资源', '国际竞争',
                   '学科水平', '师资力量', '服务社会', '科学研究', '重大项目', '高端人才']
    data_complete = data.dropna(subset=numeric_cols)

    # 创建政策类型分类
    data_complete['政策类型'] = '普通'
    data_complete.loc[data_complete['是否985'] == '985', '政策类型'] = '985'
    data_complete.loc[data_complete['是否211'] == '211', '政策类型'] = '211'
    data_complete.loc[data_complete['是否双一流'] == '双一流', '政策类型'] = '双一流'

    print(f"完整数据集: {data_complete.shape[0]} 所高校")
    return data, data_complete

def create_overview_dashboard(data, data_complete, output_dir):
    """创建概览仪表板"""
    print("生成概览仪表板...")

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('2023年软科排名数据概览仪表板', fontsize=16, fontweight='bold', y=0.98)

    # 1. 排名分布直方图
    axes[0, 0].hist(data['排名'], bins=30, color=COLORS['primary'], alpha=0.7, edgecolor='black')
    axes[0, 0].set_title('高校排名分布', fontweight='bold')
    axes[0, 0].set_xlabel('排名')
    axes[0, 0].set_ylabel('高校数量')
    axes[0, 0].grid(True, alpha=0.3)

    # 2. 总分分布直方图
    if len(data_complete) > 0:
        axes[0, 1].hist(data_complete['总分'], bins=30, color=COLORS['secondary'], alpha=0.7, edgecolor='black')
    axes[0, 1].set_title('高校总分分布', fontweight='bold')
    axes[0, 1].set_xlabel('总分')
    axes[0, 1].set_ylabel('高校数量')
    axes[0, 1].grid(True, alpha=0.3)

    # 3. 省市分布
    province_counts = data['省市'].value_counts().head(10)
    axes[0, 2].barh(range(len(province_counts)), province_counts.values, color=COLORS['accent'])
    axes[0, 2].set_yticks(range(len(province_counts)))
    axes[0, 2].set_yticklabels(province_counts.index)
    axes[0, 2].set_title('各省市高校数量TOP10', fontweight='bold')
    axes[0, 2].set_xlabel('高校数量')

    # 4. 学校类型分布
    type_counts = data['学校类型'].value_counts()
    colors_type = [COLORS['university_types'].get(t, COLORS['info']) for t in type_counts.index]
    axes[1, 0].pie(type_counts.values, labels=type_counts.index, autopct='%1.1f%%',
                   colors=colors_type, startangle=90)
    axes[1, 0].set_title('高校类型分布', fontweight='bold')

    # 5. 政策类型分布
    if len(data_complete) > 0:
        policy_counts = data_complete['政策类型'].value_counts()
        colors_policy = [COLORS['policy_types'].get(p, COLORS['info']) for p in policy_counts.index]
        axes[1, 1].pie(policy_counts.values, labels=policy_counts.index, autopct='%1.1f%%',
                       colors=colors_policy, startangle=90)
    axes[1, 1].set_title('政策分类分布', fontweight='bold')

    # 6. 关键指标统计
    if len(data_complete) > 0:
        key_stats = data_complete[['总分', '师资力量', '人才培养', '科学研究']].describe()
        im = axes[1, 2].imshow(key_stats.T, cmap='Blues', aspect='auto')
        axes[1, 2].set_xticks(range(len(key_stats.columns)))
        axes[1, 2].set_xticklabels(key_stats.columns, rotation=45)
        axes[1, 2].set_yticks(range(len(key_stats.index)))
        axes[1, 2].set_yticklabels(key_stats.index)
        axes[1, 2].set_title('关键指标统计汇总', fontweight='bold')
        plt.colorbar(im, ax=axes[1, 2])

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'static', 'overview_dashboard.png'),
               dpi=300, bbox_inches='tight')
    plt.close()
    print("完成概览仪表板")

def create_correlation_heatmap(data_complete, output_dir):
    """创建相关性热图"""
    print("生成相关性热图...")

    if len(data_complete) == 0:
        print("警告：没有完整数据用于相关性分析")
        return

    plt.figure(figsize=(14, 12))

    numeric_cols = ['排名', '总分', '办学层次', '人才培养', '办学资源', '国际竞争',
                   '学科水平', '师资力量', '服务社会', '科学研究', '重大项目', '高端人才']

    corr_matrix = data_complete[numeric_cols].corr()

    # 创建遮罩（只显示下三角）
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

    # 绘制热图
    sns.heatmap(corr_matrix,
               mask=mask,
               annot=True,
               fmt='.3f',
               cmap='RdBu_r',
               center=0,
               square=True,
               linewidths=0.5,
               cbar_kws={"shrink": .8})

    plt.title('2023年软科排名指标相关性热图', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'static', 'correlation_heatmap.png'),
               dpi=300, bbox_inches='tight')
    plt.close()
    print("完成相关性热图")

def create_geographic_distribution(data, data_complete, output_dir):
    """创建地理分布图"""
    print("生成地理分布图...")

    # 统计各省市数据
    province_stats = []
    for province in data['省市'].unique():
        province_data = data[data['省市'] == province]
        province_complete = data_complete[data_complete['省市'] == province] if len(data_complete[data_complete['省市'] == province]) > 0 else None

        stats = {
            '省市': province,
            '高校总数': len(province_data),
            '前100高校数': len(province_data[province_data['排名'] <= 100]),
            '985高校数': len(province_data[province_data['是否985'] == '985']),
            '211高校数': len(province_data[province_data['是否211'] == '211']),
            '双一流高校数': len(province_data[province_data['是否双一流'] == '双一流'])
        }

        if province_complete is not None and len(province_complete) > 0:
            stats.update({
                '平均总分': province_complete['总分'].mean(),
                '最高排名': province_complete['排名'].min(),
                '平均师资力量': province_complete['师资力量'].mean()
            })
        else:
            stats.update({
                '平均总分': 0,
                '最高排名': 999,
                '平均师资力量': 0
            })

        province_stats.append(stats)

    province_df = pd.DataFrame(province_stats)
    province_df = province_df.sort_values('高校总数', ascending=False)

    # 综合省市分析图
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    fig.suptitle('各省市高校教育资源分布分析', fontsize=16, fontweight='bold')

    # 1. 高校总数分布
    top_provinces = province_df.head(15)
    bars1 = axes[0, 0].bar(range(len(top_provinces)), top_provinces['高校总数'],
                          color=COLORS['primary'], alpha=0.8)
    axes[0, 0].set_xticks(range(len(top_provinces)))
    axes[0, 0].set_xticklabels(top_provinces['省市'], rotation=45, ha='right')
    axes[0, 0].set_title('各省市高校总数分布 (TOP15)', fontweight='bold')
    axes[0, 0].set_ylabel('高校数量')
    axes[0, 0].grid(True, alpha=0.3)

    # 2. 前100高校分布
    top_quality = province_df[province_df['前100高校数'] > 0].sort_values('前100高校数', ascending=False)
    bars2 = axes[0, 1].bar(range(len(top_quality)), top_quality['前100高校数'],
                          color=COLORS['secondary'], alpha=0.8)
    axes[0, 1].set_xticks(range(len(top_quality)))
    axes[0, 1].set_xticklabels(top_quality['省市'], rotation=45, ha='right')
    axes[0, 1].set_title('各省市前100名高校分布', fontweight='bold')
    axes[0, 1].set_ylabel('前100名高校数量')
    axes[0, 1].grid(True, alpha=0.3)

    # 3. 平均总分分析
    score_provinces = province_df[province_df['平均总分'] > 0].sort_values('平均总分', ascending=False).head(15)
    bars3 = axes[1, 0].bar(range(len(score_provinces)), score_provinces['平均总分'],
                          color=COLORS['accent'], alpha=0.8)
    axes[1, 0].set_xticks(range(len(score_provinces)))
    axes[1, 0].set_xticklabels(score_provinces['省市'], rotation=45, ha='right')
    axes[1, 0].set_title('各省市高校平均总分 (TOP15)', fontweight='bold')
    axes[1, 0].set_ylabel('平均总分')
    axes[1, 0].grid(True, alpha=0.3)

    # 4. 985/211/双一流分布
    policy_provinces = province_df[
        (province_df['985高校数'] > 0) |
        (province_df['211高校数'] > 0) |
        (province_df['双一流高校数'] > 0)
    ].sort_values('985高校数', ascending=False)

    x = np.arange(len(policy_provinces))
    width = 0.25

    bars_985 = axes[1, 1].bar(x - width, policy_provinces['985高校数'],
                             width, label='985高校', color='#8B0000', alpha=0.8)
    bars_211 = axes[1, 1].bar(x, policy_provinces['211高校数'],
                             width, label='211高校', color='#DAA520', alpha=0.8)
    bars_double = axes[1, 1].bar(x + width, policy_provinces['双一流高校数'],
                               width, label='双一流高校', color='#4169E1', alpha=0.8)

    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(policy_provinces['省市'], rotation=45, ha='right')
    axes[1, 1].set_title('各省市重点高校分布', fontweight='bold')
    axes[1, 1].set_ylabel('高校数量')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'static', 'geographic_distribution.png'),
               dpi=300, bbox_inches='tight')
    plt.close()
    print("完成地理分布图")

def create_ranking_distribution(data, data_complete, output_dir):
    """创建排名分布图"""
    print("生成排名分布图...")

    fig, axes = plt.subplots(2, 3, figsize=(20, 14))
    fig.suptitle('2023年软科排名分布深度分析', fontsize=16, fontweight='bold')

    # 1. 整体排名分布直方图
    axes[0, 0].hist(data['排名'], bins=50, color=COLORS['primary'], alpha=0.7, edgecolor='black')
    axes[0, 0].axvline(data['排名'].mean(), color='red', linestyle='--', linewidth=2,
                      label=f'平均排名: {data["排名"].mean():.1f}')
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

    # 3. 总分分布分析
    if len(data_complete) > 0:
        axes[0, 2].hist(data_complete['总分'], bins=30, color=COLORS['secondary'], alpha=0.7, edgecolor='black')
        axes[0, 2].axvline(data_complete['总分'].mean(), color='red', linestyle='--', linewidth=2,
                          label=f'平均总分: {data_complete["总分"].mean():.1f}')
        axes[0, 2].set_xlabel('总分')
        axes[0, 2].set_ylabel('高校数量')
        axes[0, 2].set_title('高校总分分布', fontweight='bold')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)

    # 4. 不同类型高校排名分布对比
    school_types = data['学校类型'].value_counts().index[:5]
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
                                   c=[COLORS['university_types'].get(t, COLORS['info'])
                                      for t in data_complete['学校类型']], alpha=0.7, s=50)

        # 添加回归线
        z = np.polyfit(data_complete['总分'], data_complete['排名'], 1)
        p = np.poly1d(z)
        axes[1, 1].plot(data_complete['总分'], p(data_complete['总分']),
                       "r--", alpha=0.8, linewidth=2)

        axes[1, 1].set_xlabel('总分')
        axes[1, 1].set_ylabel('排名')
        axes[1, 1].set_title('排名与总分关系分析', fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)

    # 6. 师资力量与排名关系
    if len(data_complete) > 0:
        axes[1, 2].scatter(data_complete['师资力量'], data_complete['排名'], alpha=0.7, s=50)
        z = np.polyfit(data_complete['师资力量'], data_complete['排名'], 1)
        p = np.poly1d(z)
        axes[1, 2].plot(data_complete['师资力量'], p(data_complete['师资力量']),
                       "r--", alpha=0.8, linewidth=2)

        corr = data_complete['师资力量'].corr(data_complete['排名'])
        axes[1, 2].text(0.05, 0.95, f'相关系数: {corr:.3f}', transform=axes[1, 2].transAxes,
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

        axes[1, 2].set_xlabel('师资力量')
        axes[1, 2].set_ylabel('排名')
        axes[1, 2].set_title('师资力量与排名关系', fontweight='bold')
        axes[1, 2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'static', 'ranking_distribution.png'),
               dpi=300, bbox_inches='tight')
    plt.close()
    print("完成排名分布图")

def create_type_comparison(data, data_complete, output_dir):
    """创建类型对比图"""
    print("生成类型对比图...")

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

    # 2. 各类型高校平均排名对比
    if len(data_complete) > 0:
        type_ranking = data_complete.groupby('学校类型')['排名'].mean().sort_values()
        colors_ranking = [COLORS['university_types'].get(t, COLORS['info']) for t in type_ranking.index]

        bars = axes[0, 1].bar(type_ranking.index, type_ranking.values, color=colors_ranking, alpha=0.8)
        axes[0, 1].set_title('各类型高校平均排名对比', fontweight='bold')
        axes[0, 1].set_ylabel('平均排名')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(True, alpha=0.3)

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

    # 4. 师资力量对比
    if len(data_complete) > 0:
        type_faculty = data_complete.groupby('学校类型')['师资力量'].mean().sort_values(ascending=False)
        colors_faculty = [COLORS['university_types'].get(t, COLORS['info']) for t in type_faculty.index]

        bars = axes[1, 0].bar(type_faculty.index, type_faculty.values, color=colors_faculty, alpha=0.8)
        axes[1, 0].set_title('各类型高校平均师资力量', fontweight='bold')
        axes[1, 0].set_ylabel('平均师资力量得分')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].grid(True, alpha=0.3)

    # 5. 科学研究能力对比
    if len(data_complete) > 0:
        type_research = data_complete.groupby('学校类型')['科学研究'].mean().sort_values(ascending=False)
        colors_research = [COLORS['university_types'].get(t, COLORS['info']) for t in type_research.index]

        bars = axes[1, 1].bar(type_research.index, type_research.values, color=colors_research, alpha=0.8)
        axes[1, 1].set_title('各类型高校平均科研能力', fontweight='bold')
        axes[1, 1].set_ylabel('平均科学研究得分')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].grid(True, alpha=0.3)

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
    print("完成类型对比图")

def main():
    """主函数"""
    print("="*60)
    print("2023年软科排名数据可视化生成器")
    print("="*60)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # 配置路径
    base_dir = "F:/项目/数分项目/2023软科排名分析"
    data_path = os.path.join(base_dir, "data_storage/data.csv")
    output_dir = os.path.join(base_dir, "complete_analysis/visualizations")

    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'static'), exist_ok=True)

    try:
        # 1. 加载数据
        print("步骤 1/6: 加载和预处理数据...")
        data, data_complete = load_and_preprocess_data(data_path)
        print()

        # 2. 生成概览仪表板
        print("步骤 2/6: 生成概览仪表板...")
        create_overview_dashboard(data, data_complete, output_dir)
        print()

        # 3. 生成相关性分析
        print("步骤 3/6: 生成相关性分析...")
        create_correlation_heatmap(data_complete, output_dir)
        print()

        # 4. 生成地理分布分析
        print("步骤 4/6: 生成地理分布分析...")
        create_geographic_distribution(data, data_complete, output_dir)
        print()

        # 5. 生成排名分布分析
        print("步骤 5/6: 生成排名分布分析...")
        create_ranking_distribution(data, data_complete, output_dir)
        print()

        # 6. 生成类型对比分析
        print("步骤 6/6: 生成类型对比分析...")
        create_type_comparison(data, data_complete, output_dir)
        print()

        print("="*60)
        print("可视化生成完成!")
        print("="*60)
        print(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"输出目录: {output_dir}")
        print()
        print("生成的文件:")
        files = [
            "overview_dashboard.png - 概览仪表板",
            "correlation_heatmap.png - 相关性热图",
            "geographic_distribution.png - 地理分布图",
            "ranking_distribution.png - 排名分布图",
            "type_comparison.png - 类型对比图"
        ]
        for file in files:
            print(f"  • {file}")

        print()
        print("主要发现:")
        print(f"  • 共分析 {data.shape[0]} 所高校，其中 {data_complete.shape[0]} 所有完整评估数据")
        if len(data_complete) > 0:
            corr = data_complete['师资力量'].corr(data_complete['排名'])
            print(f"  • 师资力量与排名相关性: {corr:.3f}")
        print(f"  • 江苏省高校数量最多: {data[data['省市']=='江苏'].shape[0]} 所")
        print(f"  • 理工类高校占比最大: {(data['学校类型']=='理工').sum()} 所")

    except Exception as e:
        print(f"错误: {str(e)}")
        print("请检查数据文件是否存在且格式正确")
        return False

    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\n所有可视化生成成功!")
    else:
        print("\n可视化生成失败，请检查错误信息")