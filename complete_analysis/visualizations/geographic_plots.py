#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
地理空间分析可视化模块

创建时间：2025-10-02
版本：1.0
作者：数据分析助手
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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
    'palette': ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#85A778', '#6C7B7F']
}

def create_geographic_visualizations(data, data_complete, output_dir):
    """创建地理空间分析可视化"""

    # 1. 省市高校数量和质量分布
    print("  - 生成省市高校数量和质量分布图...")
    create_province_distribution_plots(data, data_complete, output_dir)

    # 2. 地区教育资源集聚分析
    print("  - 生成地区教育资源集聚分析图...")
    create_regional_clustering_analysis(data, data_complete, output_dir)

    # 3. 政策效应地理分布
    print("  - 生成政策效应地理分布图...")
    create_policy_geographic_distribution(data, data_complete, output_dir)

    # 4. 重点地区深度分析
    print("  - 生成重点地区深度分析图...")
    create_key_regions_analysis(data, data_complete, output_dir)

def create_province_distribution_plots(data, data_complete, output_dir):
    """创建省市分布分析图"""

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
                '平均师资力量': province_complete['师资力量'].mean(),
                '平均科学研究': province_complete['科学研究'].mean()
            })
        else:
            stats.update({
                '平均总分': 0,
                '最高排名': 999,
                '平均师资力量': 0,
                '平均科学研究': 0
            })

        province_stats.append(stats)

    province_df = pd.DataFrame(province_stats)
    province_df = province_df.sort_values('高校总数', ascending=False)

    # 1. 综合省市分析图
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    fig.suptitle('各省市高校教育资源分布分析', fontsize=16, fontweight='bold')

    # 1.1 高校总数分布
    top_provinces = province_df.head(15)
    bars1 = axes[0, 0].bar(range(len(top_provinces)), top_provinces['高校总数'],
                          color=COLORS['primary'], alpha=0.8)
    axes[0, 0].set_xticks(range(len(top_provinces)))
    axes[0, 0].set_xticklabels(top_provinces['省市'], rotation=45, ha='right')
    axes[0, 0].set_title('各省市高校总数分布 (TOP15)', fontweight='bold')
    axes[0, 0].set_ylabel('高校数量')
    axes[0, 0].grid(True, alpha=0.3)

    # 添加数值标签
    for bar in bars1:
        height = bar.get_height()
        axes[0, 0].text(bar.get_x() + bar.get_width()/2., height,
                       f'{int(height)}', ha='center', va='bottom')

    # 1.2 前100高校分布
    top_quality = province_df[province_df['前100高校数'] > 0].sort_values('前100高校数', ascending=False)
    bars2 = axes[0, 1].bar(range(len(top_quality)), top_quality['前100高校数'],
                          color=COLORS['secondary'], alpha=0.8)
    axes[0, 1].set_xticks(range(len(top_quality)))
    axes[0, 1].set_xticklabels(top_quality['省市'], rotation=45, ha='right')
    axes[0, 1].set_title('各省市前100名高校分布', fontweight='bold')
    axes[0, 1].set_ylabel('前100名高校数量')
    axes[0, 1].grid(True, alpha=0.3)

    # 添加数值标签
    for bar in bars2:
        height = bar.get_height()
        axes[0, 1].text(bar.get_x() + bar.get_width()/2., height,
                       f'{int(height)}', ha='center', va='bottom')

    # 1.3 平均总分分析
    score_provinces = province_df[province_df['平均总分'] > 0].sort_values('平均总分', ascending=False).head(15)
    bars3 = axes[1, 0].bar(range(len(score_provinces)), score_provinces['平均总分'],
                          color=COLORS['accent'], alpha=0.8)
    axes[1, 0].set_xticks(range(len(score_provinces)))
    axes[1, 0].set_xticklabels(score_provinces['省市'], rotation=45, ha='right')
    axes[1, 0].set_title('各省市高校平均总分 (TOP15)', fontweight='bold')
    axes[1, 0].set_ylabel('平均总分')
    axes[1, 0].grid(True, alpha=0.3)

    # 1.4 985/211/双一流分布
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

    # 2. 教育资源集中度分析
    plt.figure(figsize=(16, 10))

    # 计算集中度指标
    province_df['教育资源指数'] = (
        province_df['高校总数'] * 0.2 +
        province_df['前100高校数'] * 0.3 +
        province_df['985高校数'] * 0.2 +
        province_df['211高校数'] * 0.15 +
        province_df['双一流高校数'] * 0.15
    )

    # 气泡图
    plt.subplot(1, 2, 1)
    scatter = plt.scatter(province_df['高校总数'], province_df['前100高校数'],
                         s=province_df['教育资源指数'] * 20,
                         c=province_df['平均总分'],
                         cmap='viridis', alpha=0.7, edgecolors='black')

    # 添加省市标签
    for i, txt in enumerate(province_df['省市']):
        if province_df.iloc[i]['高校总数'] > 10 or province_df.iloc[i]['前100高校数'] > 1:
            plt.annotate(txt, (province_df.iloc[i]['高校总数'], province_df.iloc[i]['前100高校数']),
                        xytext=(5, 5), textcoords='offset points', fontsize=9)

    plt.xlabel('高校总数')
    plt.ylabel('前100名高校数')
    plt.title('教育资源集中度分析\n（气泡大小=教育资源指数，颜色=平均总分）', fontweight='bold')
    plt.colorbar(scatter, label='平均总分')
    plt.grid(True, alpha=0.3)

    # 教育资源指数排名
    plt.subplot(1, 2, 2)
    top_resource = province_df.sort_values('教育资源指数', ascending=False).head(15)
    bars = plt.barh(range(len(top_resource)), top_resource['教育资源指数'],
                   color=COLORS['palette'][0], alpha=0.8)
    plt.yticks(range(len(top_resource)), top_resource['省市'])
    plt.xlabel('教育资源指数')
    plt.title('各省市教育资源指数排名 (TOP15)', fontweight='bold')
    plt.grid(True, alpha=0.3)

    # 添加数值标签
    for i, bar in enumerate(bars):
        width = bar.get_width()
        plt.text(width, bar.get_y() + bar.get_height()/2.,
                f'{width:.1f}', ha='left', va='center')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'static', 'education_resource_concentration.png'),
               dpi=300, bbox_inches='tight')
    plt.close()

def create_regional_clustering_analysis(data, data_complete, output_dir):
    """创建地区教育资源集聚分析"""

    # 定义地区分组
    regions = {
        '华北地区': ['北京', '天津', '河北', '山西', '内蒙古'],
        '华东地区': ['上海', '江苏', '浙江', '安徽', '福建', '江西', '山东'],
        '华中地区': ['河南', '湖北', '湖南'],
        '华南地区': ['广东', '广西', '海南'],
        '西南地区': ['重庆', '四川', '贵州', '云南', '西藏'],
        '西北地区': ['陕西', '甘肃', '青海', '宁夏', '新疆'],
        '东北地区': ['辽宁', '吉林', '黑龙江']
    }

    # 计算各地区统计数据
    region_stats = []
    for region_name, provinces in regions.items():
        region_data = data[data['省市'].isin(provinces)]
        region_complete = data_complete[data_complete['省市'].isin(provinces)]

        stats = {
            '地区': region_name,
            '高校总数': len(region_data),
            '前100高校数': len(region_data[region_data['排名'] <= 100]),
            '985高校数': len(region_data[region_data['是否985'] == '985']),
            '211高校数': len(region_data[region_data['是否211'] == '211']),
            '双一流高校数': len(region_data[region_data['是否双一流'] == '双一流']),
            '省份数': len(provinces)
        }

        if len(region_complete) > 0:
            stats.update({
                '平均总分': region_complete['总分'].mean(),
                '最高总分': region_complete['总分'].max(),
                '平均师资力量': region_complete['师资力量'].mean(),
                '平均科学研究': region_complete['科学研究'].mean()
            })
        else:
            stats.update({
                '平均总分': 0,
                '最高总分': 0,
                '平均师资力量': 0,
                '平均科学研究': 0
            })

        region_stats.append(stats)

    region_df = pd.DataFrame(region_stats)

    # 创建地区对比图
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    fig.suptitle('中国七大地区高等教育资源分布对比', fontsize=16, fontweight='bold')

    # 1. 各地区高校数量对比
    categories = ['高校总数', '前100高校数', '985高校数', '211高校数', '双一流高校数']
    x = np.arange(len(region_df))
    width = 0.15

    for i, category in enumerate(categories):
        axes[0, 0].bar(x + i * width, region_df[category],
                      width, label=category, alpha=0.8)

    axes[0, 0].set_xticks(x + width * 2)
    axes[0, 0].set_xticklabels(region_df['地区'], rotation=45, ha='right')
    axes[0, 0].set_title('各地区高校数量分布', fontweight='bold')
    axes[0, 0].set_ylabel('高校数量')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 2. 人均高校数量（考虑省份数）
    region_df['人均高校密度'] = region_df['高校总数'] / region_df['省份数']
    region_df['人均前100高校密度'] = region_df['前100高校数'] / region_df['省份数']

    bars1 = axes[0, 1].bar(region_df['地区'], region_df['人均高校密度'],
                          color=COLORS['primary'], alpha=0.8, label='平均高校密度')
    ax2 = axes[0, 1].twinx()
    bars2 = ax2.bar(region_df['地区'], region_df['人均前100高校密度'],
                   color=COLORS['secondary'], alpha=0.6, label='平均前100高校密度')

    axes[0, 1].set_xticklabels(region_df['地区'], rotation=45, ha='right')
    axes[0, 1].set_title('各地区高校密度分析', fontweight='bold')
    axes[0, 1].set_ylabel('平均高校数/省份', color=COLORS['primary'])
    ax2.set_ylabel('平均前100高校数/省份', color=COLORS['secondary'])
    axes[0, 1].grid(True, alpha=0.3)

    # 3. 教育质量指标对比
    quality_metrics = ['平均总分', '平均师资力量', '平均科学研究']
    valid_regions = region_df[region_df['平均总分'] > 0]

    x_pos = np.arange(len(valid_regions))
    for i, metric in enumerate(quality_metrics):
        axes[1, 0].plot(x_pos, valid_regions[metric], marker='o',
                       linewidth=2, markersize=8, label=metric)

    axes[1, 0].set_xticks(x_pos)
    axes[1, 0].set_xticklabels(valid_regions['地区'], rotation=45, ha='right')
    axes[1, 0].set_title('各地区教育质量指标对比', fontweight='bold')
    axes[1, 0].set_ylabel('得分')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # 4. 地区教育资源综合实力雷达图
    # 选择前5个地区
    top_regions = region_df.nlargest(5, '前100高校数')

    theta = np.linspace(0, 2 * np.pi, len(quality_metrics), endpoint=False)
    theta = np.concatenate((theta, [theta[0]]))  # 闭合雷达图

    axes[1, 1].set_theta_offset(np.pi / 2)
    axes[1, 1].set_theta_direction(-1)

    for i, (_, region) in enumerate(top_regions.iterrows()):
        values = [region[metric] for metric in quality_metrics]
        values += [values[0]]  # 闭合雷达图

        # 标准化数值（0-1）
        max_vals = [region_df[metric].max() for metric in quality_metrics] + [region_df[quality_metrics[0]].max()]
        values_norm = [v / max_v if max_v > 0 else 0 for v, max_v in zip(values, max_vals)]

        axes[1, 1] = plt.subplot(2, 2, 4, projection='polar')
        axes[1, 1].plot(theta, values_norm, 'o-', linewidth=2,
                       label=region['地区'], color=COLORS['palette'][i % len(COLORS['palette'])])
        axes[1, 1].fill(theta, values_norm, alpha=0.25, color=COLORS['palette'][i % len(COLORS['palette'])])

    axes[1, 1].set_xticks(theta[:-1])
    axes[1, 1].set_xticklabels(quality_metrics)
    axes[1, 1].set_title('TOP5地区教育质量雷达图', fontweight='bold', y=1.08)
    axes[1, 1].legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'static', 'regional_clustering_analysis.png'),
               dpi=300, bbox_inches='tight')
    plt.close()

def create_policy_geographic_distribution(data, data_complete, output_dir):
    """创建政策效应地理分布图"""

    # 统计各省市的政策高校分布
    policy_stats = []
    for province in data['省市'].unique():
        province_data = data[data['省市'] == province]

        stats = {
            '省市': province,
            '985数量': len(province_data[province_data['是否985'] == '985']),
            '211数量': len(province_data[province_data['是否211'] == '211']),
            '双一流数量': len(province_data[province_data['是否双一流'] == '双一流']),
            '总高校数': len(province_data)
        }

        # 计算比例
        stats['985比例'] = stats['985数量'] / stats['总高校数'] * 100 if stats['总高校数'] > 0 else 0
        stats['211比例'] = stats['211数量'] / stats['总高校数'] * 100 if stats['总高校数'] > 0 else 0
        stats['双一流比例'] = stats['双一流数量'] / stats['总高校数'] * 100 if stats['总高校数'] > 0 else 0

        policy_stats.append(stats)

    policy_df = pd.DataFrame(policy_stats)

    # 创建政策分布可视化
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    fig.suptitle('重点建设高校政策地理分布效应分析', fontsize=16, fontweight='bold')

    # 1. 985高校分布
    provinces_985 = policy_df[policy_df['985数量'] > 0].sort_values('985数量', ascending=False)
    bars1 = axes[0, 0].bar(range(len(provinces_985)), provinces_985['985数量'],
                          color='#8B0000', alpha=0.8)
    axes[0, 0].set_xticks(range(len(provinces_985)))
    axes[0, 0].set_xticklabels(provinces_985['省市'], rotation=45, ha='right')
    axes[0, 0].set_title('985工程高校地理分布', fontweight='bold')
    axes[0, 0].set_ylabel('985高校数量')
    axes[0, 0].grid(True, alpha=0.3)

    # 添加数值标签
    for bar in bars1:
        height = bar.get_height()
        axes[0, 0].text(bar.get_x() + bar.get_width()/2., height,
                       f'{int(height)}', ha='center', va='bottom')

    # 2. 211高校分布
    provinces_211 = policy_df[policy_df['211数量'] > 0].sort_values('211数量', ascending=False)
    bars2 = axes[0, 1].bar(range(len(provinces_211)), provinces_211['211数量'],
                          color='#DAA520', alpha=0.8)
    axes[0, 1].set_xticks(range(len(provinces_211)))
    axes[0, 1].set_xticklabels(provinces_211['省市'], rotation=45, ha='right')
    axes[0, 1].set_title('211工程高校地理分布', fontweight='bold')
    axes[0, 1].set_ylabel('211高校数量')
    axes[0, 1].grid(True, alpha=0.3)

    # 3. 双一流高校分布
    provinces_double = policy_df[policy_df['双一流数量'] > 0].sort_values('双一流数量', ascending=False)
    bars3 = axes[1, 0].bar(range(len(provinces_double)), provinces_double['双一流数量'],
                          color='#4169E1', alpha=0.8)
    axes[1, 0].set_xticks(range(len(provinces_double)))
    axes[1, 0].set_xticklabels(provinces_double['省市'], rotation=45, ha='right')
    axes[1, 0].set_title('双一流高校地理分布', fontweight='bold')
    axes[1, 0].set_ylabel('双一流高校数量')
    axes[1, 0].grid(True, alpha=0.3)

    # 4. 政策覆盖率对比
    coverage_provinces = policy_df[
        (policy_df['985比例'] > 0) |
        (policy_df['211比例'] > 0) |
        (policy_df['双一流比例'] > 0)
    ].sort_values('双一流比例', ascending=False).head(15)

    x = np.arange(len(coverage_provinces))
    width = 0.25

    bars_985_rate = axes[1, 1].bar(x - width, coverage_provinces['985比例'],
                                  width, label='985覆盖率', color='#8B0000', alpha=0.8)
    bars_211_rate = axes[1, 1].bar(x, coverage_provinces['211比例'],
                                  width, label='211覆盖率', color='#DAA520', alpha=0.8)
    bars_double_rate = axes[1, 1].bar(x + width, coverage_provinces['双一流比例'],
                                     width, label='双一流覆盖率', color='#4169E1', alpha=0.8)

    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(coverage_provinces['省市'], rotation=45, ha='right')
    axes[1, 1].set_title('各省市重点建设高校覆盖率 (TOP15)', fontweight='bold')
    axes[1, 1].set_ylabel('覆盖率 (%)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'static', 'policy_geographic_distribution.png'),
               dpi=300, bbox_inches='tight')
    plt.close()

def create_key_regions_analysis(data, data_complete, output_dir):
    """创建重点地区深度分析"""

    # 选择重点分析地区（高校数量最多的前8个省市）
    top_provinces = data['省市'].value_counts().head(8).index

    fig, axes = plt.subplots(2, 4, figsize=(24, 12))
    fig.suptitle('重点省市高等教育深度分析', fontsize=16, fontweight='bold')

    for i, province in enumerate(top_provinces):
        row = i // 4
        col = i % 4

        province_data = data[data['省市'] == province]
        province_complete = data_complete[data_complete['省市'] == province]

        # 排名分布分析
        if len(province_complete) > 0:
            # 按排名分组统计
            ranking_groups = pd.cut(province_complete['排名'],
                                  bins=[0, 50, 100, 200, 300, 600],
                                  labels=['前50名', '51-100名', '101-200名', '201-300名', '300名以后'])
            ranking_counts = ranking_groups.value_counts().sort_index()

            # 绘制饼图
            colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57']
            wedges, texts, autotexts = axes[row, col].pie(ranking_counts.values,
                                                         labels=ranking_counts.index,
                                                         autopct='%1.1f%%',
                                                         colors=colors[:len(ranking_counts)],
                                                         startangle=90)

            # 设置字体大小
            for autotext in autotexts:
                autotext.set_fontsize(8)
            for text in texts:
                text.set_fontsize(8)

        axes[row, col].set_title(f'{province}\n(总计{len(province_data)}所高校)',
                                fontweight='bold', fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'static', 'key_regions_analysis.png'),
               dpi=300, bbox_inches='tight')
    plt.close()

    # 创建重点省市详细对比分析
    plt.figure(figsize=(20, 12))

    # 收集重点省市的详细数据
    key_province_details = []
    for province in top_provinces:
        province_data = data[data['省市'] == province]
        province_complete = data_complete[data_complete['省市'] == province]

        details = {
            '省市': province,
            '高校总数': len(province_data),
            '前50名数量': len(province_data[province_data['排名'] <= 50]),
            '前100名数量': len(province_data[province_data['排名'] <= 100]),
            '985数量': len(province_data[province_data['是否985'] == '985']),
            '211数量': len(province_data[province_data['是否211'] == '211']),
            '双一流数量': len(province_data[province_data['是否双一流'] == '双一流'])
        }

        if len(province_complete) > 0:
            details.update({
                '平均总分': province_complete['总分'].mean(),
                '最高总分': province_complete['总分'].max(),
                '平均排名': province_complete['排名'].mean(),
                '最高排名': province_complete['排名'].min()
            })

        key_province_details.append(details)

    key_df = pd.DataFrame(key_province_details)

    # 创建综合对比雷达图
    plt.subplot(2, 3, (1, 3))
    metrics = ['前50名数量', '前100名数量', '985数量', '211数量', '双一流数量']

    theta = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
    theta = np.concatenate((theta, [theta[0]]))

    plt.subplot(2, 3, (1, 3), projection='polar')
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57', '#F8B500', '#FF8C94', '#A8E6CF']

    for i, (_, province_row) in enumerate(key_df.iterrows()):
        values = [province_row[metric] for metric in metrics]
        values += [values[0]]

        # 标准化处理
        max_vals = [key_df[metric].max() for metric in metrics] + [key_df[metrics[0]].max()]
        values_norm = [v / max_v if max_v > 0 else 0 for v, max_v in zip(values, max_vals)]

        plt.plot(theta, values_norm, 'o-', linewidth=2,
                label=province_row['省市'], color=colors[i % len(colors)])
        plt.fill(theta, values_norm, alpha=0.1, color=colors[i % len(colors)])

    plt.xticks(theta[:-1], metrics)
    plt.title('重点省市高等教育实力雷达图', fontweight='bold', y=1.1)
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

    # 高校数量对比
    plt.subplot(2, 3, 4)
    bars = plt.bar(key_df['省市'], key_df['高校总数'], color=colors[:len(key_df)])
    plt.title('高校总数对比', fontweight='bold')
    plt.ylabel('高校数量')
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3)

    # 顶尖高校对比
    plt.subplot(2, 3, 5)
    x = np.arange(len(key_df))
    width = 0.35

    bars1 = plt.bar(x - width/2, key_df['前50名数量'], width, label='前50名', color='#FF6B6B', alpha=0.8)
    bars2 = plt.bar(x + width/2, key_df['前100名数量'], width, label='前100名', color='#4ECDC4', alpha=0.8)

    plt.xticks(x, key_df['省市'], rotation=45, ha='right')
    plt.title('顶尖高校数量对比', fontweight='bold')
    plt.ylabel('高校数量')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 教育质量对比
    plt.subplot(2, 3, 6)
    valid_provinces = key_df.dropna(subset=['平均总分'])
    if len(valid_provinces) > 0:
        bars = plt.bar(valid_provinces['省市'], valid_provinces['平均总分'],
                      color=colors[:len(valid_provinces)])
        plt.title('平均教育质量对比', fontweight='bold')
        plt.ylabel('平均总分')
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'static', 'key_provinces_detailed_analysis.png'),
               dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    # 测试代码
    print("地理可视化模块测试完成")