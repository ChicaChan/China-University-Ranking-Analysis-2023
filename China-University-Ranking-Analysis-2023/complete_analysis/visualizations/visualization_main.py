#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
2023年软科排名数据可视化主程序
基于数据质量检查、探索性分析和研究假设的全面可视化方案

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
import plotly.figure_factory as ff
import warnings
import json
import os
from datetime import datetime

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

# 设置颜色方案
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
        '985': '#8B0000',      # 深红色
        '211': '#DAA520',      # 金色
        '双一流': '#4169E1',   # 皇家蓝
        '普通': '#696969'       # 灰色
    }
}

class DataVisualizationSuite:
    """2023年软科排名数据可视化套件"""

    def __init__(self, data_path, output_dir):
        """
        初始化可视化套件

        参数:
        - data_path: 数据文件路径
        - output_dir: 输出目录
        """
        self.data_path = data_path
        self.output_dir = output_dir
        self.data = None
        self.data_complete = None

        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'static'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'interactive'), exist_ok=True)

        # 加载数据
        self._load_data()

    def _load_data(self):
        """加载和预处理数据"""
        try:
            self.data = pd.read_csv(self.data_path, encoding='utf-8')
            print(f"成功加载数据：{self.data.shape[0]}所高校，{self.data.shape[1]}个字段")

            # 数据预处理
            self._preprocess_data()

        except Exception as e:
            print(f"数据加载失败：{e}")
            raise

    def _preprocess_data(self):
        """数据预处理"""
        # 清理学校名称空格
        self.data['学校名称'] = self.data['学校名称'].str.strip()

        # 创建完整数据集（仅包含有详细评分的高校）
        numeric_cols = ['总分', '办学层次', '人才培养', '办学资源', '国际竞争',
                       '学科水平', '师资力量', '服务社会', '科学研究', '重大项目', '高端人才']
        self.data_complete = self.data.dropna(subset=numeric_cols)

        print(f"完整数据集：{self.data_complete.shape[0]}所高校")

        # 创建政策类型分类
        self.data_complete['政策类型'] = '普通'
        self.data_complete.loc[self.data_complete['是否985'] == '985', '政策类型'] = '985'
        self.data_complete.loc[self.data_complete['是否211'] == '211', '政策类型'] = '211'
        self.data_complete.loc[self.data_complete['是否双一流'] == '双一流', '政策类型'] = '双一流'

        # 创建排名分组
        self.data_complete['排名分组'] = pd.cut(
            self.data_complete['排名'],
            bins=[0, 50, 100, 200, 300, 600],
            labels=['前50名', '51-100名', '101-200名', '201-300名', '300名以后']
        )

        # 创建总分分组
        self.data_complete['总分分组'] = pd.cut(
            self.data_complete['总分'],
            bins=[0, 200, 400, 600, 800, 1100],
            labels=['200分以下', '200-400分', '400-600分', '600-800分', '800分以上']
        )

    def generate_all_visualizations(self):
        """生成所有可视化"""
        print("开始生成全面数据可视化...")

        # 1. 概览仪表板
        print("1. 生成概览仪表板...")
        self.create_overview_dashboard()

        # 2. 相关性分析可视化
        print("2. 生成相关性分析可视化...")
        self.create_correlation_visualizations()

        # 3. 地理空间分析
        print("3. 生成地理分布可视化...")
        self.create_geographic_visualizations()

        # 4. 聚类和分群分析
        print("4. 生成聚类分析可视化...")
        self.create_clustering_visualizations()

        # 5. 排名分布分析
        print("5. 生成排名分布可视化...")
        self.create_ranking_distribution_visualizations()

        # 6. 高校类型对比
        print("6. 生成类型对比可视化...")
        self.create_type_comparison_visualizations()

        # 7. 交互式专题分析
        print("7. 生成专题分析可视化...")
        self.create_thematic_visualizations()

        # 8. 综合交互式仪表板
        print("8. 生成交互式仪表板...")
        self.create_interactive_dashboard()

        print("所有可视化生成完成！")

    def create_overview_dashboard(self):
        """创建概览仪表板"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('2023年软科排名数据概览仪表板', fontsize=16, fontweight='bold', y=0.98)

        # 1. 排名分布直方图
        axes[0, 0].hist(self.data['排名'], bins=30, color=COLORS['primary'], alpha=0.7, edgecolor='black')
        axes[0, 0].set_title('高校排名分布', fontweight='bold')
        axes[0, 0].set_xlabel('排名')
        axes[0, 0].set_ylabel('高校数量')
        axes[0, 0].grid(True, alpha=0.3)

        # 2. 总分分布直方图
        axes[0, 1].hist(self.data_complete['总分'], bins=30, color=COLORS['secondary'], alpha=0.7, edgecolor='black')
        axes[0, 1].set_title('高校总分分布', fontweight='bold')
        axes[0, 1].set_xlabel('总分')
        axes[0, 1].set_ylabel('高校数量')
        axes[0, 1].grid(True, alpha=0.3)

        # 3. 省市分布
        province_counts = self.data['省市'].value_counts().head(10)
        axes[0, 2].barh(range(len(province_counts)), province_counts.values, color=COLORS['accent'])
        axes[0, 2].set_yticks(range(len(province_counts)))
        axes[0, 2].set_yticklabels(province_counts.index)
        axes[0, 2].set_title('各省市高校数量TOP10', fontweight='bold')
        axes[0, 2].set_xlabel('高校数量')

        # 4. 学校类型分布
        type_counts = self.data['学校类型'].value_counts()
        colors_type = [COLORS['university_types'].get(t, COLORS['info']) for t in type_counts.index]
        axes[1, 0].pie(type_counts.values, labels=type_counts.index, autopct='%1.1f%%',
                       colors=colors_type, startangle=90)
        axes[1, 0].set_title('高校类型分布', fontweight='bold')

        # 5. 政策类型分布（基于完整数据）
        policy_counts = self.data_complete['政策类型'].value_counts()
        colors_policy = [COLORS['policy_types'].get(p, COLORS['info']) for p in policy_counts.index]
        axes[1, 1].pie(policy_counts.values, labels=policy_counts.index, autopct='%1.1f%%',
                       colors=colors_policy, startangle=90)
        axes[1, 1].set_title('政策分类分布（前100名高校）', fontweight='bold')

        # 6. 关键指标统计
        key_stats = self.data_complete[['总分', '师资力量', '人才培养', '科学研究']].describe()
        im = axes[1, 2].imshow(key_stats.T, cmap='Blues', aspect='auto')
        axes[1, 2].set_xticks(range(len(key_stats.columns)))
        axes[1, 2].set_xticklabels(key_stats.columns, rotation=45)
        axes[1, 2].set_yticks(range(len(key_stats.index)))
        axes[1, 2].set_yticklabels(key_stats.index)
        axes[1, 2].set_title('关键指标统计汇总', fontweight='bold')
        plt.colorbar(im, ax=axes[1, 2])

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'static', 'overview_dashboard.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()

    def create_correlation_visualizations(self):
        """创建相关性分析可视化"""
        # 1. 相关性热图
        plt.figure(figsize=(14, 12))

        numeric_cols = ['排名', '总分', '办学层次', '人才培养', '办学资源', '国际竞争',
                       '学科水平', '师资力量', '服务社会', '科学研究', '重大项目', '高端人才']

        corr_matrix = self.data_complete[numeric_cols].corr()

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
        plt.savefig(os.path.join(self.output_dir, 'static', 'correlation_heatmap.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()

        # 2. 散点图矩阵（关键变量）
        key_vars = ['排名', '总分', '师资力量', '人才培养', '科学研究']

        fig, axes = plt.subplots(len(key_vars), len(key_vars), figsize=(15, 15))
        fig.suptitle('关键指标散点图矩阵', fontsize=16, fontweight='bold')

        for i, var1 in enumerate(key_vars):
            for j, var2 in enumerate(key_vars):
                if i == j:
                    # 对角线绘制直方图
                    axes[i, j].hist(self.data_complete[var1], bins=20,
                                   color=COLORS['primary'], alpha=0.7)
                    axes[i, j].set_title(var1, fontsize=10)
                else:
                    # 非对角线绘制散点图
                    axes[i, j].scatter(self.data_complete[var2], self.data_complete[var1],
                                      alpha=0.6, s=30, color=COLORS['secondary'])

                    # 添加回归线
                    z = np.polyfit(self.data_complete[var2], self.data_complete[var1], 1)
                    p = np.poly1d(z)
                    axes[i, j].plot(self.data_complete[var2], p(self.data_complete[var2]),
                                   "r--", alpha=0.8)

                if i == len(key_vars) - 1:
                    axes[i, j].set_xlabel(var2, fontsize=10)
                if j == 0:
                    axes[i, j].set_ylabel(var1, fontsize=10)

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'static', 'scatter_matrix.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()

        # 3. 师资力量与排名关系深度分析
        plt.figure(figsize=(12, 8))

        # 按政策类型分色
        for policy_type in self.data_complete['政策类型'].unique():
            subset = self.data_complete[self.data_complete['政策类型'] == policy_type]
            plt.scatter(subset['师资力量'], subset['排名'],
                       label=policy_type,
                       color=COLORS['policy_types'].get(policy_type, COLORS['info']),
                       alpha=0.7, s=60)

        # 添加回归线
        z = np.polyfit(self.data_complete['师资力量'], self.data_complete['排名'], 1)
        p = np.poly1d(z)
        plt.plot(self.data_complete['师资力量'], p(self.data_complete['师资力量']),
                "k--", alpha=0.8, linewidth=2)

        # 计算相关系数
        corr = self.data_complete['师资力量'].corr(self.data_complete['排名'])
        plt.text(0.05, 0.95, f'相关系数: {corr:.3f}', transform=plt.gca().transAxes,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
                fontsize=12, fontweight='bold')

        plt.xlabel('师资力量得分', fontsize=12)
        plt.ylabel('排名（数值越小排名越高）', fontsize=12)
        plt.title('师资力量与排名关系分析', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'static', 'faculty_ranking_analysis.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()

if __name__ == "__main__":
    # 配置路径
    data_path = "F:/项目/数分项目/2023软科排名分析/data_storage/data.csv"
    output_dir = "F:/项目/数分项目/2023软科排名分析/complete_analysis/visualizations"

    # 创建可视化实例
    viz_suite = DataVisualizationSuite(data_path, output_dir)

    # 生成基础可视化
    viz_suite.create_overview_dashboard()
    viz_suite.create_correlation_visualizations()

    print("基础可视化生成完成！")