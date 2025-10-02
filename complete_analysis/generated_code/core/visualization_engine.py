#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
可视化引擎模块
==============

提供全面的数据可视化功能，支持静态和交互式图表生成，
专门针对大学排名数据进行优化。

主要功能:
- 静态图表生成 (matplotlib, seaborn)
- 交互式图表生成 (plotly)
- 地理空间可视化
- 自定义主题和样式
- 批量图表生成
- 图表导出和管理

作者: Claude Data Analysis Assistant
创建时间: 2025-10-02
版本: 1.0.0
"""

import pandas as pd
import numpy as np
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
import json
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
from plotly.offline import plot
import squarify  # for treemap
from wordcloud import WordCloud

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

warnings.filterwarnings('ignore')


class VisualizationEngine:
    """
    可视化引擎

    提供全面的数据可视化功能，支持多种图表类型
    和自定义样式配置。

    Attributes:
        output_dir (Path): 输出目录
        figure_size (Tuple[int, int]): 图表尺寸
        dpi (int): 图表分辨率
        color_palette (str): 颜色主题
        chinese_font (str): 中文字体
        logger (logging.Logger): 日志记录器
        style_config (Dict): 样式配置
    """

    def __init__(self,
                 output_dir: Union[str, Path] = "visualizations",
                 figure_size: Tuple[int, int] = (12, 8),
                 dpi: int = 300,
                 color_palette: str = "husl",
                 chinese_font: str = "SimHei",
                 logger: Optional[logging.Logger] = None):
        """
        初始化可视化引擎

        Args:
            output_dir (Union[str, Path]): 输出目录
            figure_size (Tuple[int, int]): 图表尺寸
            dpi (int): 图表分辨率
            color_palette (str): 颜色主题
            chinese_font (str): 中文字体
            logger (Optional[logging.Logger]): 日志记录器
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.figure_size = figure_size
        self.dpi = dpi
        self.color_palette = color_palette
        self.chinese_font = chinese_font

        self.logger = logger or self._setup_logger()

        # 创建子目录
        self.static_dir = self.output_dir / "static"
        self.interactive_dir = self.output_dir / "interactive"
        self.static_dir.mkdir(exist_ok=True)
        self.interactive_dir.mkdir(exist_ok=True)

        # 初始化样式配置
        self._setup_styles()

        # 存储生成的图表路径
        self.generated_charts: Dict[str, str] = {}

    def _setup_logger(self) -> logging.Logger:
        """设置日志记录器"""
        logger = logging.getLogger(__name__)
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger

    def _setup_styles(self):
        """设置样式配置"""
        # Matplotlib样式设置
        plt.style.use('default')
        plt.rcParams['figure.figsize'] = self.figure_size
        plt.rcParams['figure.dpi'] = self.dpi
        plt.rcParams['font.sans-serif'] = [self.chinese_font, 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        # Seaborn样式设置
        sns.set_style("whitegrid")
        sns.set_palette(self.color_palette)

        # 自定义颜色配置
        self.colors = {
            'primary': '#1f77b4',
            'secondary': '#ff7f0e',
            'success': '#2ca02c',
            'danger': '#d62728',
            'warning': '#ff9500',
            'info': '#17a2b8',
            'light': '#f8f9fa',
            'dark': '#343a40',
            'university_types': {
                '综合': '#1f77b4',
                '理工': '#ff7f0e',
                '师范': '#2ca02c',
                '农业': '#d62728',
                '医药': '#9467bd',
                '财经': '#8c564b',
                '政法': '#e377c2',
                '艺术': '#7f7f7f',
                '体育': '#bcbd22',
                '民族': '#17becf',
                '语言': '#aec7e8',
                '军事': '#ffbb78'
            },
            'regions': {
                'Eastern': '#1f77b4',
                'Central': '#ff7f0e',
                'Western': '#2ca02c',
                'Other': '#d62728'
            }
        }

    def create_all_visualizations(self, df: pd.DataFrame) -> Dict[str, str]:
        """
        创建所有可视化图表

        Args:
            df (pd.DataFrame): 数据集

        Returns:
            Dict[str, str]: 图表名称到文件路径的映射
        """
        self.logger.info("开始生成所有可视化图表...")

        # 重置生成的图表字典
        self.generated_charts = {}

        try:
            # 1. 基础分布图表
            self._create_distribution_charts(df)

            # 2. 相关性图表
            self._create_correlation_charts(df)

            # 3. 比较分析图表
            self._create_comparison_charts(df)

            # 4. 排名和评分图表
            self._create_ranking_charts(df)

            # 5. 地理空间图表
            self._create_geographic_charts(df)

            # 6. 高级分析图表
            self._create_advanced_charts(df)

            # 7. 交互式图表
            self._create_interactive_charts(df)

            # 8. 综合仪表板
            self._create_dashboard(df)

            self.logger.info(f"可视化生成完成，共生成 {len(self.generated_charts)} 个图表")

        except Exception as e:
            self.logger.error(f"可视化生成过程中出现错误: {e}")

        return self.generated_charts

    def _create_distribution_charts(self, df: pd.DataFrame):
        """创建分布图表"""
        self.logger.info("生成分布图表...")

        # 1. 总分分布直方图
        if 'total_score' in df.columns:
            self._create_score_distribution(df)

        # 2. 各维度得分分布
        self._create_multi_dimension_distribution(df)

        # 3. 排名分布
        if 'ranking' in df.columns:
            self._create_ranking_distribution(df)

        # 4. 大学类型分布
        if 'university_type' in df.columns:
            self._create_university_type_distribution(df)

    def _create_score_distribution(self, df: pd.DataFrame):
        """创建总分分布图"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('2023软科大学排名总分分布分析', fontsize=16, fontweight='bold')

        # 直方图
        ax1.hist(df['total_score'].dropna(), bins=30, alpha=0.7, color=self.colors['primary'], edgecolor='black')
        ax1.set_xlabel('总分')
        ax1.set_ylabel('频数')
        ax1.set_title('总分分布直方图')
        ax1.grid(True, alpha=0.3)

        # 核密度估计
        df['total_score'].dropna().plot(kind='density', ax=ax2, color=self.colors['secondary'], linewidth=2)
        ax2.set_xlabel('总分')
        ax2.set_ylabel('概率密度')
        ax2.set_title('总分概率密度分布')
        ax2.grid(True, alpha=0.3)

        # 箱线图
        ax3.boxplot(df['total_score'].dropna(), patch_artist=True,
                   boxprops=dict(facecolor=self.colors['success'], alpha=0.7))
        ax3.set_ylabel('总分')
        ax3.set_title('总分箱线图')
        ax3.grid(True, alpha=0.3)

        # Q-Q图
        from scipy import stats
        stats.probplot(df['total_score'].dropna(), dist="norm", plot=ax4)
        ax4.set_title('总分正态Q-Q图')
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        chart_path = self.static_dir / "score_distribution.png"
        plt.savefig(chart_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()

        self.generated_charts['score_distribution'] = str(chart_path)

    def _create_multi_dimension_distribution(self, df: pd.DataFrame):
        """创建多维度得分分布图"""
        score_columns = [
            'talent_development', 'educational_resources', 'international_competitiveness',
            'discipline_level', 'faculty_strength', 'social_service', 'scientific_research'
        ]

        available_columns = [col for col in score_columns if col in df.columns]

        if len(available_columns) < 3:
            self.logger.warning("可用的评分维度不足，跳过多维度分布图")
            return

        # 创建子图
        n_cols = 3
        n_rows = (len(available_columns) + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
        fig.suptitle('各维度得分分布', fontsize=16, fontweight='bold')

        if n_rows == 1:
            axes = axes.reshape(1, -1)

        for i, col in enumerate(available_columns):
            row, col_idx = i // n_cols, i % n_cols
            ax = axes[row, col_idx]

            # 创建小提琴图
            data_clean = df[col].dropna()
            if len(data_clean) > 0:
                ax.violinplot([data_clean], positions=[0], showmeans=True, showmedians=True)
                ax.set_ylabel('得分')
                ax.set_title(col.replace('_', ' ').title())
                ax.grid(True, alpha=0.3)
                ax.set_xticks([])

        # 隐藏多余的子图
        for i in range(len(available_columns), n_rows * n_cols):
            row, col_idx = i // n_cols, i % n_cols
            fig.delaxes(axes[row, col_idx])

        plt.tight_layout()

        chart_path = self.static_dir / "multi_dimension_distribution.png"
        plt.savefig(chart_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()

        self.generated_charts['multi_dimension_distribution'] = str(chart_path)

    def _create_ranking_distribution(self, df: pd.DataFrame):
        """创建排名分布图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle('2023软科大学排名分布分析', fontsize=16, fontweight='bold')

        # 排名区间分布
        ranking_bins = [0, 10, 50, 100, 200, 500, df['ranking'].max()]
        ranking_labels = ['Top 10', 'Top 11-50', 'Top 51-100', 'Top 101-200', 'Top 201-500', '500+']
        df['ranking_group'] = pd.cut(df['ranking'], bins=ranking_bins, labels=ranking_labels, include_lowest=True)

        ranking_counts = df['ranking_group'].value_counts().sort_index()
        colors_gradient = sns.color_palette(self.color_palette, len(ranking_counts))

        ax1.bar(range(len(ranking_counts)), ranking_counts.values, color=colors_gradient)
        ax1.set_xlabel('排名区间')
        ax1.set_ylabel('高校数量')
        ax1.set_title('各排名区间高校数量分布')
        ax1.set_xticks(range(len(ranking_counts)))
        ax1.set_xticklabels(ranking_counts.index, rotation=45)
        ax1.grid(True, alpha=0.3)

        # 添加数值标签
        for i, v in enumerate(ranking_counts.values):
            ax1.text(i, v + 0.5, str(v), ha='center', va='bottom')

        # 累积分布图
        sorted_rankings = df['ranking'].sort_values()
        cumulative_pct = np.arange(1, len(sorted_rankings) + 1) / len(sorted_rankings) * 100

        ax2.plot(sorted_rankings, cumulative_pct, color=self.colors['primary'], linewidth=2)
        ax2.set_xlabel('排名')
        ax2.set_ylabel('累积百分比 (%)')
        ax2.set_title('排名累积分布曲线')
        ax2.grid(True, alpha=0.3)

        # 添加关键点标注
        key_rankings = [50, 100, 200]
        for rank in key_rankings:
            if rank <= df['ranking'].max():
                pct = (sorted_rankings <= rank).sum() / len(sorted_rankings) * 100
                ax2.axvline(x=rank, color='red', linestyle='--', alpha=0.7)
                ax2.text(rank, pct + 2, f'Top {rank}\n{pct:.1f}%', ha='center', va='bottom',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))

        plt.tight_layout()

        chart_path = self.static_dir / "ranking_distribution.png"
        plt.savefig(chart_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()

        self.generated_charts['ranking_distribution'] = str(chart_path)

    def _create_university_type_distribution(self, df: pd.DataFrame):
        """创建大学类型分布图"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('大学类型分布分析', fontsize=16, fontweight='bold')

        # 类型分布饼图
        type_counts = df['university_type'].value_counts()
        colors_pie = [self.colors['university_types'].get(utype, self.colors['primary']) for utype in type_counts.index]

        wedges, texts, autotexts = ax1.pie(type_counts.values, labels=type_counts.index, autopct='%1.1f%%',
                                          colors=colors_pie, startangle=90)
        ax1.set_title('大学类型分布')

        # 类型数量柱状图
        ax2.bar(range(len(type_counts)), type_counts.values, color=colors_pie)
        ax2.set_xlabel('大学类型')
        ax2.set_ylabel('数量')
        ax2.set_title('各类型大学数量')
        ax2.set_xticks(range(len(type_counts)))
        ax2.set_xticklabels(type_counts.index, rotation=45)
        ax2.grid(True, alpha=0.3)

        # 类型与总分的关系
        if 'total_score' in df.columns:
            type_scores = []
            type_labels = []
            for utype in type_counts.index:
                scores = df[df['university_type'] == utype]['total_score'].dropna()
                if len(scores) > 0:
                    type_scores.append(scores)
                    type_labels.append(utype)

            if type_scores:
                bp = ax3.boxplot(type_scores, labels=type_labels, patch_artist=True)
                for patch, color in zip(bp['boxes'], colors_pie[:len(type_scores)]):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.7)

                ax3.set_xlabel('大学类型')
                ax3.set_ylabel('总分')
                ax3.set_title('各类型大学总分分布')
                ax3.tick_params(axis='x', rotation=45)
                ax3.grid(True, alpha=0.3)

        # 985/211分布
        if all(col in df.columns for col in ['is_985', 'is_211']):
            status_data = []
            status_labels = []

            # 985高校
            status_data.append(df['is_985'].sum())
            status_labels.append('985高校')

            # 211高校（非985）
            non_985_211 = df[(df['is_211'] == True) & (df['is_985'] == False)].shape[0]
            status_data.append(non_985_211)
            status_labels.append('211高校(非985)')

            # 双一流高校（非211）
            if 'is_double_first_class' in df.columns:
                double_first_non_211 = df[
                    (df['is_double_first_class'] == True) &
                    (df['is_211'] == False)
                ].shape[0]
                status_data.append(double_first_non_211)
                status_labels.append('双一流(非211)')

            # 普通高校
            regular_universities = len(df) - sum(status_data)
            status_data.append(regular_universities)
            status_labels.append('普通高校')

            ax4.bar(range(len(status_data)), status_data,
                   color=[self.colors['danger'], self.colors['warning'],
                         self.colors['info'], self.colors['light']])
            ax4.set_xlabel('高校类别')
            ax4.set_ylabel('数量')
            ax4.set_title('高校等级分布')
            ax4.set_xticks(range(len(status_data)))
            ax4.set_xticklabels(status_labels, rotation=45)
            ax4.grid(True, alpha=0.3)

            # 添加数值标签
            for i, v in enumerate(status_data):
                ax4.text(i, v + 0.5, str(v), ha='center', va='bottom')

        plt.tight_layout()

        chart_path = self.static_dir / "university_type_distribution.png"
        plt.savefig(chart_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()

        self.generated_charts['university_type_distribution'] = str(chart_path)

    def _create_correlation_charts(self, df: pd.DataFrame):
        """创建相关性图表"""
        self.logger.info("生成相关性图表...")

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) < 2:
            self.logger.warning("数值列不足，跳过相关性图表")
            return

        # 相关性热力图
        self._create_correlation_heatmap(df, numeric_cols)

        # 散点图矩阵
        self._create_scatter_matrix(df, numeric_cols)

        # 关键变量相关性网络图
        self._create_correlation_network(df, numeric_cols)

    def _create_correlation_heatmap(self, df: pd.DataFrame, numeric_cols: pd.Index):
        """创建相关性热力图"""
        # 计算相关性矩阵
        corr_matrix = df[numeric_cols].corr()

        # 创建遮罩以只显示下三角
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        fig.suptitle('变量间相关性分析', fontsize=16, fontweight='bold')

        # 完整相关性热力图
        sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0, square=True,
                   linewidths=0.5, fmt='.2f', ax=ax1)
        ax1.set_title('完整相关性矩阵')

        # 强相关性热力图（只显示|r| > 0.3的关系）
        strong_corr = corr_matrix.copy()
        strong_corr[np.abs(strong_corr) < 0.3] = 0

        sns.heatmap(strong_corr, mask=mask, annot=True, cmap='RdBu_r', center=0,
                   square=True, linewidths=0.5, fmt='.2f', ax=ax2)
        ax2.set_title('强相关性矩阵 (|r| ≥ 0.3)')

        plt.tight_layout()

        chart_path = self.static_dir / "correlation_heatmap.png"
        plt.savefig(chart_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()

        self.generated_charts['correlation_heatmap'] = str(chart_path)

    def _create_scatter_matrix(self, df: pd.DataFrame, numeric_cols: pd.Index):
        """创建散点图矩阵"""
        # 选择关键变量
        key_variables = ['total_score', 'talent_development', 'scientific_research',
                        'faculty_strength', 'international_competitiveness']
        available_vars = [var for var in key_variables if var in numeric_cols]

        if len(available_vars) < 3:
            available_vars = list(numeric_cols[:5])  # 取前5个数值变量

        # 创建散点图矩阵
        fig = plt.figure(figsize=(15, 15))
        fig.suptitle('关键变量散点图矩阵', fontsize=16, fontweight='bold')

        n_vars = len(available_vars)

        for i in range(n_vars):
            for j in range(n_vars):
                ax = plt.subplot(n_vars, n_vars, i * n_vars + j + 1)

                if i == j:
                    # 对角线：分布直方图
                    ax.hist(df[available_vars[i]].dropna(), bins=20, alpha=0.7,
                           color=self.colors['primary'])
                    ax.set_title(available_vars[i].replace('_', ' ').title())
                else:
                    # 非对角线：散点图
                    ax.scatter(df[available_vars[j]], df[available_vars[i]],
                             alpha=0.6, s=20, color=self.colors['secondary'])

                    # 添加趋势线
                    x_clean = df[available_vars[j]].dropna()
                    y_clean = df[available_vars[i]].dropna()
                    if len(x_clean) > 1 and len(y_clean) > 1:
                        z = np.polyfit(x_clean, y_clean, 1)
                        p = np.poly1d(z)
                        ax.plot(x_clean.sort_values(), p(x_clean.sort_values()),
                               "r--", alpha=0.8, linewidth=1)

                if i == n_vars - 1:
                    ax.set_xlabel(available_vars[j].replace('_', ' ').title())
                if j == 0:
                    ax.set_ylabel(available_vars[i].replace('_', ' ').title())

                ax.grid(True, alpha=0.3)

        plt.tight_layout()

        chart_path = self.static_dir / "scatter_matrix.png"
        plt.savefig(chart_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()

        self.generated_charts['scatter_matrix'] = str(chart_path)

    def _create_correlation_network(self, df: pd.DataFrame, numeric_cols: pd.Index):
        """创建相关性网络图"""
        try:
            import networkx as nx

            # 计算相关性矩阵
            corr_matrix = df[numeric_cols].corr()

            # 创建网络图
            G = nx.Graph()

            # 添加节点
            for col in corr_matrix.columns:
                G.add_node(col)

            # 添加边（只添加强相关性）
            threshold = 0.5
            for i in range(len(corr_matrix.columns)):
                for j in range(i + 1, len(corr_matrix.columns)):
                    corr_val = corr_matrix.iloc[i, j]
                    if abs(corr_val) >= threshold:
                        G.add_edge(corr_matrix.columns[i], corr_matrix.columns[j],
                                  weight=abs(corr_val), correlation=corr_val)

            # 绘制网络图
            fig, ax = plt.subplots(figsize=(12, 10))
            pos = nx.spring_layout(G, k=1, iterations=50)

            # 绘制边
            edges = G.edges()
            weights = [G[u][v]['weight'] for u, v in edges]
            correlations = [G[u][v]['correlation'] for u, v in edges]

            # 边的颜色表示相关性方向
            edge_colors = ['red' if corr < 0 else 'blue' for corr in correlations]

            nx.draw_networkx_edges(G, pos, width=[w * 3 for w in weights],
                                 edge_color=edge_colors, alpha=0.6, ax=ax)

            # 绘制节点
            nx.draw_networkx_nodes(G, pos, node_color=self.colors['primary'],
                                 node_size=500, alpha=0.8, ax=ax)

            # 绘制标签
            labels = {node: node.replace('_', '\n') for node in G.nodes()}
            nx.draw_networkx_labels(G, pos, labels, font_size=8, ax=ax)

            ax.set_title('变量相关性网络图\n(边的粗细表示相关性强度，红色=负相关，蓝色=正相关)',
                        fontsize=14, fontweight='bold')
            ax.axis('off')

            plt.tight_layout()

            chart_path = self.static_dir / "correlation_network.png"
            plt.savefig(chart_path, dpi=self.dpi, bbox_inches='tight')
            plt.close()

            self.generated_charts['correlation_network'] = str(chart_path)

        except ImportError:
            self.logger.warning("NetworkX未安装，跳过相关性网络图")

    def _create_comparison_charts(self, df: pd.DataFrame):
        """创建比较分析图表"""
        self.logger.info("生成比较分析图表...")

        # 985/211对比
        if all(col in df.columns for col in ['is_985', 'is_211', 'total_score']):
            self._create_985_211_comparison(df)

        # 地区对比
        if 'province' in df.columns:
            self._create_regional_comparison(df)

        # 类型对比
        if 'university_type' in df.columns:
            self._create_type_comparison(df)

    def _create_985_211_comparison(self, df: pd.DataFrame):
        """创建985/211对比图"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('985/211高校对比分析', fontsize=16, fontweight='bold')

        # 总分对比箱线图
        score_data = []
        score_labels = []

        if df['is_985'].sum() > 0:
            score_data.append(df[df['is_985'] == True]['total_score'].dropna())
            score_labels.append('985高校')

        if df['is_211'].sum() > 0:
            score_data.append(df[df['is_211'] == True]['total_score'].dropna())
            score_labels.append('211高校')

        regular_data = df[
            (df['is_985'] == False) & (df['is_211'] == False)
        ]['total_score'].dropna()
        if len(regular_data) > 0:
            score_data.append(regular_data)
            score_labels.append('普通高校')

        if score_data:
            bp1 = ax1.boxplot(score_data, labels=score_labels, patch_artist=True)
            colors_box = [self.colors['danger'], self.colors['warning'], self.colors['light']]
            for patch, color in zip(bp1['boxes'], colors_box[:len(score_data)]):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)

            ax1.set_ylabel('总分')
            ax1.set_title('不同类别高校总分分布')
            ax1.grid(True, alpha=0.3)

        # 各维度得分雷达图
        score_columns = ['talent_development', 'scientific_research', 'faculty_strength',
                        'international_competitiveness']
        available_scores = [col for col in score_columns if col in df.columns]

        if len(available_scores) >= 3:
            # 计算各类别平均分
            categories = available_scores
            angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
            angles += angles[:1]  # 闭合图形

            ax2 = plt.subplot(2, 2, 2, projection='polar')

            if df['is_985'].sum() > 0:
                values_985 = [df[df['is_985'] == True][col].mean() for col in categories]
                values_985 += values_985[:1]
                ax2.plot(angles, values_985, 'o-', linewidth=2, label='985高校', color=self.colors['danger'])
                ax2.fill(angles, values_985, alpha=0.25, color=self.colors['danger'])

            if df['is_211'].sum() > 0:
                values_211 = [df[df['is_211'] == True][col].mean() for col in categories]
                values_211 += values_211[:1]
                ax2.plot(angles, values_211, 'o-', linewidth=2, label='211高校', color=self.colors['warning'])
                ax2.fill(angles, values_211, alpha=0.25, color=self.colors['warning'])

            ax2.set_xticks(angles[:-1])
            ax2.set_xticklabels([col.replace('_', '\n') for col in categories])
            ax2.set_title('各维度得分对比', y=1.1)
            ax2.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

        # 排名分布对比
        if 'ranking' in df.columns:
            ranking_bins = [0, 50, 100, 200, 500, df['ranking'].max()]
            ranking_labels = ['Top 50', '51-100', '101-200', '201-500', '500+']

            x_pos = np.arange(len(ranking_labels))
            width = 0.25

            if df['is_985'].sum() > 0:
                ranking_985 = pd.cut(df[df['is_985'] == True]['ranking'],
                                   bins=ranking_bins, labels=ranking_labels, include_lowest=True)
                counts_985 = ranking_985.value_counts().reindex(ranking_labels, fill_value=0)
                ax3.bar(x_pos - width, counts_985, width, label='985高校', color=self.colors['danger'], alpha=0.8)

            if df['is_211'].sum() > 0:
                ranking_211 = pd.cut(df[df['is_211'] == True]['ranking'],
                                   bins=ranking_bins, labels=ranking_labels, include_lowest=True)
                counts_211 = ranking_211.value_counts().reindex(ranking_labels, fill_value=0)
                ax3.bar(x_pos, counts_211, width, label='211高校', color=self.colors['warning'], alpha=0.8)

            regular_ranking = pd.cut(df[(df['is_985'] == False) & (df['is_211'] == False)]['ranking'],
                                   bins=ranking_bins, labels=ranking_labels, include_lowest=True)
            counts_regular = regular_ranking.value_counts().reindex(ranking_labels, fill_value=0)
            ax3.bar(x_pos + width, counts_regular, width, label='普通高校', color=self.colors['light'], alpha=0.8)

            ax3.set_xlabel('排名区间')
            ax3.set_ylabel('高校数量')
            ax3.set_title('不同类别高校排名分布')
            ax3.set_xticks(x_pos)
            ax3.set_xticklabels(ranking_labels)
            ax3.legend()
            ax3.grid(True, alpha=0.3)

        # 统计摘要
        summary_text = ""
        if df['is_985'].sum() > 0:
            avg_985 = df[df['is_985'] == True]['total_score'].mean()
            summary_text += f"985高校平均分: {avg_985:.1f}\n"

        if df['is_211'].sum() > 0:
            avg_211 = df[df['is_211'] == True]['total_score'].mean()
            summary_text += f"211高校平均分: {avg_211:.1f}\n"

        avg_regular = df[(df['is_985'] == False) & (df['is_211'] == False)]['total_score'].mean()
        summary_text += f"普通高校平均分: {avg_regular:.1f}\n"

        summary_text += f"\n总高校数: {len(df)}\n"
        summary_text += f"985高校数: {df['is_985'].sum()}\n"
        summary_text += f"211高校数: {df['is_211'].sum()}"

        ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes, fontsize=12,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        ax4.set_title('统计摘要')
        ax4.axis('off')

        plt.tight_layout()

        chart_path = self.static_dir / "985_211_comparison.png"
        plt.savefig(chart_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()

        self.generated_charts['985_211_comparison'] = str(chart_path)

    def _create_regional_comparison(self, df: pd.DataFrame):
        """创建地区对比图"""
        # 创建地区分类
        eastern_provinces = ['北京', '上海', '江苏', '浙江', '广东', '福建', '山东', '天津', '河北', '辽宁', '海南']
        central_provinces = ['山西', '安徽', '江西', '河南', '湖北', '湖南', '吉林', '黑龙江']

        def classify_region(province):
            if province in eastern_provinces:
                return 'Eastern'
            elif province in central_provinces:
                return 'Central'
            else:
                return 'Western'

        df_regional = df.copy()
        df_regional['region'] = df_regional['province'].apply(classify_region)

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('地区间高校对比分析', fontsize=16, fontweight='bold')

        # 地区高校数量分布
        region_counts = df_regional['region'].value_counts()
        colors_region = [self.colors['regions'][region] for region in region_counts.index]

        ax1.bar(range(len(region_counts)), region_counts.values, color=colors_region)
        ax1.set_xlabel('地区')
        ax1.set_ylabel('高校数量')
        ax1.set_title('各地区高校数量分布')
        ax1.set_xticks(range(len(region_counts)))
        ax1.set_xticklabels(region_counts.index)
        ax1.grid(True, alpha=0.3)

        # 添加数值标签
        for i, v in enumerate(region_counts.values):
            ax1.text(i, v + 0.5, str(v), ha='center', va='bottom')

        # 地区总分对比
        if 'total_score' in df.columns:
            region_scores = [df_regional[df_regional['region'] == region]['total_score'].dropna()
                           for region in region_counts.index]

            bp2 = ax2.boxplot(region_scores, labels=region_counts.index, patch_artist=True)
            for patch, color in zip(bp2['boxes'], colors_region):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)

            ax2.set_ylabel('总分')
            ax2.set_title('各地区高校总分分布')
            ax2.grid(True, alpha=0.3)

        # 省份Top高校分布
        if 'ranking' in df.columns:
            top_universities = df_regional[df_regional['ranking'] <= 100]
            province_top_counts = top_universities['province'].value_counts().head(10)

            ax3.barh(range(len(province_top_counts)), province_top_counts.values)
            ax3.set_xlabel('Top 100高校数量')
            ax3.set_ylabel('省份')
            ax3.set_title('Top 100高校省份分布')
            ax3.set_yticks(range(len(province_top_counts)))
            ax3.set_yticklabels(province_top_counts.index)
            ax3.grid(True, alpha=0.3)

            # 添加数值标签
            for i, v in enumerate(province_top_counts.values):
                ax3.text(v + 0.1, i, str(v), va='center')

        # 985/211地区分布
        if all(col in df_regional.columns for col in ['is_985', 'is_211']):
            region_985 = df_regional[df_regional['is_985'] == True]['region'].value_counts()
            region_211 = df_regional[df_regional['is_211'] == True]['region'].value_counts()

            x_pos = np.arange(len(region_counts.index))
            width = 0.35

            region_985_ordered = [region_985.get(region, 0) for region in region_counts.index]
            region_211_ordered = [region_211.get(region, 0) for region in region_counts.index]

            ax4.bar(x_pos - width/2, region_985_ordered, width, label='985高校',
                   color=self.colors['danger'], alpha=0.8)
            ax4.bar(x_pos + width/2, region_211_ordered, width, label='211高校',
                   color=self.colors['warning'], alpha=0.8)

            ax4.set_xlabel('地区')
            ax4.set_ylabel('高校数量')
            ax4.set_title('各地区985/211高校分布')
            ax4.set_xticks(x_pos)
            ax4.set_xticklabels(region_counts.index)
            ax4.legend()
            ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        chart_path = self.static_dir / "regional_comparison.png"
        plt.savefig(chart_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()

        self.generated_charts['regional_comparison'] = str(chart_path)

    def _create_type_comparison(self, df: pd.DataFrame):
        """创建类型对比图"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('不同类型高校对比分析', fontsize=16, fontweight='bold')

        # 类型与总分关系
        if 'total_score' in df.columns:
            type_scores = []
            type_labels = []
            for utype in df['university_type'].unique():
                scores = df[df['university_type'] == utype]['total_score'].dropna()
                if len(scores) > 0:
                    type_scores.append(scores)
                    type_labels.append(utype)

            if type_scores:
                bp1 = ax1.boxplot(type_scores, labels=type_labels, patch_artist=True)
                colors_type = [self.colors['university_types'].get(label, self.colors['primary'])
                             for label in type_labels]

                for patch, color in zip(bp1['boxes'], colors_type):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.7)

                ax1.set_ylabel('总分')
                ax1.set_title('各类型高校总分分布')
                ax1.tick_params(axis='x', rotation=45)
                ax1.grid(True, alpha=0.3)

        # 类型平均得分雷达图
        score_columns = ['talent_development', 'scientific_research', 'faculty_strength']
        available_scores = [col for col in score_columns if col in df.columns]

        if len(available_scores) >= 3:
            ax2 = plt.subplot(2, 2, 2, projection='polar')

            categories = available_scores
            angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
            angles += angles[:1]

            # 选择主要类型进行对比
            main_types = df['university_type'].value_counts().head(4).index

            for i, utype in enumerate(main_types):
                type_data = df[df['university_type'] == utype]
                values = [type_data[col].mean() for col in categories]
                values += values[:1]

                color = self.colors['university_types'].get(utype, self.colors['primary'])
                ax2.plot(angles, values, 'o-', linewidth=2, label=utype, color=color)
                ax2.fill(angles, values, alpha=0.1, color=color)

            ax2.set_xticks(angles[:-1])
            ax2.set_xticklabels([col.replace('_', '\n') for col in categories])
            ax2.set_title('主要类型高校能力对比', y=1.1)
            ax2.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

        # 类型排名分布
        if 'ranking' in df.columns:
            ranking_bins = [0, 100, 200, 500, df['ranking'].max()]
            ranking_labels = ['Top 100', '101-200', '201-500', '500+']

            type_ranking_data = {}
            for utype in df['university_type'].value_counts().head(5).index:
                type_data = df[df['university_type'] == utype]
                ranking_dist = pd.cut(type_data['ranking'], bins=ranking_bins,
                                    labels=ranking_labels, include_lowest=True)
                type_ranking_data[utype] = ranking_dist.value_counts().reindex(ranking_labels, fill_value=0)

            x = np.arange(len(ranking_labels))
            width = 0.15

            for i, (utype, counts) in enumerate(type_ranking_data.items()):
                color = self.colors['university_types'].get(utype, self.colors['primary'])
                ax3.bar(x + i * width, counts, width, label=utype, color=color, alpha=0.8)

            ax3.set_xlabel('排名区间')
            ax3.set_ylabel('高校数量')
            ax3.set_title('各类型高校排名分布')
            ax3.set_xticks(x + width * 2)
            ax3.set_xticklabels(ranking_labels)
            ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            ax3.grid(True, alpha=0.3)

        # 类型统计表
        type_stats = df.groupby('university_type').agg({
            'total_score': ['count', 'mean', 'std'],
            'ranking': 'mean'
        }).round(2)

        # 将多级列名展平
        type_stats.columns = ['数量', '平均分', '标准差', '平均排名']
        type_stats = type_stats.sort_values('平均分', ascending=False).head(8)

        # 创建表格
        table_data = []
        for idx, row in type_stats.iterrows():
            table_data.append([idx, int(row['数量']), f"{row['平均分']:.1f}",
                             f"{row['标准差']:.1f}", f"{row['平均排名']:.0f}"])

        ax4.axis('tight')
        ax4.axis('off')
        table = ax4.table(cellText=table_data,
                         colLabels=['类型', '数量', '平均分', '标准差', '平均排名'],
                         cellLoc='center',
                         loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.2, 1.5)
        ax4.set_title('各类型高校统计表')

        plt.tight_layout()

        chart_path = self.static_dir / "type_comparison.png"
        plt.savefig(chart_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()

        self.generated_charts['type_comparison'] = str(chart_path)

    def _create_ranking_charts(self, df: pd.DataFrame):
        """创建排名和评分图表"""
        self.logger.info("生成排名和评分图表...")

        if 'ranking' in df.columns and 'total_score' in df.columns:
            self._create_ranking_score_analysis(df)

        self._create_top_universities_analysis(df)

    def _create_ranking_score_analysis(self, df: pd.DataFrame):
        """创建排名与得分分析图"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('排名与得分深度分析', fontsize=16, fontweight='bold')

        # 排名vs总分散点图
        ax1.scatter(df['ranking'], df['total_score'], alpha=0.6, s=30, color=self.colors['primary'])

        # 添加趋势线
        z = np.polyfit(df['ranking'].dropna(), df['total_score'].dropna(), 1)
        p = np.poly1d(z)
        ax1.plot(df['ranking'].sort_values(), p(df['ranking'].sort_values()),
                "r--", alpha=0.8, linewidth=2)

        ax1.set_xlabel('排名')
        ax1.set_ylabel('总分')
        ax1.set_title('排名与总分关系')
        ax1.grid(True, alpha=0.3)

        # 添加相关系数
        corr_coef = df['ranking'].corr(df['total_score'])
        ax1.text(0.05, 0.95, f'相关系数: {corr_coef:.3f}', transform=ax1.transAxes,
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

        # Top 50高校总分分布
        top_50 = df[df['ranking'] <= 50].copy()
        if len(top_50) > 0:
            ax2.hist(top_50['total_score'], bins=15, alpha=0.7, color=self.colors['success'],
                    edgecolor='black', label=f'Top 50 (n={len(top_50)})')
            ax2.axvline(top_50['total_score'].mean(), color='red', linestyle='--',
                       linewidth=2, label=f'平均分: {top_50["total_score"].mean():.1f}')
            ax2.set_xlabel('总分')
            ax2.set_ylabel('频数')
            ax2.set_title('Top 50高校总分分布')
            ax2.legend()
            ax2.grid(True, alpha=0.3)

        # 得分段排名分布
        score_bins = [0, 400, 500, 600, 700, 800, df['total_score'].max()]
        score_labels = ['<400', '400-500', '500-600', '600-700', '700-800', '800+']
        df['score_group'] = pd.cut(df['total_score'], bins=score_bins, labels=score_labels, include_lowest=True)

        score_ranking_stats = df.groupby('score_group')['ranking'].agg(['mean', 'median', 'count'])

        x_pos = range(len(score_ranking_stats))
        ax3.bar(x_pos, score_ranking_stats['mean'], alpha=0.7, color=self.colors['warning'],
               label='平均排名')
        ax3.bar(x_pos, score_ranking_stats['median'], alpha=0.7, color=self.colors['info'],
               width=0.6, label='中位排名')

        ax3.set_xlabel('得分区间')
        ax3.set_ylabel('排名')
        ax3.set_title('不同得分区间的排名分布')
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(score_ranking_stats.index, rotation=45)
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 排名改进潜力分析（基于各维度得分）
        if all(col in df.columns for col in ['talent_development', 'scientific_research']):
            # 计算理论排名（基于总分）
            df_analysis = df.copy()
            df_analysis['theoretical_ranking'] = df_analysis['total_score'].rank(ascending=False, method='min')
            df_analysis['ranking_gap'] = df_analysis['ranking'] - df_analysis['theoretical_ranking']

            # 显示排名差异最大的高校
            extreme_gaps = df_analysis.nlargest(10, 'ranking_gap')[['university_name', 'ranking', 'theoretical_ranking', 'ranking_gap']]

            if len(extreme_gaps) > 0:
                # 创建水平条形图
                y_pos = range(len(extreme_gaps))
                ax4.barh(y_pos, extreme_gaps['ranking_gap'], color=self.colors['danger'], alpha=0.7)
                ax4.set_yticks(y_pos)
                ax4.set_yticklabels([name[:10] + '...' if len(name) > 10 else name
                                   for name in extreme_gaps['university_name']], fontsize=8)
                ax4.set_xlabel('排名差异 (实际排名 - 理论排名)')
                ax4.set_title('排名与得分不匹配的高校')
                ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        chart_path = self.static_dir / "ranking_score_analysis.png"
        plt.savefig(chart_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()

        self.generated_charts['ranking_score_analysis'] = str(chart_path)

    def _create_top_universities_analysis(self, df: pd.DataFrame):
        """创建顶尖高校分析图"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('顶尖高校深度分析', fontsize=16, fontweight='bold')

        # Top 20高校排名
        if 'ranking' in df.columns:
            top_20 = df.nsmallest(20, 'ranking')[['university_name', 'ranking', 'total_score']]

            y_pos = range(len(top_20))
            bars = ax1.barh(y_pos, top_20['total_score'], color=self.colors['primary'], alpha=0.8)

            ax1.set_yticks(y_pos)
            ax1.set_yticklabels([name[:12] + '...' if len(name) > 12 else name
                               for name in top_20['university_name']], fontsize=8)
            ax1.set_xlabel('总分')
            ax1.set_title('Top 20高校总分排行')
            ax1.grid(True, alpha=0.3)

            # 添加分数标签
            for i, (bar, score) in enumerate(zip(bars, top_20['total_score'])):
                ax1.text(score + 5, i, f'{score:.1f}', va='center', fontsize=8)

        # Top高校地区分布
        if all(col in df.columns for col in ['ranking', 'province']):
            top_50_provinces = df[df['ranking'] <= 50]['province'].value_counts().head(10)

            colors_gradient = sns.color_palette("viridis", len(top_50_provinces))
            wedges, texts, autotexts = ax2.pie(top_50_provinces.values, labels=top_50_provinces.index,
                                              autopct='%1.0f%%', colors=colors_gradient, startangle=90)
            ax2.set_title('Top 50高校省份分布')

        # 各维度Top 10对比
        score_columns = ['talent_development', 'scientific_research', 'faculty_strength']
        available_scores = [col for col in score_columns if col in df.columns]

        if len(available_scores) >= 2:
            top_scores = {}
            for col in available_scores[:3]:  # 只取前3个维度
                top_scores[col] = df.nlargest(5, col)['university_name'].tolist()

            # 创建维度对比表
            max_len = max(len(scores) for scores in top_scores.values())
            table_data = []

            for i in range(max_len):
                row = []
                for col in top_scores.keys():
                    if i < len(top_scores[col]):
                        name = top_scores[col][i]
                        row.append(name[:8] + '...' if len(name) > 8 else name)
                    else:
                        row.append('')
                table_data.append(row)

            ax3.axis('tight')
            ax3.axis('off')
            table = ax3.table(cellText=table_data,
                             colLabels=[col.replace('_', '\n') for col in top_scores.keys()],
                             cellLoc='center',
                             loc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            table.scale(1.2, 1.5)
            ax3.set_title('各维度Top 5高校')

        # 985高校总分排名
        if all(col in df.columns for col in ['is_985', 'total_score', 'university_name']):
            universities_985 = df[df['is_985'] == True].nlargest(10, 'total_score')

            if len(universities_985) > 0:
                y_pos = range(len(universities_985))
                ax4.barh(y_pos, universities_985['total_score'], color=self.colors['danger'], alpha=0.8)

                ax4.set_yticks(y_pos)
                ax4.set_yticklabels([name[:10] + '...' if len(name) > 10 else name
                                   for name in universities_985['university_name']], fontsize=8)
                ax4.set_xlabel('总分')
                ax4.set_title('985高校总分Top 10')
                ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        chart_path = self.static_dir / "top_universities_analysis.png"
        plt.savefig(chart_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()

        self.generated_charts['top_universities_analysis'] = str(chart_path)

    def _create_geographic_charts(self, df: pd.DataFrame):
        """创建地理空间图表"""
        self.logger.info("生成地理空间图表...")

        if 'province' in df.columns:
            self._create_provincial_map(df)
            self._create_regional_treemap(df)

    def _create_provincial_map(self, df: pd.DataFrame):
        """创建省份分布地图（简化版）"""
        # 由于地图绘制需要额外的地理数据包，这里创建一个替代的可视化
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 8))
        fig.suptitle('高校地理分布分析', fontsize=16, fontweight='bold')

        # 省份高校数量
        province_counts = df['province'].value_counts().head(15)

        y_pos = range(len(province_counts))
        bars = ax1.barh(y_pos, province_counts.values, color=self.colors['primary'], alpha=0.8)

        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(province_counts.index)
        ax1.set_xlabel('高校数量')
        ax1.set_title('各省高校数量Top 15')
        ax1.grid(True, alpha=0.3)

        # 添加数值标签
        for i, (bar, count) in enumerate(zip(bars, province_counts.values)):
            ax1.text(count + 0.5, i, str(count), va='center')

        # 省份平均得分
        if 'total_score' in df.columns:
            province_avg_scores = df.groupby('province')['total_score'].mean().sort_values(ascending=False).head(15)

            y_pos = range(len(province_avg_scores))
            bars2 = ax2.barh(y_pos, province_avg_scores.values, color=self.colors['success'], alpha=0.8)

            ax2.set_yticks(y_pos)
            ax2.set_yticklabels(province_avg_scores.index)
            ax2.set_xlabel('平均总分')
            ax2.set_title('各省高校平均得分Top 15')
            ax2.grid(True, alpha=0.3)

            # 添加分数标签
            for i, (bar, score) in enumerate(zip(bars2, province_avg_scores.values)):
                ax2.text(score + 5, i, f'{score:.1f}', va='center')

        plt.tight_layout()

        chart_path = self.static_dir / "provincial_analysis.png"
        plt.savefig(chart_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()

        self.generated_charts['provincial_analysis'] = str(chart_path)

    def _create_regional_treemap(self, df: pd.DataFrame):
        """创建地区树状图"""
        try:
            # 创建地区分类
            eastern_provinces = ['北京', '上海', '江苏', '浙江', '广东', '福建', '山东', '天津', '河北', '辽宁', '海南']
            central_provinces = ['山西', '安徽', '江西', '河南', '湖北', '湖南', '吉林', '黑龙江']

            def classify_region(province):
                if province in eastern_provinces:
                    return 'Eastern'
                elif province in central_provinces:
                    return 'Central'
                else:
                    return 'Western'

            df_regional = df.copy()
            df_regional['region'] = df_regional['province'].apply(classify_region)

            # 计算各省高校数量
            province_counts = df_regional['province'].value_counts()
            region_colors = []

            for province in province_counts.index:
                region = df_regional[df_regional['province'] == province]['region'].iloc[0]
                region_colors.append(self.colors['regions'][region])

            # 创建树状图
            fig, ax = plt.subplots(figsize=(15, 10))

            squarify.plot(sizes=province_counts.values,
                         label=[f'{prov}\n{count}所' for prov, count in province_counts.items()],
                         color=region_colors, alpha=0.8, ax=ax)

            ax.set_title('全国高校省份分布树状图\n(面积大小表示高校数量)', fontsize=16, fontweight='bold')
            ax.axis('off')

            # 添加图例
            from matplotlib.patches import Patch
            legend_elements = [Patch(facecolor=color, label=region)
                             for region, color in self.colors['regions'].items()]
            ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1, 1))

            plt.tight_layout()

            chart_path = self.static_dir / "regional_treemap.png"
            plt.savefig(chart_path, dpi=self.dpi, bbox_inches='tight')
            plt.close()

            self.generated_charts['regional_treemap'] = str(chart_path)

        except ImportError:
            self.logger.warning("squarify包未安装，跳过树状图生成")

    def _create_advanced_charts(self, df: pd.DataFrame):
        """创建高级分析图表"""
        self.logger.info("生成高级分析图表...")

        self._create_pca_visualization(df)
        self._create_clustering_visualization(df)

    def _create_pca_visualization(self, df: pd.DataFrame):
        """创建主成分分析可视化"""
        try:
            from sklearn.decomposition import PCA
            from sklearn.preprocessing import StandardScaler

            # 选择数值变量
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) < 3:
                self.logger.warning("数值变量不足，跳过PCA可视化")
                return

            # 数据预处理
            data_clean = df[numeric_cols].dropna()
            if len(data_clean) < 10:
                self.logger.warning("清洁数据不足，跳过PCA可视化")
                return

            scaler = StandardScaler()
            data_scaled = scaler.fit_transform(data_clean)

            # 执行PCA
            pca = PCA()
            pca_data = pca.fit_transform(data_scaled)

            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('主成分分析结果', fontsize=16, fontweight='bold')

            # 方差解释比例
            explained_variance_ratio = pca.explained_variance_ratio_
            cumulative_variance_ratio = np.cumsum(explained_variance_ratio)

            ax1.bar(range(1, len(explained_variance_ratio) + 1), explained_variance_ratio,
                   alpha=0.7, color=self.colors['primary'])
            ax1.set_xlabel('主成分')
            ax1.set_ylabel('方差解释比例')
            ax1.set_title('各主成分方差解释比例')
            ax1.grid(True, alpha=0.3)

            # 累积方差解释比例
            ax2.plot(range(1, len(cumulative_variance_ratio) + 1), cumulative_variance_ratio,
                    'o-', color=self.colors['secondary'], linewidth=2)
            ax2.axhline(y=0.9, color='red', linestyle='--', alpha=0.7, label='90%阈值')
            ax2.set_xlabel('主成分数量')
            ax2.set_ylabel('累积方差解释比例')
            ax2.set_title('累积方差解释比例')
            ax2.legend()
            ax2.grid(True, alpha=0.3)

            # PC1 vs PC2 散点图
            ax3.scatter(pca_data[:, 0], pca_data[:, 1], alpha=0.6, s=20, color=self.colors['success'])
            ax3.set_xlabel(f'PC1 ({explained_variance_ratio[0]:.1%} variance)')
            ax3.set_ylabel(f'PC2 ({explained_variance_ratio[1]:.1%} variance)')
            ax3.set_title('前两个主成分散点图')
            ax3.grid(True, alpha=0.3)

            # 载荷图
            loadings = pca.components_[:2, :].T * np.sqrt(pca.explained_variance_[:2])

            for i, (var, loading) in enumerate(zip(numeric_cols, loadings)):
                if i < 10:  # 只显示前10个变量避免拥挤
                    ax4.arrow(0, 0, loading[0], loading[1], head_width=0.02, head_length=0.02,
                             fc=self.colors['danger'], ec=self.colors['danger'], alpha=0.7)
                    ax4.text(loading[0] * 1.1, loading[1] * 1.1, var[:8], fontsize=8, ha='center')

            ax4.set_xlabel(f'PC1 ({explained_variance_ratio[0]:.1%} variance)')
            ax4.set_ylabel(f'PC2 ({explained_variance_ratio[1]:.1%} variance)')
            ax4.set_title('主成分载荷图')
            ax4.grid(True, alpha=0.3)
            ax4.set_xlim(-1, 1)
            ax4.set_ylim(-1, 1)

            plt.tight_layout()

            chart_path = self.static_dir / "pca_analysis.png"
            plt.savefig(chart_path, dpi=self.dpi, bbox_inches='tight')
            plt.close()

            self.generated_charts['pca_analysis'] = str(chart_path)

        except ImportError:
            self.logger.warning("sklearn未安装，跳过PCA可视化")

    def _create_clustering_visualization(self, df: pd.DataFrame):
        """创建聚类分析可视化"""
        try:
            from sklearn.cluster import KMeans
            from sklearn.preprocessing import StandardScaler

            # 选择数值变量
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) < 2:
                self.logger.warning("数值变量不足，跳过聚类可视化")
                return

            # 数据预处理
            data_clean = df[numeric_cols].dropna()
            if len(data_clean) < 10:
                self.logger.warning("清洁数据不足，跳过聚类可视化")
                return

            scaler = StandardScaler()
            data_scaled = scaler.fit_transform(data_clean)

            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('聚类分析结果', fontsize=16, fontweight='bold')

            # 肘部法则确定最优聚类数
            inertias = []
            k_range = range(1, 11)

            for k in k_range:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                kmeans.fit(data_scaled)
                inertias.append(kmeans.inertia_)

            ax1.plot(k_range, inertias, 'o-', color=self.colors['primary'], linewidth=2)
            ax1.set_xlabel('聚类数 (k)')
            ax1.set_ylabel('簇内平方和 (WCSS)')
            ax1.set_title('肘部法则确定最优聚类数')
            ax1.grid(True, alpha=0.3)

            # 使用最优聚类数进行聚类
            optimal_k = 4  # 可以根据肘部法则结果调整
            kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(data_scaled)

            # 如果有PCA，使用前两个主成分可视化聚类结果
            try:
                from sklearn.decomposition import PCA
                pca = PCA(n_components=2)
                pca_data = pca.fit_transform(data_scaled)

                colors_cluster = sns.color_palette(self.color_palette, optimal_k)
                for i in range(optimal_k):
                    cluster_points = pca_data[cluster_labels == i]
                    ax2.scatter(cluster_points[:, 0], cluster_points[:, 1],
                               c=[colors_cluster[i]], label=f'聚类 {i+1}', alpha=0.7, s=30)

                # 标记聚类中心
                centroids_pca = pca.transform(kmeans.cluster_centers_)
                ax2.scatter(centroids_pca[:, 0], centroids_pca[:, 1],
                           c='red', marker='x', s=200, linewidths=3, label='聚类中心')

                ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
                ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
                ax2.set_title('K-means聚类结果 (PCA降维)')
                ax2.legend()
                ax2.grid(True, alpha=0.3)

            except:
                # 如果PCA失败，使用前两个变量
                if len(numeric_cols) >= 2:
                    colors_cluster = sns.color_palette(self.color_palette, optimal_k)
                    for i in range(optimal_k):
                        cluster_points = data_clean.iloc[cluster_labels == i]
                        ax2.scatter(cluster_points.iloc[:, 0], cluster_points.iloc[:, 1],
                                   c=[colors_cluster[i]], label=f'聚类 {i+1}', alpha=0.7, s=30)

                    ax2.set_xlabel(numeric_cols[0])
                    ax2.set_ylabel(numeric_cols[1])
                    ax2.set_title('K-means聚类结果')
                    ax2.legend()
                    ax2.grid(True, alpha=0.3)

            # 聚类特征分析
            cluster_stats = pd.DataFrame(data_clean)
            cluster_stats['cluster'] = cluster_labels

            # 选择几个关键特征进行分析
            key_features = numeric_cols[:4] if len(numeric_cols) >= 4 else numeric_cols
            cluster_means = cluster_stats.groupby('cluster')[key_features].mean()

            # 绘制聚类特征热力图
            sns.heatmap(cluster_means.T, annot=True, cmap='RdYlBu_r', ax=ax3, fmt='.2f')
            ax3.set_title('各聚类特征均值对比')
            ax3.set_xlabel('聚类')
            ax3.set_ylabel('特征')

            # 聚类大小分布
            cluster_sizes = pd.Series(cluster_labels).value_counts().sort_index()
            ax4.bar(range(len(cluster_sizes)), cluster_sizes.values,
                   color=colors_cluster[:len(cluster_sizes)], alpha=0.8)
            ax4.set_xlabel('聚类')
            ax4.set_ylabel('样本数量')
            ax4.set_title('各聚类样本数量分布')
            ax4.set_xticks(range(len(cluster_sizes)))
            ax4.set_xticklabels([f'聚类 {i+1}' for i in range(len(cluster_sizes))])
            ax4.grid(True, alpha=0.3)

            # 添加数值标签
            for i, v in enumerate(cluster_sizes.values):
                ax4.text(i, v + 0.5, str(v), ha='center', va='bottom')

            plt.tight_layout()

            chart_path = self.static_dir / "clustering_analysis.png"
            plt.savefig(chart_path, dpi=self.dpi, bbox_inches='tight')
            plt.close()

            self.generated_charts['clustering_analysis'] = str(chart_path)

        except ImportError:
            self.logger.warning("sklearn未安装，跳过聚类可视化")

    def _create_interactive_charts(self, df: pd.DataFrame):
        """创建交互式图表"""
        self.logger.info("生成交互式图表...")

        self._create_interactive_scatter(df)
        self._create_interactive_ranking_chart(df)
        self._create_interactive_comparison(df)

    def _create_interactive_scatter(self, df: pd.DataFrame):
        """创建交互式散点图"""
        if 'total_score' in df.columns and 'ranking' in df.columns:
            # 创建颜色映射
            color_column = 'university_type' if 'university_type' in df.columns else None

            fig = px.scatter(df,
                           x='ranking',
                           y='total_score',
                           color=color_column,
                           hover_data=['university_name', 'province'] if 'university_name' in df.columns else None,
                           title='高校排名与总分交互式散点图',
                           labels={'ranking': '排名', 'total_score': '总分'})

            fig.update_layout(
                font=dict(family="SimHei", size=12),
                title_font_size=16,
                xaxis_title='排名',
                yaxis_title='总分'
            )

            chart_path = self.interactive_dir / "interactive_scatter.html"
            fig.write_html(str(chart_path))
            self.generated_charts['interactive_scatter'] = str(chart_path)

    def _create_interactive_ranking_chart(self, df: pd.DataFrame):
        """创建交互式排名图表"""
        if all(col in df.columns for col in ['university_name', 'ranking', 'total_score']):
            top_50 = df.nsmallest(50, 'ranking')

            fig = px.bar(top_50,
                        x='university_name',
                        y='total_score',
                        hover_data=['ranking', 'province'] if 'province' in df.columns else ['ranking'],
                        title='Top 50高校总分排行榜',
                        labels={'university_name': '高校名称', 'total_score': '总分'})

            fig.update_layout(
                font=dict(family="SimHei", size=10),
                title_font_size=16,
                xaxis_title='高校名称',
                yaxis_title='总分',
                xaxis={'tickangle': 45}
            )

            chart_path = self.interactive_dir / "interactive_ranking.html"
            fig.write_html(str(chart_path))
            self.generated_charts['interactive_ranking'] = str(chart_path)

    def _create_interactive_comparison(self, df: pd.DataFrame):
        """创建交互式对比图表"""
        if 'university_type' in df.columns and 'total_score' in df.columns:
            fig = px.box(df,
                        x='university_type',
                        y='total_score',
                        title='不同类型高校总分分布对比',
                        labels={'university_type': '高校类型', 'total_score': '总分'})

            fig.update_layout(
                font=dict(family="SimHei", size=12),
                title_font_size=16,
                xaxis_title='高校类型',
                yaxis_title='总分'
            )

            chart_path = self.interactive_dir / "interactive_comparison.html"
            fig.write_html(str(chart_path))
            self.generated_charts['interactive_comparison'] = str(chart_path)

    def _create_dashboard(self, df: pd.DataFrame):
        """创建综合仪表板"""
        self.logger.info("生成综合仪表板...")

        try:
            # 创建仪表板布局
            fig = make_subplots(
                rows=3, cols=2,
                subplot_titles=(
                    '高校数量分布', '总分分布',
                    '地区分布', '类型对比',
                    '排名vs总分关系', '985/211分布'
                ),
                specs=[
                    [{"type": "pie"}, {"type": "histogram"}],
                    [{"type": "bar"}, {"type": "box"}],
                    [{"type": "scatter"}, {"type": "bar"}]
                ]
            )

            # 1. 高校类型分布饼图
            if 'university_type' in df.columns:
                type_counts = df['university_type'].value_counts()
                fig.add_trace(
                    go.Pie(labels=type_counts.index, values=type_counts.values, name="高校类型"),
                    row=1, col=1
                )

            # 2. 总分分布直方图
            if 'total_score' in df.columns:
                fig.add_trace(
                    go.Histogram(x=df['total_score'], name="总分分布", nbinsx=30),
                    row=1, col=2
                )

            # 3. 地区分布
            if 'province' in df.columns:
                province_counts = df['province'].value_counts().head(10)
                fig.add_trace(
                    go.Bar(x=province_counts.index, y=province_counts.values, name="地区分布"),
                    row=2, col=1
                )

            # 4. 类型总分对比
            if all(col in df.columns for col in ['university_type', 'total_score']):
                for utype in df['university_type'].unique()[:5]:  # 只显示前5个类型
                    type_data = df[df['university_type'] == utype]['total_score']
                    fig.add_trace(
                        go.Box(y=type_data, name=utype),
                        row=2, col=2
                    )

            # 5. 排名vs总分散点图
            if all(col in df.columns for col in ['ranking', 'total_score']):
                fig.add_trace(
                    go.Scatter(x=df['ranking'], y=df['total_score'],
                             mode='markers', name="排名vs总分",
                             text=df['university_name'] if 'university_name' in df.columns else None),
                    row=3, col=1
                )

            # 6. 985/211分布
            if all(col in df.columns for col in ['is_985', 'is_211']):
                categories = ['985高校', '211高校', '普通高校']
                counts = [
                    df['is_985'].sum(),
                    df['is_211'].sum() - df['is_985'].sum(),  # 211但非985
                    len(df) - df['is_211'].sum()  # 非211
                ]
                fig.add_trace(
                    go.Bar(x=categories, y=counts, name="985/211分布"),
                    row=3, col=2
                )

            # 更新布局
            fig.update_layout(
                height=1200,
                title_text="2023软科大学排名综合仪表板",
                title_font_size=20,
                font=dict(family="SimHei", size=10),
                showlegend=False
            )

            chart_path = self.interactive_dir / "comprehensive_dashboard.html"
            fig.write_html(str(chart_path))
            self.generated_charts['comprehensive_dashboard'] = str(chart_path)

        except Exception as e:
            self.logger.error(f"仪表板生成失败: {e}")

    def get_chart_summary(self) -> Dict[str, Any]:
        """获取图表生成摘要"""
        return {
            'total_charts': len(self.generated_charts),
            'static_charts': len([path for path in self.generated_charts.values()
                                if 'static' in path]),
            'interactive_charts': len([path for path in self.generated_charts.values()
                                     if 'interactive' in path]),
            'chart_list': list(self.generated_charts.keys()),
            'output_directory': str(self.output_dir)
        }