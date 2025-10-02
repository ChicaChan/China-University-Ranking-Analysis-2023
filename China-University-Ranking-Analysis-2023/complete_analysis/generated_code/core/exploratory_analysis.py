#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
探索性数据分析模块
==================

提供全面的探索性数据分析功能，包括描述性统计、相关性分析、
聚类分析和主成分分析等。

主要功能:
- 描述性统计分析
- 相关性和依赖关系分析
- 分布分析和可视化
- 聚类分析
- 主成分分析
- 统计检验
- 自动化洞察发现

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
from dataclasses import dataclass, field
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

warnings.filterwarnings('ignore')


@dataclass
class StatisticalInsight:
    """统计洞察数据类"""
    insight_type: str
    title: str
    description: str
    significance: float
    evidence: Dict[str, Any]
    recommendations: List[str] = field(default_factory=list)


@dataclass
class ClusterResult:
    """聚类结果数据类"""
    method: str
    n_clusters: int
    labels: np.ndarray
    centroids: Optional[np.ndarray] = None
    silhouette_score: Optional[float] = None
    inertia: Optional[float] = None


class ExploratoryAnalyzer:
    """
    探索性数据分析器

    提供全面的探索性数据分析功能，包括统计分析、
    相关性分析、聚类分析和降维分析等。

    Attributes:
        output_dir (Path): 输出目录
        correlation_threshold (float): 相关性阈值
        logger (logging.Logger): 日志记录器
        insights (List[StatisticalInsight]): 发现的统计洞察
    """

    def __init__(self,
                 output_dir: Union[str, Path] = "exploratory_analysis",
                 correlation_threshold: float = 0.5,
                 logger: Optional[logging.Logger] = None):
        """
        初始化探索性分析器

        Args:
            output_dir (Union[str, Path]): 输出目录
            correlation_threshold (float): 相关性阈值
            logger (Optional[logging.Logger]): 日志记录器
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.correlation_threshold = correlation_threshold
        self.logger = logger or self._setup_logger()

        # 分析结果存储
        self.insights: List[StatisticalInsight] = []
        self.cluster_results: Dict[str, ClusterResult] = {}
        self.pca_results: Optional[Dict[str, Any]] = None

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

    def analyze(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        执行完整的探索性数据分析

        Args:
            df (pd.DataFrame): 待分析的数据

        Returns:
            Dict[str, Any]: 探索性分析结果
        """
        self.logger.info("开始执行探索性数据分析...")

        # 重置分析结果
        self.insights = []
        self.cluster_results = {}
        self.pca_results = None

        results = {}

        # 1. 基础统计分析
        self.logger.info("执行基础统计分析...")
        results['descriptive_statistics'] = self._descriptive_analysis(df)

        # 2. 分布分析
        self.logger.info("执行分布分析...")
        results['distribution_analysis'] = self._distribution_analysis(df)

        # 3. 相关性分析
        self.logger.info("执行相关性分析...")
        results['correlation_analysis'] = self._correlation_analysis(df)

        # 4. 聚类分析
        self.logger.info("执行聚类分析...")
        results['clustering_analysis'] = self._clustering_analysis(df)

        # 5. 主成分分析
        self.logger.info("执行主成分分析...")
        results['pca_analysis'] = self._pca_analysis(df)

        # 6. 统计检验
        self.logger.info("执行统计检验...")
        results['statistical_tests'] = self._statistical_tests(df)

        # 7. 自动洞察发现
        self.logger.info("执行自动洞察发现...")
        results['insights'] = self._discover_insights(df, results)

        # 8. 生成分析摘要
        results['summary'] = self._generate_analysis_summary(df, results)

        # 保存分析结果
        self._save_analysis_results(results)

        self.logger.info("探索性数据分析完成")
        return results

    def _descriptive_analysis(self, df: pd.DataFrame) -> Dict[str, Any]:
        """基础描述性统计分析"""
        numeric_df = df.select_dtypes(include=[np.number])
        categorical_df = df.select_dtypes(include=['object', 'category'])

        results = {
            'numeric_summary': {},
            'categorical_summary': {},
            'missing_values': df.isnull().sum().to_dict(),
            'data_types': df.dtypes.astype(str).to_dict(),
            'shape': df.shape
        }

        # 数值型变量统计
        if not numeric_df.empty:
            results['numeric_summary'] = {
                'basic_stats': numeric_df.describe().to_dict(),
                'skewness': numeric_df.skew().to_dict(),
                'kurtosis': numeric_df.kurtosis().to_dict(),
                'variance': numeric_df.var().to_dict(),
                'coefficient_of_variation': (numeric_df.std() / numeric_df.mean()).to_dict()
            }

            # 检测偏态分布
            for col in numeric_df.columns:
                skewness = numeric_df[col].skew()
                if abs(skewness) > 1:
                    insight = StatisticalInsight(
                        insight_type="distribution",
                        title=f"变量 {col} 存在偏态分布",
                        description=f"偏度值为 {skewness:.3f}，{'右偏' if skewness > 0 else '左偏'}分布",
                        significance=abs(skewness),
                        evidence={'skewness': skewness, 'column': col},
                        recommendations=["考虑使用对数变换或Box-Cox变换", "选择适合偏态分布的统计方法"]
                    )
                    self.insights.append(insight)

        # 分类型变量统计
        if not categorical_df.empty:
            for col in categorical_df.columns:
                value_counts = categorical_df[col].value_counts()
                results['categorical_summary'][col] = {
                    'unique_values': categorical_df[col].nunique(),
                    'value_counts': value_counts.to_dict(),
                    'most_frequent': value_counts.index[0] if not value_counts.empty else None,
                    'frequency_percentage': (value_counts / len(categorical_df) * 100).to_dict()
                }

        return results

    def _distribution_analysis(self, df: pd.DataFrame) -> Dict[str, Any]:
        """分布分析"""
        numeric_df = df.select_dtypes(include=[np.number])
        results = {}

        for col in numeric_df.columns:
            data = numeric_df[col].dropna()
            if len(data) == 0:
                continue

            # 正态性检验
            shapiro_stat, shapiro_p = stats.shapiro(data) if len(data) <= 5000 else (np.nan, np.nan)
            ks_stat, ks_p = stats.kstest(data, 'norm', args=(data.mean(), data.std()))

            # 分布拟合
            distributions = ['norm', 'lognorm', 'gamma', 'beta']
            best_dist = None
            best_params = None
            best_sse = np.inf

            for dist_name in distributions:
                try:
                    dist = getattr(stats, dist_name)
                    params = dist.fit(data)
                    # 计算拟合优度
                    y_observed, bins = np.histogram(data, bins=30, density=True)
                    bin_centers = (bins[:-1] + bins[1:]) / 2
                    y_expected = dist.pdf(bin_centers, *params)
                    sse = np.sum((y_observed - y_expected) ** 2)

                    if sse < best_sse:
                        best_sse = sse
                        best_dist = dist_name
                        best_params = params

                except:
                    continue

            results[col] = {
                'normality_tests': {
                    'shapiro_wilk': {'statistic': shapiro_stat, 'p_value': shapiro_p},
                    'kolmogorov_smirnov': {'statistic': ks_stat, 'p_value': ks_p}
                },
                'best_fit_distribution': {
                    'distribution': best_dist,
                    'parameters': best_params,
                    'sse': best_sse
                },
                'outliers': self._detect_outliers(data)
            }

            # 如果不符合正态分布，添加洞察
            if shapiro_p < 0.05 or ks_p < 0.05:
                insight = StatisticalInsight(
                    insight_type="distribution",
                    title=f"变量 {col} 不符合正态分布",
                    description=f"Shapiro-Wilk检验 p值: {shapiro_p:.4f}, KS检验 p值: {ks_p:.4f}",
                    significance=1 - min(shapiro_p, ks_p),
                    evidence={'shapiro_p': shapiro_p, 'ks_p': ks_p, 'column': col},
                    recommendations=["使用非参数统计方法", "考虑数据变换", "选择合适的分布模型"]
                )
                self.insights.append(insight)

        return results

    def _correlation_analysis(self, df: pd.DataFrame) -> Dict[str, Any]:
        """相关性分析"""
        numeric_df = df.select_dtypes(include=[np.number])

        if numeric_df.empty:
            return {'message': 'No numeric columns for correlation analysis'}

        # 计算不同类型的相关系数
        pearson_corr = numeric_df.corr(method='pearson')
        spearman_corr = numeric_df.corr(method='spearman')
        kendall_corr = numeric_df.corr(method='kendall')

        # 寻找强相关关系
        strong_correlations = []
        for i in range(len(pearson_corr.columns)):
            for j in range(i + 1, len(pearson_corr.columns)):
                col1, col2 = pearson_corr.columns[i], pearson_corr.columns[j]
                corr_value = pearson_corr.iloc[i, j]

                if abs(corr_value) >= self.correlation_threshold:
                    strong_correlations.append({
                        'variable1': col1,
                        'variable2': col2,
                        'pearson_correlation': corr_value,
                        'spearman_correlation': spearman_corr.loc[col1, col2],
                        'kendall_correlation': kendall_corr.loc[col1, col2]
                    })

                    # 添加洞察
                    if abs(corr_value) > 0.7:
                        insight = StatisticalInsight(
                            insight_type="correlation",
                            title=f"变量 {col1} 和 {col2} 存在强相关性",
                            description=f"Pearson相关系数: {corr_value:.3f}",
                            significance=abs(corr_value),
                            evidence={'correlation': corr_value, 'var1': col1, 'var2': col2},
                            recommendations=["检查是否存在多重共线性", "考虑变量选择或降维", "注意因果关系的解释"]
                        )
                        self.insights.append(insight)

        # 偏相关分析
        partial_correlations = self._calculate_partial_correlations(numeric_df)

        results = {
            'correlation_matrices': {
                'pearson': pearson_corr.to_dict(),
                'spearman': spearman_corr.to_dict(),
                'kendall': kendall_corr.to_dict()
            },
            'strong_correlations': strong_correlations,
            'partial_correlations': partial_correlations,
            'correlation_summary': {
                'max_correlation': float(pearson_corr.abs().max().max()),
                'mean_correlation': float(pearson_corr.abs().mean().mean()),
                'highly_correlated_pairs': len([c for c in strong_correlations if abs(c['pearson_correlation']) > 0.8])
            }
        }

        return results

    def _calculate_partial_correlations(self, df: pd.DataFrame) -> Dict[str, Any]:
        """计算偏相关系数"""
        try:
            from sklearn.covariance import LedoitWolf

            # 标准化数据
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(df)

            # 计算协方差矩阵
            cov_estimator = LedoitWolf()
            cov_matrix = cov_estimator.fit(scaled_data).covariance_

            # 计算偏相关矩阵
            precision_matrix = np.linalg.inv(cov_matrix)
            partial_corr_matrix = np.zeros_like(precision_matrix)

            for i in range(len(precision_matrix)):
                for j in range(len(precision_matrix)):
                    if i != j:
                        partial_corr_matrix[i, j] = -precision_matrix[i, j] / np.sqrt(
                            precision_matrix[i, i] * precision_matrix[j, j]
                        )

            # 转换为DataFrame
            partial_corr_df = pd.DataFrame(
                partial_corr_matrix,
                index=df.columns,
                columns=df.columns
            )

            return partial_corr_df.to_dict()

        except Exception as e:
            self.logger.warning(f"偏相关计算失败: {e}")
            return {}

    def _clustering_analysis(self, df: pd.DataFrame) -> Dict[str, Any]:
        """聚类分析"""
        numeric_df = df.select_dtypes(include=[np.number])

        if numeric_df.empty or len(numeric_df) < 10:
            return {'message': 'Insufficient data for clustering analysis'}

        # 数据预处理
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(numeric_df.fillna(numeric_df.mean()))

        results = {}

        # K-means聚类
        results['kmeans'] = self._perform_kmeans_clustering(scaled_data, numeric_df.index)

        # 层次聚类
        results['hierarchical'] = self._perform_hierarchical_clustering(scaled_data, numeric_df.index)

        # DBSCAN聚类
        results['dbscan'] = self._perform_dbscan_clustering(scaled_data, numeric_df.index)

        # 最优聚类数分析
        results['optimal_clusters'] = self._find_optimal_clusters(scaled_data)

        return results

    def _perform_kmeans_clustering(self, data: np.ndarray, index: pd.Index) -> Dict[str, Any]:
        """执行K-means聚类"""
        results = {}

        # 尝试不同的聚类数
        max_clusters = min(10, len(data) // 5)
        inertias = []
        silhouette_scores = []

        for n_clusters in range(2, max_clusters + 1):
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            labels = kmeans.fit_predict(data)

            inertias.append(kmeans.inertia_)

            # 计算轮廓系数
            from sklearn.metrics import silhouette_score
            sil_score = silhouette_score(data, labels)
            silhouette_scores.append(sil_score)

        # 选择最优聚类数（轮廓系数最高）
        optimal_k = np.argmax(silhouette_scores) + 2

        # 使用最优K进行最终聚类
        final_kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
        final_labels = final_kmeans.fit_predict(data)

        self.cluster_results['kmeans'] = ClusterResult(
            method='kmeans',
            n_clusters=optimal_k,
            labels=final_labels,
            centroids=final_kmeans.cluster_centers_,
            silhouette_score=silhouette_scores[optimal_k - 2],
            inertia=final_kmeans.inertia_
        )

        results = {
            'optimal_clusters': optimal_k,
            'cluster_labels': final_labels.tolist(),
            'cluster_centers': final_kmeans.cluster_centers_.tolist(),
            'inertia': final_kmeans.inertia_,
            'silhouette_score': silhouette_scores[optimal_k - 2],
            'elbow_analysis': {
                'n_clusters_range': list(range(2, max_clusters + 1)),
                'inertias': inertias,
                'silhouette_scores': silhouette_scores
            }
        }

        return results

    def _perform_hierarchical_clustering(self, data: np.ndarray, index: pd.Index) -> Dict[str, Any]:
        """执行层次聚类"""
        try:
            # 计算链接矩阵
            linkage_matrix = linkage(data, method='ward')

            # 根据距离阈值确定聚类数
            max_d = linkage_matrix[-10, 2]  # 取倒数第10个合并的距离作为阈值
            clusters = fcluster(linkage_matrix, max_d, criterion='distance')

            n_clusters = len(np.unique(clusters))

            self.cluster_results['hierarchical'] = ClusterResult(
                method='hierarchical',
                n_clusters=n_clusters,
                labels=clusters - 1  # 转换为从0开始的标签
            )

            results = {
                'n_clusters': n_clusters,
                'cluster_labels': (clusters - 1).tolist(),
                'linkage_matrix': linkage_matrix.tolist(),
                'distance_threshold': max_d
            }

            return results

        except Exception as e:
            self.logger.warning(f"层次聚类失败: {e}")
            return {'error': str(e)}

    def _perform_dbscan_clustering(self, data: np.ndarray, index: pd.Index) -> Dict[str, Any]:
        """执行DBSCAN聚类"""
        try:
            # 使用不同的eps参数
            eps_values = np.arange(0.3, 2.0, 0.1)
            best_eps = 0.5
            best_score = -1

            for eps in eps_values:
                dbscan = DBSCAN(eps=eps, min_samples=5)
                labels = dbscan.fit_predict(data)

                if len(np.unique(labels)) > 1:  # 至少有两个聚类
                    # 排除噪声点计算轮廓系数
                    mask = labels != -1
                    if np.sum(mask) > 10:
                        from sklearn.metrics import silhouette_score
                        score = silhouette_score(data[mask], labels[mask])
                        if score > best_score:
                            best_score = score
                            best_eps = eps

            # 使用最优参数进行最终聚类
            final_dbscan = DBSCAN(eps=best_eps, min_samples=5)
            final_labels = final_dbscan.fit_predict(data)

            n_clusters = len(np.unique(final_labels[final_labels != -1]))
            n_noise = np.sum(final_labels == -1)

            self.cluster_results['dbscan'] = ClusterResult(
                method='dbscan',
                n_clusters=n_clusters,
                labels=final_labels,
                silhouette_score=best_score if best_score > -1 else None
            )

            results = {
                'n_clusters': n_clusters,
                'n_noise_points': n_noise,
                'cluster_labels': final_labels.tolist(),
                'eps': best_eps,
                'silhouette_score': best_score if best_score > -1 else None
            }

            return results

        except Exception as e:
            self.logger.warning(f"DBSCAN聚类失败: {e}")
            return {'error': str(e)}

    def _find_optimal_clusters(self, data: np.ndarray) -> Dict[str, Any]:
        """寻找最优聚类数"""
        max_clusters = min(10, len(data) // 5)

        # 肘部法则
        inertias = []
        k_range = range(1, max_clusters + 1)

        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(data)
            inertias.append(kmeans.inertia_)

        # 计算肘部点
        elbow_k = self._find_elbow_point(k_range, inertias)

        # 轮廓系数法
        silhouette_scores = []
        for k in range(2, max_clusters + 1):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(data)
            from sklearn.metrics import silhouette_score
            score = silhouette_score(data, labels)
            silhouette_scores.append(score)

        optimal_k_silhouette = np.argmax(silhouette_scores) + 2

        return {
            'elbow_method': {
                'k_range': list(k_range),
                'inertias': inertias,
                'optimal_k': elbow_k
            },
            'silhouette_method': {
                'k_range': list(range(2, max_clusters + 1)),
                'scores': silhouette_scores,
                'optimal_k': optimal_k_silhouette
            },
            'recommended_k': optimal_k_silhouette
        }

    def _find_elbow_point(self, k_range: range, inertias: List[float]) -> int:
        """寻找肘部点"""
        if len(inertias) < 3:
            return k_range[0]

        # 计算每点到直线的距离
        x1, y1 = k_range[0], inertias[0]
        x2, y2 = k_range[-1], inertias[-1]

        distances = []
        for i, (x0, y0) in enumerate(zip(k_range, inertias)):
            # 点到直线的距离公式
            distance = abs((y2 - y1) * x0 - (x2 - x1) * y0 + x2 * y1 - y2 * x1) / np.sqrt((y2 - y1)**2 + (x2 - x1)**2)
            distances.append(distance)

        # 返回距离最大的点
        elbow_idx = np.argmax(distances)
        return k_range[elbow_idx]

    def _pca_analysis(self, df: pd.DataFrame) -> Dict[str, Any]:
        """主成分分析"""
        numeric_df = df.select_dtypes(include=[np.number])

        if numeric_df.empty or len(numeric_df.columns) < 2:
            return {'message': 'Insufficient numeric columns for PCA'}

        # 数据预处理
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(numeric_df.fillna(numeric_df.mean()))

        # 执行PCA
        pca = PCA()
        pca_data = pca.fit_transform(scaled_data)

        # 计算累积方差解释比
        cumulative_variance_ratio = np.cumsum(pca.explained_variance_ratio_)

        # 确定保留的主成分数量（解释90%的方差）
        n_components_90 = np.argmax(cumulative_variance_ratio >= 0.9) + 1

        # 重新执行PCA，保留指定数量的主成分
        pca_final = PCA(n_components=n_components_90)
        pca_data_final = pca_final.fit_transform(scaled_data)

        # 计算载荷矩阵
        loadings = pca_final.components_.T * np.sqrt(pca_final.explained_variance_)

        self.pca_results = {
            'pca_data': pca_data_final,
            'explained_variance_ratio': pca_final.explained_variance_ratio_,
            'loadings': loadings
        }

        results = {
            'n_components': len(pca.explained_variance_ratio_),
            'explained_variance_ratio': pca.explained_variance_ratio_.tolist(),
            'cumulative_variance_ratio': cumulative_variance_ratio.tolist(),
            'n_components_90_percent': n_components_90,
            'principal_components': pca_data_final.tolist(),
            'loadings_matrix': loadings.tolist(),
            'feature_importance': {
                feature: importance.tolist()
                for feature, importance in zip(numeric_df.columns, loadings)
            }
        }

        # 添加PCA洞察
        if n_components_90 < len(numeric_df.columns) * 0.7:
            insight = StatisticalInsight(
                insight_type="dimensionality",
                title="数据存在降维潜力",
                description=f"使用 {n_components_90} 个主成分可以解释90%的方差，原始维度为 {len(numeric_df.columns)}",
                significance=1 - (n_components_90 / len(numeric_df.columns)),
                evidence={'n_components_90': n_components_90, 'original_dims': len(numeric_df.columns)},
                recommendations=["可以使用主成分分析进行降维", "减少数据复杂度", "提高计算效率"]
            )
            self.insights.append(insight)

        return results

    def _statistical_tests(self, df: pd.DataFrame) -> Dict[str, Any]:
        """统计检验"""
        results = {}

        # 针对大学排名数据的特定检验
        if 'university_type' in df.columns and 'total_score' in df.columns:
            results['anova_university_type'] = self._perform_anova_test(
                df, 'total_score', 'university_type'
            )

        if all(col in df.columns for col in ['is_985', 'total_score']):
            results['ttest_985_status'] = self._perform_ttest(
                df, 'total_score', 'is_985'
            )

        if all(col in df.columns for col in ['is_211', 'total_score']):
            results['ttest_211_status'] = self._perform_ttest(
                df, 'total_score', 'is_211'
            )

        # 区域差异检验
        if all(col in df.columns for col in ['province', 'total_score']):
            # 创建地区分类
            df_test = df.copy()
            eastern_provinces = ['北京', '上海', '江苏', '浙江', '广东', '福建', '山东']
            df_test['region'] = df_test['province'].apply(
                lambda x: 'Eastern' if x in eastern_provinces else 'Other'
            )
            results['ttest_regional_difference'] = self._perform_ttest(
                df_test, 'total_score', 'region'
            )

        return results

    def _perform_anova_test(self, df: pd.DataFrame, dependent_var: str, independent_var: str) -> Dict[str, Any]:
        """执行方差分析"""
        try:
            groups = [group[dependent_var].dropna() for name, group in df.groupby(independent_var)]
            groups = [group for group in groups if len(group) > 0]

            if len(groups) < 2:
                return {'error': 'Insufficient groups for ANOVA'}

            f_stat, p_value = stats.f_oneway(*groups)

            result = {
                'test_type': 'ANOVA',
                'dependent_variable': dependent_var,
                'independent_variable': independent_var,
                'f_statistic': float(f_stat),
                'p_value': float(p_value),
                'significant': p_value < 0.05,
                'groups_info': {
                    name: {
                        'count': len(group[dependent_var].dropna()),
                        'mean': float(group[dependent_var].mean()),
                        'std': float(group[dependent_var].std())
                    }
                    for name, group in df.groupby(independent_var)
                }
            }

            # 添加洞察
            if p_value < 0.05:
                insight = StatisticalInsight(
                    insight_type="statistical_test",
                    title=f"{independent_var} 对 {dependent_var} 有显著影响",
                    description=f"ANOVA检验 F值: {f_stat:.3f}, p值: {p_value:.4f}",
                    significance=1 - p_value,
                    evidence={'f_stat': f_stat, 'p_value': p_value, 'test': 'ANOVA'},
                    recommendations=["进行事后多重比较", "分析组间差异的实际意义", "考虑协变量的影响"]
                )
                self.insights.append(insight)

            return result

        except Exception as e:
            return {'error': str(e)}

    def _perform_ttest(self, df: pd.DataFrame, dependent_var: str, independent_var: str) -> Dict[str, Any]:
        """执行t检验"""
        try:
            groups = df.groupby(independent_var)[dependent_var]
            group_names = list(groups.groups.keys())

            if len(group_names) != 2:
                return {'error': 'T-test requires exactly 2 groups'}

            group1 = groups.get_group(group_names[0]).dropna()
            group2 = groups.get_group(group_names[1]).dropna()

            if len(group1) == 0 or len(group2) == 0:
                return {'error': 'One or both groups are empty'}

            # 执行独立样本t检验
            t_stat, p_value = stats.ttest_ind(group1, group2)

            # 计算效应大小（Cohen's d）
            pooled_std = np.sqrt(((len(group1) - 1) * group1.var() + (len(group2) - 1) * group2.var()) /
                               (len(group1) + len(group2) - 2))
            cohens_d = (group1.mean() - group2.mean()) / pooled_std

            result = {
                'test_type': 'Independent T-test',
                'dependent_variable': dependent_var,
                'independent_variable': independent_var,
                't_statistic': float(t_stat),
                'p_value': float(p_value),
                'cohens_d': float(cohens_d),
                'significant': p_value < 0.05,
                'group1': {
                    'name': group_names[0],
                    'count': len(group1),
                    'mean': float(group1.mean()),
                    'std': float(group1.std())
                },
                'group2': {
                    'name': group_names[1],
                    'count': len(group2),
                    'mean': float(group2.mean()),
                    'std': float(group2.std())
                }
            }

            # 添加洞察
            if p_value < 0.05:
                insight = StatisticalInsight(
                    insight_type="statistical_test",
                    title=f"{group_names[0]} 和 {group_names[1]} 在 {dependent_var} 上存在显著差异",
                    description=f"t检验 t值: {t_stat:.3f}, p值: {p_value:.4f}, 效应大小: {cohens_d:.3f}",
                    significance=1 - p_value,
                    evidence={'t_stat': t_stat, 'p_value': p_value, 'cohens_d': cohens_d, 'test': 't-test'},
                    recommendations=["分析差异的实际意义", "考虑混杂变量的影响", "验证结果的稳健性"]
                )
                self.insights.append(insight)

            return result

        except Exception as e:
            return {'error': str(e)}

    def _detect_outliers(self, data: pd.Series) -> Dict[str, Any]:
        """检测异常值"""
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = data[(data < lower_bound) | (data > upper_bound)]

        return {
            'count': len(outliers),
            'percentage': len(outliers) / len(data) * 100,
            'values': outliers.tolist(),
            'bounds': {
                'lower': float(lower_bound),
                'upper': float(upper_bound)
            }
        }

    def _discover_insights(self, df: pd.DataFrame, analysis_results: Dict[str, Any]) -> List[Dict[str, Any]]:
        """自动洞察发现"""
        # 将已有的洞察转换为字典格式
        insights_dict = []
        for insight in self.insights:
            insights_dict.append({
                'type': insight.insight_type,
                'title': insight.title,
                'description': insight.description,
                'significance': insight.significance,
                'evidence': insight.evidence,
                'recommendations': insight.recommendations
            })

        # 添加额外的自动洞察

        # 数据规模洞察
        if len(df) > 500:
            insights_dict.append({
                'type': 'data_scale',
                'title': '大规模数据集',
                'description': f'数据集包含 {len(df)} 条记录，适合进行深入的统计分析',
                'significance': 0.8,
                'evidence': {'record_count': len(df)},
                'recommendations': ['可以进行复杂的统计建模', '考虑使用机器学习方法', '进行子群分析']
            })

        # 聚类质量洞察
        if 'kmeans' in self.cluster_results:
            kmeans_result = self.cluster_results['kmeans']
            if kmeans_result.silhouette_score and kmeans_result.silhouette_score > 0.5:
                insights_dict.append({
                    'type': 'clustering',
                    'title': '发现明显的数据聚类结构',
                    'description': f'K-means聚类发现 {kmeans_result.n_clusters} 个聚类，轮廓系数为 {kmeans_result.silhouette_score:.3f}',
                    'significance': kmeans_result.silhouette_score,
                    'evidence': {'n_clusters': kmeans_result.n_clusters, 'silhouette_score': kmeans_result.silhouette_score},
                    'recommendations': ['基于聚类结果进行分组分析', '探索聚类特征', '用于市场细分或政策制定']
                })

        # 主成分分析洞察
        if self.pca_results:
            first_pc_variance = self.pca_results['explained_variance_ratio'][0]
            if first_pc_variance > 0.4:
                insights_dict.append({
                    'type': 'pca',
                    'title': '第一主成分解释大部分方差',
                    'description': f'第一主成分解释了 {first_pc_variance:.1%} 的方差，表明数据存在主要的变异方向',
                    'significance': first_pc_variance,
                    'evidence': {'first_pc_variance': first_pc_variance},
                    'recommendations': ['分析第一主成分的构成', '考虑综合指标的构建', '简化分析维度']
                })

        return insights_dict

    def _generate_analysis_summary(self, df: pd.DataFrame, results: Dict[str, Any]) -> Dict[str, Any]:
        """生成分析摘要"""
        summary = {
            'dataset_overview': {
                'total_records': len(df),
                'total_variables': len(df.columns),
                'numeric_variables': len(df.select_dtypes(include=[np.number]).columns),
                'categorical_variables': len(df.select_dtypes(include=['object', 'category']).columns),
                'missing_values_total': df.isnull().sum().sum(),
                'missing_percentage': (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
            },
            'key_findings': {
                'total_insights': len(self.insights),
                'significant_correlations': len([
                    corr for corr in results.get('correlation_analysis', {}).get('strong_correlations', [])
                    if abs(corr['pearson_correlation']) > 0.7
                ]),
                'clustering_feasible': 'kmeans' in self.cluster_results,
                'dimensionality_reduction_beneficial': self.pca_results is not None and len(self.pca_results.get('explained_variance_ratio', [])) > 2
            },
            'recommendations': [
                '基于探索性分析结果进行假设生成',
                '选择合适的统计方法进行进一步分析',
                '考虑数据的分布特征选择合适的模型',
                '利用聚类结果进行分组分析',
                '使用主成分分析结果进行降维'
            ]
        }

        return summary

    def _save_analysis_results(self, results: Dict[str, Any]):
        """保存分析结果"""
        try:
            # 保存JSON格式结果
            json_path = self.output_dir / "exploratory_analysis_results.json"
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2, default=str)

            self.logger.info(f"探索性分析结果已保存到: {self.output_dir}")

        except Exception as e:
            self.logger.error(f"保存分析结果失败: {e}")