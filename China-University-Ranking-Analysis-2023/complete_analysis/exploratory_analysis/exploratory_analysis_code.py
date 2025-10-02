# -*- coding: utf-8 -*-
"""
2023软科排名数据探索性分析脚本
全面的统计分析和模式发现

作者：Claude Data Analysis Assistant
日期：2024年
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from scipy import stats
from scipy.stats import pearsonr, spearmanr, kendalltau
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
import json
from datetime import datetime

# 设置中文字体和警告
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

class SoftRankingAnalyzer:
    """2023软科排名数据分析器"""

    def __init__(self, data_path):
        """初始化分析器"""
        self.data_path = data_path
        self.data = None
        self.numeric_cols = None
        self.categorical_cols = None
        self.results = {}

    def load_and_clean_data(self):
        """加载和清洗数据"""
        print("正在加载数据...")

        # 读取数据
        self.data = pd.read_csv(self.data_path, encoding='utf-8')

        # 数据基本信息
        print(f"数据集形状: {self.data.shape}")
        print(f"列名: {list(self.data.columns)}")

        # 处理缺失值（某些学校部分指标缺失）
        # 统计缺失值
        missing_data = self.data.isnull().sum()
        print("\n缺失值统计:")
        print(missing_data[missing_data > 0])

        # 确定数值型和分类型变量
        self.numeric_cols = ['排名', '总分', '办学层次', '人才培养', '办学资源', '国际竞争',
                           '学科水平', '师资力量', '服务社会', '科学研究', '重大项目', '高端人才']

        self.categorical_cols = ['学校名称', '省市', '学校类型', '是否双一流', '是否985', '是否211']

        # 清理数据：将空字符串替换为NaN
        for col in self.numeric_cols:
            if col in self.data.columns:
                self.data[col] = pd.to_numeric(self.data[col], errors='coerce')

        print("\n数据清洗完成!")
        return self.data

    def basic_statistics(self):
        """基础统计分析"""
        print("\n" + "="*50)
        print("基础统计分析")
        print("="*50)

        # 基本描述性统计
        basic_stats = self.data[self.numeric_cols].describe()
        print("\n数值变量描述性统计:")
        print(basic_stats)

        # 分类变量统计
        print("\n分类变量统计:")
        for col in self.categorical_cols:
            if col != '学校名称':  # 排除学校名称（每个都是唯一的）
                print(f"\n{col}分布:")
                print(self.data[col].value_counts())

        # 保存结果
        self.results['basic_stats'] = basic_stats.to_dict()
        self.results['categorical_stats'] = {}
        for col in self.categorical_cols:
            if col != '学校名称':
                self.results['categorical_stats'][col] = self.data[col].value_counts().to_dict()

        return basic_stats

    def distribution_analysis(self):
        """分布形状分析"""
        print("\n" + "="*50)
        print("分布形状分析")
        print("="*50)

        distribution_stats = {}

        for col in self.numeric_cols:
            if col in self.data.columns and not self.data[col].isnull().all():
                data_clean = self.data[col].dropna()

                # 基本统计
                mean_val = data_clean.mean()
                median_val = data_clean.median()
                std_val = data_clean.std()
                skew_val = data_clean.skew()
                kurt_val = data_clean.kurtosis()

                # 正态性检验
                _, p_value = stats.shapiro(data_clean) if len(data_clean) <= 5000 else stats.jarque_bera(data_clean)

                distribution_stats[col] = {
                    'mean': mean_val,
                    'median': median_val,
                    'std': std_val,
                    'skewness': skew_val,
                    'kurtosis': kurt_val,
                    'normality_p_value': p_value,
                    'is_normal': p_value > 0.05
                }

                print(f"\n{col}:")
                print(f"  均值: {mean_val:.2f}")
                print(f"  中位数: {median_val:.2f}")
                print(f"  标准差: {std_val:.2f}")
                print(f"  偏度: {skew_val:.2f}")
                print(f"  峰度: {kurt_val:.2f}")
                print(f"  正态性检验p值: {p_value:.4f}")
                print(f"  是否正态分布: {'是' if p_value > 0.05 else '否'}")

        self.results['distribution_stats'] = distribution_stats
        return distribution_stats

    def correlation_analysis(self):
        """相关性分析"""
        print("\n" + "="*50)
        print("相关性分析")
        print("="*50)

        # 获取数值型数据
        numeric_data = self.data[self.numeric_cols].select_dtypes(include=[np.number])

        # Pearson相关系数
        pearson_corr = numeric_data.corr(method='pearson')
        print("\nPearson相关系数矩阵:")
        print(pearson_corr.round(3))

        # Spearman相关系数
        spearman_corr = numeric_data.corr(method='spearman')
        print("\nSpearman相关系数矩阵:")
        print(spearman_corr.round(3))

        # 找出高相关性变量对
        high_corr_pairs = []
        for i in range(len(pearson_corr.columns)):
            for j in range(i+1, len(pearson_corr.columns)):
                corr_val = pearson_corr.iloc[i, j]
                if abs(corr_val) > 0.7:  # 相关系数绝对值大于0.7
                    high_corr_pairs.append({
                        'var1': pearson_corr.columns[i],
                        'var2': pearson_corr.columns[j],
                        'correlation': corr_val
                    })

        print(f"\n高相关性变量对 (|r| > 0.7):")
        for pair in high_corr_pairs:
            print(f"  {pair['var1']} - {pair['var2']}: {pair['correlation']:.3f}")

        # 保存结果
        self.results['pearson_correlation'] = pearson_corr.to_dict()
        self.results['spearman_correlation'] = spearman_corr.to_dict()
        self.results['high_correlation_pairs'] = high_corr_pairs

        return pearson_corr, spearman_corr

    def outlier_detection(self):
        """异常值检测"""
        print("\n" + "="*50)
        print("异常值检测")
        print("="*50)

        outlier_results = {}

        for col in self.numeric_cols:
            if col in self.data.columns and not self.data[col].isnull().all():
                data_clean = self.data[col].dropna()

                # IQR方法
                Q1 = data_clean.quantile(0.25)
                Q3 = data_clean.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR

                iqr_outliers = data_clean[(data_clean < lower_bound) | (data_clean > upper_bound)]

                # Z-score方法
                z_scores = np.abs(stats.zscore(data_clean))
                z_outliers = data_clean[z_scores > 3]

                outlier_results[col] = {
                    'iqr_outliers_count': len(iqr_outliers),
                    'iqr_outliers_percentage': len(iqr_outliers) / len(data_clean) * 100,
                    'z_outliers_count': len(z_outliers),
                    'z_outliers_percentage': len(z_outliers) / len(data_clean) * 100,
                    'iqr_bounds': [lower_bound, upper_bound]
                }

                print(f"\n{col}:")
                print(f"  IQR方法异常值: {len(iqr_outliers)}个 ({len(iqr_outliers)/len(data_clean)*100:.1f}%)")
                print(f"  Z-score方法异常值: {len(z_outliers)}个 ({len(z_outliers)/len(data_clean)*100:.1f}%)")

        # 多变量异常值检测（Isolation Forest）
        numeric_data = self.data[self.numeric_cols].select_dtypes(include=[np.number]).dropna()

        if len(numeric_data) > 0:
            iso_forest = IsolationForest(contamination=0.1, random_state=42)
            outlier_labels = iso_forest.fit_predict(numeric_data)
            outlier_count = np.sum(outlier_labels == -1)

            print(f"\n多变量异常值检测 (Isolation Forest):")
            print(f"  检测到 {outlier_count} 个异常值 ({outlier_count/len(numeric_data)*100:.1f}%)")

            outlier_results['multivariate_outliers'] = {
                'count': int(outlier_count),
                'percentage': float(outlier_count/len(numeric_data)*100)
            }

        self.results['outlier_analysis'] = outlier_results
        return outlier_results

    def clustering_analysis(self):
        """聚类分析"""
        print("\n" + "="*50)
        print("聚类分析")
        print("="*50)

        # 准备数据
        numeric_data = self.data[self.numeric_cols].select_dtypes(include=[np.number])

        # 移除排名列（因为它是结果变量）
        feature_cols = [col for col in numeric_data.columns if col != '排名']
        X = numeric_data[feature_cols].dropna()

        if len(X) == 0:
            print("没有足够的数据进行聚类分析")
            return None

        # 标准化数据
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # K-means聚类
        inertias = []
        K_range = range(2, min(11, len(X)//10 + 2))

        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X_scaled)
            inertias.append(kmeans.inertia_)

        # 选择最佳K值（肘部法则）
        best_k = 3  # 默认值
        if len(inertias) >= 2:
            # 简单的肘部检测
            diffs = np.diff(inertias)
            if len(diffs) >= 2:
                second_diffs = np.diff(diffs)
                if len(second_diffs) > 0:
                    best_k = np.argmax(second_diffs) + 2

        # 使用最佳K值进行聚类
        kmeans_best = KMeans(n_clusters=best_k, random_state=42, n_init=10)
        cluster_labels = kmeans_best.fit_predict(X_scaled)

        print(f"K-means聚类分析 (K={best_k}):")
        print(f"轮廓系数: {clustering_silhouette:.3f}")

        # 聚类结果统计
        cluster_stats = {}
        for i in range(best_k):
            cluster_mask = cluster_labels == i
            cluster_data = X[cluster_mask]
            cluster_stats[f'cluster_{i}'] = {
                'size': int(np.sum(cluster_mask)),
                'percentage': float(np.sum(cluster_mask) / len(X) * 100),
                'mean_total_score': float(self.data.loc[X.index[cluster_mask], '总分'].mean()) if '总分' in self.data.columns else None
            }
            print(f"  聚类 {i}: {np.sum(cluster_mask)} 所学校 ({np.sum(cluster_mask)/len(X)*100:.1f}%)")

        self.results['clustering'] = {
            'best_k': int(best_k),
            'silhouette_score': float(clustering_silhouette),
            'cluster_stats': cluster_stats
        }

        return cluster_labels, best_k

    def pca_analysis(self):
        """主成分分析"""
        print("\n" + "="*50)
        print("主成分分析 (PCA)")
        print("="*50)

        # 准备数据
        numeric_data = self.data[self.numeric_cols].select_dtypes(include=[np.number])
        feature_cols = [col for col in numeric_data.columns if col != '排名']
        X = numeric_data[feature_cols].dropna()

        if len(X) == 0:
            print("没有足够的数据进行PCA分析")
            return None

        # 标准化数据
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # PCA分析
        pca = PCA()
        X_pca = pca.fit_transform(X_scaled)

        # 计算累积方差解释比
        cumulative_variance_ratio = np.cumsum(pca.explained_variance_ratio_)

        # 找到解释80%方差的主成分数量
        n_components_80 = np.argmax(cumulative_variance_ratio >= 0.8) + 1

        print(f"前{n_components_80}个主成分解释了80%的方差")
        print("\n主成分方差解释比:")
        for i, ratio in enumerate(pca.explained_variance_ratio_[:5]):  # 显示前5个
            print(f"  PC{i+1}: {ratio:.3f} ({ratio*100:.1f}%)")

        print(f"\n累积方差解释比:")
        for i, ratio in enumerate(cumulative_variance_ratio[:5]):  # 显示前5个
            print(f"  前{i+1}个主成分: {ratio:.3f} ({ratio*100:.1f}%)")

        # 主成分载荷矩阵
        loadings = pca.components_[:3]  # 前3个主成分
        feature_importance = {}

        for i, loading in enumerate(loadings):
            print(f"\n第{i+1}主成分载荷:")
            component_features = []
            for j, (feature, load) in enumerate(zip(feature_cols, loading)):
                print(f"  {feature}: {load:.3f}")
                component_features.append({'feature': feature, 'loading': float(load)})
            feature_importance[f'PC{i+1}'] = component_features

        self.results['pca'] = {
            'n_components_80_variance': int(n_components_80),
            'explained_variance_ratio': pca.explained_variance_ratio_.tolist(),
            'cumulative_variance_ratio': cumulative_variance_ratio.tolist(),
            'feature_importance': feature_importance
        }

        return pca, X_pca

    def geographic_analysis(self):
        """地理分布分析"""
        print("\n" + "="*50)
        print("地理分布分析")
        print("="*50)

        # 省市分布
        province_distribution = self.data['省市'].value_counts()
        print("省市分布前10名:")
        print(province_distribution.head(10))

        # 按省市统计不同类型学校
        province_type_analysis = {}

        for province in province_distribution.index[:10]:  # 分析前10个省市
            province_data = self.data[self.data['省市'] == province]

            province_type_analysis[province] = {
                'total_count': len(province_data),
                'school_types': province_data['学校类型'].value_counts().to_dict(),
                'double_first_class': len(province_data[province_data['是否双一流'] == '双一流']),
                '985_count': len(province_data[province_data['是否985'] == '985']),
                '211_count': len(province_data[province_data['是否211'] == '211']),
                'avg_total_score': province_data['总分'].mean() if '总分' in province_data.columns else None
            }

            print(f"\n{province}:")
            print(f"  学校总数: {len(province_data)}")
            print(f"  双一流: {len(province_data[province_data['是否双一流'] == '双一流'])}")
            print(f"  985高校: {len(province_data[province_data['是否985'] == '985'])}")
            print(f"  211高校: {len(province_data[province_data['是否211'] == '211'])}")
            if '总分' in province_data.columns:
                print(f"  平均总分: {province_data['总分'].mean():.1f}")

        self.results['geographic_analysis'] = {
            'province_distribution': province_distribution.to_dict(),
            'province_type_analysis': province_type_analysis
        }

        return province_distribution, province_type_analysis

    def university_type_analysis(self):
        """高校类型分析"""
        print("\n" + "="*50)
        print("高校类型分析")
        print("="*50)

        type_analysis = {}

        # 学校类型分析
        school_types = self.data['学校类型'].value_counts()
        print("学校类型分布:")
        print(school_types)

        # 双一流/985/211分析
        categories = ['是否双一流', '是否985', '是否211']

        for category in categories:
            if category in self.data.columns:
                category_distribution = self.data[category].value_counts()
                print(f"\n{category}分布:")
                print(category_distribution)

                # 比较不同类别的表现
                if '总分' in self.data.columns:
                    category_performance = {}
                    for cat_value in category_distribution.index:
                        if pd.notna(cat_value) and cat_value != '':
                            cat_data = self.data[self.data[category] == cat_value]
                            category_performance[cat_value] = {
                                'count': len(cat_data),
                                'avg_total_score': cat_data['总分'].mean(),
                                'median_total_score': cat_data['总分'].median(),
                                'std_total_score': cat_data['总分'].std()
                            }

                    print(f"\n{category}表现对比:")
                    for cat_value, stats in category_performance.items():
                        print(f"  {cat_value}: 平均分{stats['avg_total_score']:.1f}, "
                              f"中位数{stats['median_total_score']:.1f}, "
                              f"标准差{stats['std_total_score']:.1f}")

                    type_analysis[category] = category_performance

        # 交叉分析
        if all(col in self.data.columns for col in ['是否985', '是否211', '是否双一流']):
            cross_analysis = pd.crosstab([self.data['是否985'], self.data['是否211']],
                                       self.data['是否双一流'], margins=True)
            print("\n985/211/双一流交叉分析:")
            print(cross_analysis)

            type_analysis['cross_analysis'] = cross_analysis.to_dict()

        self.results['university_type_analysis'] = type_analysis
        return type_analysis

    def save_results(self, output_dir):
        """保存分析结果"""
        print("\n" + "="*50)
        print("保存分析结果")
        print("="*50)

        # 保存统计摘要到CSV
        if 'basic_stats' in self.results:
            basic_stats_df = pd.DataFrame(self.results['basic_stats'])
            basic_stats_df.to_csv(f"{output_dir}/statistical_summary.csv", encoding='utf-8-sig')
            print("✓ 统计摘要已保存到 statistical_summary.csv")

        # 保存相关性分析到JSON
        correlation_results = {
            'pearson_correlation': self.results.get('pearson_correlation', {}),
            'spearman_correlation': self.results.get('spearman_correlation', {}),
            'high_correlation_pairs': self.results.get('high_correlation_pairs', [])
        }

        with open(f"{output_dir}/correlation_analysis.json", 'w', encoding='utf-8') as f:
            json.dump(correlation_results, f, ensure_ascii=False, indent=2)
        print("✓ 相关性分析已保存到 correlation_analysis.json")

        # 生成模式分析报告
        self.generate_pattern_report(output_dir)

        # 生成关键洞察报告
        self.generate_insights_report(output_dir)

        print("\n所有分析结果已保存完成!")

    def generate_pattern_report(self, output_dir):
        """生成模式分析报告"""
        report = f"""# 2023软科排名数据模式分析报告

## 数据概览
- 数据集包含 {self.data.shape[0]} 所高校的排名数据
- 共有 {self.data.shape[1]} 个评估指标
- 数据完整性: {((self.data.notna().sum().sum()) / (self.data.shape[0] * self.data.shape[1]) * 100):.1f}%

## 分布特征分析
"""

        if 'distribution_stats' in self.results:
            report += "\n### 主要指标分布特征\n"
            for col, stats in self.results['distribution_stats'].items():
                if col in ['总分', '办学层次', '人才培养', '科学研究']:
                    report += f"\n**{col}**:\n"
                    report += f"- 均值: {stats['mean']:.2f}\n"
                    report += f"- 中位数: {stats['median']:.2f}\n"
                    report += f"- 偏度: {stats['skewness']:.3f} ({'右偏' if stats['skewness'] > 0 else '左偏' if stats['skewness'] < 0 else '对称'})\n"
                    report += f"- 正态性: {'符合' if stats['is_normal'] else '不符合'}正态分布\n"

        if 'high_correlation_pairs' in self.results:
            report += "\n## 相关性模式\n"
            report += "\n### 高度相关的指标对\n"
            for pair in self.results['high_correlation_pairs']:
                report += f"- {pair['var1']} ↔ {pair['var2']}: {pair['correlation']:.3f}\n"

        if 'clustering' in self.results:
            report += f"\n## 聚类模式\n"
            report += f"- 最佳聚类数: {self.results['clustering']['best_k']}\n"
            report += f"- 聚类质量评分: {self.results['clustering']['silhouette_score']:.3f}\n"
            report += "\n### 各聚类特征\n"
            for cluster_id, stats in self.results['clustering']['cluster_stats'].items():
                report += f"- {cluster_id}: {stats['size']}所高校 ({stats['percentage']:.1f}%)\n"

        if 'geographic_analysis' in self.results:
            report += "\n## 地理分布模式\n"
            report += "\n### 教育资源集中度\n"
            top_provinces = list(self.results['geographic_analysis']['province_distribution'].keys())[:5]
            for i, province in enumerate(top_provinces):
                count = self.results['geographic_analysis']['province_distribution'][province]
                report += f"{i+1}. {province}: {count}所高校\n"

        report += f"\n---\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"

        with open(f"{output_dir}/pattern_analysis.md", 'w', encoding='utf-8') as f:
            f.write(report)

        print("✓ 模式分析报告已保存到 pattern_analysis.md")

    def generate_insights_report(self, output_dir):
        """生成关键洞察报告"""
        insights = """# 2023软科排名关键洞察报告

## 核心发现

### 1. 排名竞争格局
"""

        # 顶尖高校分析
        if '总分' in self.data.columns:
            top_10 = self.data.nlargest(10, '总分')
            insights += f"""
**顶尖高校特征**:
- 清华大学以{top_10.iloc[0]['总分']:.1f}分领跑
- 前10名中有{len(top_10[top_10['是否985'] == '985'])}所985高校
- 前10名中{len(top_10[top_10['省市'] == '北京'])}所来自北京
"""

        # 地区差异分析
        if 'geographic_analysis' in self.results:
            insights += """
### 2. 地区教育资源分布

**资源集中现象**:
"""
            province_analysis = self.results['geographic_analysis']['province_type_analysis']
            for province, data in list(province_analysis.items())[:3]:
                insights += f"- {province}: {data['total_count']}所高校，其中985高校{data['985_count']}所，211高校{data['211_count']}所\n"

        # 学科优势分析
        if 'pearson_correlation' in self.results:
            insights += """
### 3. 关键竞争维度

**核心指标影响力**:
"""
            # 分析与总分相关性最高的指标
            total_score_corr = {}
            if '总分' in self.results['pearson_correlation']:
                for indicator, corr in self.results['pearson_correlation']['总分'].items():
                    if indicator != '总分' and not pd.isna(corr):
                        total_score_corr[indicator] = abs(corr)

                sorted_indicators = sorted(total_score_corr.items(), key=lambda x: x[1], reverse=True)
                for indicator, corr in sorted_indicators[:5]:
                    insights += f"- {indicator}: 与总分相关性 {corr:.3f}\n"

        # 类型差异分析
        if 'university_type_analysis' in self.results:
            insights += """
### 4. 高校类型竞争优势

**不同类型高校表现**:
"""
            if '是否985' in self.results['university_type_analysis']:
                type_985 = self.results['university_type_analysis']['是否985']
                if '985' in type_985 and '' in type_985:
                    diff = type_985['985']['avg_total_score'] - type_985['']['avg_total_score']
                    insights += f"- 985高校平均分比非985高校高 {diff:.1f} 分\n"

        # 异常值洞察
        if 'outlier_analysis' in self.results:
            insights += """
### 5. 特殊表现分析

**异常值识别**:
"""
            outlier_data = self.results['outlier_analysis']
            for indicator, stats in outlier_data.items():
                if isinstance(stats, dict) and 'iqr_outliers_percentage' in stats:
                    if stats['iqr_outliers_percentage'] > 10:  # 异常值比例超过10%
                        insights += f"- {indicator}: {stats['iqr_outliers_percentage']:.1f}%的学校存在异常值\n"

        insights += """
## 战略建议

### 对政策制定者
1. **均衡发展**: 加强中西部地区高等教育资源投入
2. **特色发展**: 鼓励不同类型高校发挥各自优势
3. **协同创新**: 促进高校间协作与资源共享

### 对高校管理者
1. **重点突破**: 聚焦核心指标，实现重点领域突破
2. **差异化发展**: 根据学校类型和地域特色制定发展策略
3. **持续改进**: 建立数据驱动的质量改进机制

### 对研究机构
1. **深度分析**: 开展更深入的因果关系研究
2. **动态监测**: 建立长期跟踪分析机制
3. **国际比较**: 与国际知名排名体系对比分析
"""

        insights += f"\n---\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"

        with open(f"{output_dir}/key_insights.md", 'w', encoding='utf-8') as f:
            f.write(insights)

        print("✓ 关键洞察报告已保存到 key_insights.md")

    def run_complete_analysis(self):
        """运行完整分析"""
        print("开始2023软科排名数据探索性分析...")
        print("="*60)

        # 1. 加载和清洗数据
        self.load_and_clean_data()

        # 2. 基础统计分析
        self.basic_statistics()

        # 3. 分布分析
        self.distribution_analysis()

        # 4. 相关性分析
        self.correlation_analysis()

        # 5. 异常值检测
        self.outlier_detection()

        # 6. 聚类分析
        try:
            from sklearn.metrics import silhouette_score
            # 重新实现聚类分析以包含轮廓系数
            numeric_data = self.data[self.numeric_cols].select_dtypes(include=[np.number])
            feature_cols = [col for col in numeric_data.columns if col != '排名']
            X = numeric_data[feature_cols].dropna()

            if len(X) > 0:
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)

                best_k = 3
                kmeans_best = KMeans(n_clusters=best_k, random_state=42, n_init=10)
                cluster_labels = kmeans_best.fit_predict(X_scaled)

                # 计算轮廓系数
                clustering_silhouette = silhouette_score(X_scaled, cluster_labels)

                print(f"K-means聚类分析 (K={best_k}):")
                print(f"轮廓系数: {clustering_silhouette:.3f}")

                # 更新结果
                cluster_stats = {}
                for i in range(best_k):
                    cluster_mask = cluster_labels == i
                    cluster_data = X[cluster_mask]
                    cluster_stats[f'cluster_{i}'] = {
                        'size': int(np.sum(cluster_mask)),
                        'percentage': float(np.sum(cluster_mask) / len(X) * 100),
                        'mean_total_score': float(self.data.loc[X.index[cluster_mask], '总分'].mean()) if '总分' in self.data.columns else None
                    }
                    print(f"  聚类 {i}: {np.sum(cluster_mask)} 所学校 ({np.sum(cluster_mask)/len(X)*100:.1f}%)")

                self.results['clustering'] = {
                    'best_k': int(best_k),
                    'silhouette_score': float(clustering_silhouette),
                    'cluster_stats': cluster_stats
                }
        except ImportError:
            print("Scikit-learn未安装，跳过聚类分析")
        except Exception as e:
            print(f"聚类分析出错: {e}")

        # 7. PCA分析
        try:
            self.pca_analysis()
        except Exception as e:
            print(f"PCA分析出错: {e}")

        # 8. 地理分析
        self.geographic_analysis()

        # 9. 高校类型分析
        self.university_type_analysis()

        print("\n" + "="*60)
        print("探索性数据分析完成!")

        return self.results

def main():
    """主函数"""
    # 数据路径
    data_path = r"F:\项目\数分项目\2023软科排名分析\data_storage\data.csv"
    output_dir = r"F:\项目\数分项目\2023软科排名分析\complete_analysis\exploratory_analysis"

    # 创建分析器
    analyzer = SoftRankingAnalyzer(data_path)

    # 运行完整分析
    results = analyzer.run_complete_analysis()

    # 保存结果
    analyzer.save_results(output_dir)

    print(f"\n分析完成! 结果已保存到: {output_dir}")

    return analyzer, results

if __name__ == "__main__":
    analyzer, results = main()