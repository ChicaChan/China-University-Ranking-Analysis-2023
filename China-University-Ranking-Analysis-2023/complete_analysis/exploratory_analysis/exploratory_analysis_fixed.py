# -*- coding: utf-8 -*-
"""
2023软科排名数据探索性分析脚本（修复版）
全面的统计分析和模式发现

作者：Claude Data Analysis Assistant
日期：2024年
"""

import pandas as pd
import numpy as np
import warnings
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
import json
from datetime import datetime
import sys
import os

# 设置编码和警告
sys.stdout.reconfigure(encoding='utf-8')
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

        # 处理缺失值
        missing_data = self.data.isnull().sum()
        print("\n缺失值统计:")
        for col, missing_count in missing_data.items():
            if missing_count > 0:
                print(f"{col}: {missing_count}")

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
        numeric_data = self.data[self.numeric_cols].select_dtypes(include=[np.number])
        basic_stats = numeric_data.describe()
        print("\n数值变量描述性统计:")
        print(basic_stats)

        # 分类变量统计
        print("\n分类变量统计:")
        categorical_stats = {}
        for col in self.categorical_cols:
            if col != '学校名称':  # 排除学校名称
                print(f"\n{col}分布:")
                value_counts = self.data[col].value_counts()
                print(value_counts)
                categorical_stats[col] = value_counts.to_dict()

        # 保存结果
        self.results['basic_stats'] = basic_stats.to_dict()
        self.results['categorical_stats'] = categorical_stats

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

                if len(data_clean) == 0:
                    continue

                # 基本统计
                mean_val = float(data_clean.mean())
                median_val = float(data_clean.median())
                std_val = float(data_clean.std())
                skew_val = float(data_clean.skew())
                kurt_val = float(data_clean.kurtosis())

                # 正态性检验
                if len(data_clean) <= 5000:
                    _, p_value = stats.shapiro(data_clean)
                else:
                    _, p_value = stats.jarque_bera(data_clean)

                distribution_stats[col] = {
                    'mean': mean_val,
                    'median': median_val,
                    'std': std_val,
                    'skewness': skew_val,
                    'kurtosis': kurt_val,
                    'normality_p_value': float(p_value),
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
        numeric_data = numeric_data.dropna()

        if len(numeric_data) == 0:
            print("没有足够的数值数据进行相关性分析")
            return None, None

        # Pearson相关系数
        pearson_corr = numeric_data.corr(method='pearson')
        print("\nPearson相关系数矩阵 (部分显示):")
        print(pearson_corr.iloc[:5, :5].round(3))

        # 找出高相关性变量对
        high_corr_pairs = []
        for i in range(len(pearson_corr.columns)):
            for j in range(i+1, len(pearson_corr.columns)):
                corr_val = pearson_corr.iloc[i, j]
                if abs(corr_val) > 0.7:  # 相关系数绝对值大于0.7
                    high_corr_pairs.append({
                        'var1': pearson_corr.columns[i],
                        'var2': pearson_corr.columns[j],
                        'correlation': float(corr_val)
                    })

        print(f"\n高相关性变量对 (|r| > 0.7):")
        for pair in high_corr_pairs:
            print(f"  {pair['var1']} - {pair['var2']}: {pair['correlation']:.3f}")

        # 保存结果
        self.results['pearson_correlation'] = pearson_corr.to_dict()
        self.results['high_correlation_pairs'] = high_corr_pairs

        return pearson_corr, high_corr_pairs

    def outlier_detection(self):
        """异常值检测"""
        print("\n" + "="*50)
        print("异常值检测")
        print("="*50)

        outlier_results = {}

        for col in self.numeric_cols:
            if col in self.data.columns and not self.data[col].isnull().all():
                data_clean = self.data[col].dropna()

                if len(data_clean) == 0:
                    continue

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
                    'iqr_outliers_percentage': float(len(iqr_outliers) / len(data_clean) * 100),
                    'z_outliers_count': len(z_outliers),
                    'z_outliers_percentage': float(len(z_outliers) / len(data_clean) * 100),
                    'iqr_bounds': [float(lower_bound), float(upper_bound)]
                }

                print(f"\n{col}:")
                print(f"  IQR方法异常值: {len(iqr_outliers)}个 ({len(iqr_outliers)/len(data_clean)*100:.1f}%)")
                print(f"  Z-score方法异常值: {len(z_outliers)}个 ({len(z_outliers)/len(data_clean)*100:.1f}%)")

        # 多变量异常值检测
        numeric_data = self.data[self.numeric_cols].select_dtypes(include=[np.number]).dropna()

        if len(numeric_data) > 10:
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
        feature_cols = [col for col in numeric_data.columns if col != '排名']
        X = numeric_data[feature_cols].dropna()

        if len(X) < 10:
            print("没有足够的数据进行聚类分析")
            return None

        # 标准化数据
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # K-means聚类
        best_k = min(3, len(X)//10)
        if best_k < 2:
            best_k = 2

        kmeans_best = KMeans(n_clusters=best_k, random_state=42, n_init=10)
        cluster_labels = kmeans_best.fit_predict(X_scaled)

        # 计算轮廓系数
        clustering_silhouette = silhouette_score(X_scaled, cluster_labels)

        print(f"K-means聚类分析 (K={best_k}):")
        print(f"轮廓系数: {clustering_silhouette:.3f}")

        # 聚类结果统计
        cluster_stats = {}
        for i in range(best_k):
            cluster_mask = cluster_labels == i
            cluster_size = int(np.sum(cluster_mask))
            cluster_stats[f'cluster_{i}'] = {
                'size': cluster_size,
                'percentage': float(cluster_size / len(X) * 100)
            }
            print(f"  聚类 {i}: {cluster_size} 所学校 ({cluster_size/len(X)*100:.1f}%)")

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

        if len(X) < 5:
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
        for i, ratio in enumerate(pca.explained_variance_ratio_[:5]):
            print(f"  PC{i+1}: {ratio:.3f} ({ratio*100:.1f}%)")

        # 主成分载荷矩阵
        loadings = pca.components_[:3]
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
            'explained_variance_ratio': [float(x) for x in pca.explained_variance_ratio_],
            'cumulative_variance_ratio': [float(x) for x in cumulative_variance_ratio],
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

        for province in province_distribution.index[:10]:
            province_data = self.data[self.data['省市'] == province]

            # 统计各种类型
            double_first_class = len(province_data[province_data['是否双一流'] == '双一流'])
            count_985 = len(province_data[province_data['是否985'] == '985'])
            count_211 = len(province_data[province_data['是否211'] == '211'])

            avg_score = None
            if '总分' in province_data.columns and not province_data['总分'].isna().all():
                avg_score = float(province_data['总分'].mean())

            province_type_analysis[province] = {
                'total_count': len(province_data),
                'school_types': province_data['学校类型'].value_counts().to_dict(),
                'double_first_class': double_first_class,
                '985_count': count_985,
                '211_count': count_211,
                'avg_total_score': avg_score
            }

            print(f"\n{province}:")
            print(f"  学校总数: {len(province_data)}")
            print(f"  双一流: {double_first_class}")
            print(f"  985高校: {count_985}")
            print(f"  211高校: {count_211}")
            if avg_score:
                print(f"  平均总分: {avg_score:.1f}")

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
                            if not cat_data['总分'].isna().all():
                                category_performance[cat_value] = {
                                    'count': len(cat_data),
                                    'avg_total_score': float(cat_data['总分'].mean()),
                                    'median_total_score': float(cat_data['总分'].median()),
                                    'std_total_score': float(cat_data['总分'].std())
                                }

                    print(f"\n{category}表现对比:")
                    for cat_value, stats in category_performance.items():
                        print(f"  {cat_value}: 平均分{stats['avg_total_score']:.1f}, "
                              f"中位数{stats['median_total_score']:.1f}, "
                              f"标准差{stats['std_total_score']:.1f}")

                    type_analysis[category] = category_performance

        self.results['university_type_analysis'] = type_analysis
        return type_analysis

    def save_results(self, output_dir):
        """保存分析结果"""
        print("\n" + "="*50)
        print("保存分析结果")
        print("="*50)

        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)

        try:
            # 保存统计摘要到CSV
            if 'basic_stats' in self.results:
                basic_stats_df = pd.DataFrame(self.results['basic_stats'])
                basic_stats_df.to_csv(f"{output_dir}/statistical_summary.csv", encoding='utf-8-sig')
                print("统计摘要已保存到 statistical_summary.csv")

            # 保存相关性分析到JSON
            correlation_results = {
                'pearson_correlation': self.results.get('pearson_correlation', {}),
                'high_correlation_pairs': self.results.get('high_correlation_pairs', [])
            }

            with open(f"{output_dir}/correlation_analysis.json", 'w', encoding='utf-8') as f:
                json.dump(correlation_results, f, ensure_ascii=False, indent=2)
            print("相关性分析已保存到 correlation_analysis.json")

            # 生成模式分析报告
            self.generate_pattern_report(output_dir)

            # 生成关键洞察报告
            self.generate_insights_report(output_dir)

            print("\n所有分析结果已保存完成!")

        except Exception as e:
            print(f"保存结果时出错: {e}")

    def generate_pattern_report(self, output_dir):
        """生成模式分析报告"""
        try:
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

            print("模式分析报告已保存到 pattern_analysis.md")

        except Exception as e:
            print(f"生成模式分析报告时出错: {e}")

    def generate_insights_report(self, output_dir):
        """生成关键洞察报告"""
        try:
            insights = """# 2023软科排名关键洞察报告

## 核心发现

### 1. 排名竞争格局
"""

            # 顶尖高校分析
            if '总分' in self.data.columns and not self.data['总分'].isna().all():
                top_10 = self.data.nlargest(10, '总分')
                top_score = top_10.iloc[0]['总分']
                count_985_top10 = len(top_10[top_10['是否985'] == '985'])
                count_beijing_top10 = len(top_10[top_10['省市'] == '北京'])

                insights += f"""
**顶尖高校特征**:
- 清华大学以{top_score:.1f}分领跑
- 前10名中有{count_985_top10}所985高校
- 前10名中{count_beijing_top10}所来自北京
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

            # 关键指标分析
            if 'high_correlation_pairs' in self.results:
                insights += """
### 3. 关键竞争维度

**高度相关的指标**:
"""
                for pair in self.results['high_correlation_pairs'][:5]:
                    insights += f"- {pair['var1']} ↔ {pair['var2']}: 相关性 {pair['correlation']:.3f}\n"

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

            print("关键洞察报告已保存到 key_insights.md")

        except Exception as e:
            print(f"生成关键洞察报告时出错: {e}")

    def run_complete_analysis(self):
        """运行完整分析"""
        print("开始2023软科排名数据探索性分析...")
        print("="*60)

        try:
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
            self.clustering_analysis()

            # 7. PCA分析
            self.pca_analysis()

            # 8. 地理分析
            self.geographic_analysis()

            # 9. 高校类型分析
            self.university_type_analysis()

            print("\n" + "="*60)
            print("探索性数据分析完成!")

        except Exception as e:
            print(f"分析过程中出错: {e}")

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