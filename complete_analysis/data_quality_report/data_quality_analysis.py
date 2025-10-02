#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2023软科大学排名数据质量分析脚本

作者: Claude Code 数据质量专家
日期: 2025-10-02
目的: 对2023软科大学排名数据进行全面的数据质量检查和验证
"""

import pandas as pd
import numpy as np
import json
import logging
from datetime import datetime
from typing import Dict, List, Tuple, Any
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

def convert_numpy_types(obj):
    """将numpy类型转换为Python原生类型以支持JSON序列化"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    return obj

class DataQualityAnalyzer:
    """数据质量分析器"""

    def __init__(self, data_path: str):
        """初始化数据质量分析器"""
        self.data_path = data_path
        self.data = None
        self.quality_results = {}
        self.quality_issues = []
        self.setup_logging()

    def setup_logging(self):
        """设置日志记录"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('F:/项目/数分项目/2023软科排名分析/complete_analysis/data_quality_report/data_issues.log',
                                  encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)

    def load_data(self):
        """加载数据"""
        try:
            self.data = pd.read_csv(self.data_path, encoding='utf-8')
            self.logger.info(f"成功加载数据：{self.data.shape[0]}行 x {self.data.shape[1]}列")
            return True
        except Exception as e:
            self.logger.error(f"数据加载失败：{str(e)}")
            return False

    def assess_completeness(self) -> Dict[str, Any]:
        """评估数据完整性"""
        self.logger.info("开始完整性检查...")

        completeness_results = {
            'overall_completeness': {},
            'missing_patterns': {},
            'severity_analysis': {}
        }

        total_records = len(self.data)

        # 计算每个字段的缺失情况
        for column in self.data.columns:
            missing_count = self.data[column].isnull().sum()
            missing_rate = missing_count / total_records
            completeness_rate = 1 - missing_rate

            completeness_results['overall_completeness'][column] = {
                'missing_count': int(missing_count),
                'missing_rate': round(missing_rate, 4),
                'completeness_rate': round(completeness_rate, 4),
                'total_records': total_records
            }

            # 记录高缺失率的字段
            if missing_rate > 0.5:  # 超过50%缺失
                issue = f"字段 '{column}' 缺失率过高：{missing_rate:.2%}"
                self.quality_issues.append(issue)
                self.logger.warning(issue)

        # 分析缺失模式
        missing_pattern = self.data.isnull().sum().sort_values(ascending=False)
        completeness_results['missing_patterns'] = missing_pattern.to_dict()

        # 缺失严重性分析
        high_missing = missing_pattern[missing_pattern > total_records * 0.3].index.tolist()
        medium_missing = missing_pattern[(missing_pattern > total_records * 0.1) &
                                       (missing_pattern <= total_records * 0.3)].index.tolist()
        low_missing = missing_pattern[missing_pattern <= total_records * 0.1].index.tolist()

        completeness_results['severity_analysis'] = {
            'high_missing_fields': high_missing,
            'medium_missing_fields': medium_missing,
            'low_missing_fields': low_missing
        }

        # 计算完整性得分 (25%)
        overall_completeness_rate = self.data.notna().mean().mean()
        completeness_score = overall_completeness_rate * 25

        self.logger.info(f"完整性检查完成，整体完整性：{overall_completeness_rate:.2%}")
        return completeness_results, completeness_score

    def assess_accuracy(self) -> Dict[str, Any]:
        """评估数据准确性"""
        self.logger.info("开始准确性检查...")

        accuracy_results = {
            'data_type_validation': {},
            'range_validation': {},
            'format_validation': {},
            'logical_validation': {}
        }

        # 数据类型验证
        for column in self.data.columns:
            expected_type = self._infer_expected_type(column)
            current_type = str(self.data[column].dtype)

            accuracy_results['data_type_validation'][column] = {
                'expected_type': expected_type,
                'current_type': current_type,
                'type_consistent': expected_type in current_type
            }

        # 数值范围验证
        numeric_columns = self.data.select_dtypes(include=[np.number]).columns
        for column in numeric_columns:
            if column in ['排名', '总分']:
                # 验证排名和总分的合理性
                values = self.data[column].dropna()
                if column == '排名':
                    # 排名应该是正整数且连续
                    invalid_rankings = values[(values <= 0) | (values != values.astype(int))]
                    if len(invalid_rankings) > 0:
                        issue = f"排名字段存在无效值：{len(invalid_rankings)}个"
                        self.quality_issues.append(issue)
                        self.logger.warning(issue)

                elif column == '总分':
                    # 总分应该在合理范围内
                    invalid_scores = values[(values < 0) | (values > 2000)]
                    if len(invalid_scores) > 0:
                        issue = f"总分字段存在异常值：{len(invalid_scores)}个"
                        self.quality_issues.append(issue)
                        self.logger.warning(issue)

                accuracy_results['range_validation'][column] = {
                    'min_value': float(values.min()),
                    'max_value': float(values.max()),
                    'mean_value': float(values.mean()),
                    'valid_range': len(invalid_rankings) == 0 if column == '排名' else len(invalid_scores) == 0
                }

        # 格式验证
        categorical_columns = ['省市', '学校类型', '是否双一流', '是否985', '是否211']
        for column in categorical_columns:
            if column in self.data.columns:
                unique_values = self.data[column].dropna().unique()

                # 检查是否有异常的分类值
                if column in ['是否双一流', '是否985', '是否211']:
                    valid_values = ['双一流', '985', '211', '']
                    invalid_values = [v for v in unique_values if v not in valid_values and pd.notna(v)]
                    if invalid_values:
                        issue = f"字段 '{column}' 包含无效分类值：{invalid_values}"
                        self.quality_issues.append(issue)
                        self.logger.warning(issue)

                accuracy_results['format_validation'][column] = {
                    'unique_values': [str(v) for v in unique_values],  # 转换为字符串
                    'unique_count': len(unique_values),
                    'most_common': {str(k): v for k, v in self.data[column].value_counts().head(5).to_dict().items()}
                }

        # 逻辑验证
        # 985大学必须是211大学
        if '是否985' in self.data.columns and '是否211' in self.data.columns:
            logic_error = self.data[(self.data['是否985'] == '985') & (self.data['是否211'] != '211')]
            if len(logic_error) > 0:
                issue = f"逻辑错误：{len(logic_error)}所985高校不是211高校"
                self.quality_issues.append(issue)
                self.logger.warning(issue)

            accuracy_results['logical_validation']['985_211_consistency'] = {
                'consistent': len(logic_error) == 0,
                'error_count': len(logic_error)
            }

        # 计算准确性得分 (25%)
        accuracy_score = self._calculate_accuracy_score()

        self.logger.info(f"准确性检查完成，发现 {len(self.quality_issues)} 个问题")
        return accuracy_results, accuracy_score

    def assess_consistency(self) -> Dict[str, Any]:
        """评估数据一致性"""
        self.logger.info("开始一致性检查...")

        consistency_results = {
            'duplicate_records': {},
            'format_consistency': {},
            'relationship_consistency': {}
        }

        # 重复记录检查
        duplicates = self.data.duplicated()
        duplicate_count = duplicates.sum()

        if duplicate_count > 0:
            issue = f"发现 {duplicate_count} 条重复记录"
            self.quality_issues.append(issue)
            self.logger.warning(issue)

        # 检查学校名称重复
        name_duplicate_count = 0
        if '学校名称' in self.data.columns:
            name_duplicates = self.data['学校名称'].duplicated()
            name_duplicate_count = name_duplicates.sum()

            if name_duplicate_count > 0:
                issue = f"发现 {name_duplicate_count} 个重复的学校名称"
                self.quality_issues.append(issue)
                self.logger.warning(issue)

        consistency_results['duplicate_records'] = {
            'total_duplicates': int(duplicate_count),
            'name_duplicates': int(name_duplicate_count),
            'duplicate_rate': round(duplicate_count / len(self.data), 4)
        }

        # 格式一致性检查
        if '学校名称' in self.data.columns:
            # 检查学校名称格式
            names = self.data['学校名称'].dropna()

            # 检查是否有前后空格
            names_with_spaces = names[names.str.strip() != names]
            if len(names_with_spaces) > 0:
                issue = f"发现 {len(names_with_spaces)} 个学校名称包含前后空格"
                self.quality_issues.append(issue)
                self.logger.warning(issue)

            consistency_results['format_consistency']['school_names'] = {
                'names_with_spaces': int(len(names_with_spaces)),
                'total_names': int(len(names))
            }

        # 关系一致性检查
        # 检查排名与总分的关系
        if '排名' in self.data.columns and '总分' in self.data.columns:
            # 排名应该与总分呈负相关（排名越小，总分越高）
            correlation = self.data[['排名', '总分']].corr().iloc[0, 1]

            consistency_results['relationship_consistency']['ranking_score_correlation'] = {
                'correlation': round(correlation, 4),
                'expected_negative': correlation < 0,
                'correlation_strength': 'strong' if abs(correlation) > 0.8 else 'moderate' if abs(correlation) > 0.5 else 'weak'
            }

            if correlation >= 0:
                issue = "排名与总分的相关性异常：应该呈负相关"
                self.quality_issues.append(issue)
                self.logger.warning(issue)

        # 计算一致性得分 (25%)
        consistency_score = self._calculate_consistency_score(consistency_results)

        self.logger.info("一致性检查完成")
        return consistency_results, consistency_score

    def assess_validity(self) -> Dict[str, Any]:
        """评估数据有效性"""
        self.logger.info("开始有效性检查...")

        validity_results = {
            'format_validity': {},
            'constraint_validity': {},
            'reference_validity': {}
        }

        # 格式有效性
        if '学校名称' in self.data.columns:
            names = self.data['学校名称'].dropna()

            # 检查学校名称长度
            invalid_length = names[names.str.len() > 50]  # 假设学校名称不应超过50字符
            if len(invalid_length) > 0:
                issue = f"发现 {len(invalid_length)} 个学校名称长度异常"
                self.quality_issues.append(issue)
                self.logger.warning(issue)

            validity_results['format_validity']['school_names'] = {
                'invalid_length_count': int(len(invalid_length)),
                'max_length': int(names.str.len().max()),
                'min_length': int(names.str.len().min()),
                'avg_length': round(names.str.len().mean(), 2)
            }

        # 约束有效性
        numeric_columns = self.data.select_dtypes(include=[np.number]).columns
        for column in numeric_columns:
            values = self.data[column].dropna()

            if len(values) == 0:
                continue

            # 检查负值（大部分指标不应该有负值）
            negative_values = values[values < 0]
            if len(negative_values) > 0 and column != '排名':  # 排名不应该有负值
                issue = f"字段 '{column}' 包含 {len(negative_values)} 个负值"
                self.quality_issues.append(issue)
                self.logger.warning(issue)

            # 检查异常大值
            q99 = values.quantile(0.99)
            outliers = values[values > q99 * 3]  # 超过99分位数3倍的值
            if len(outliers) > 0:
                issue = f"字段 '{column}' 包含 {len(outliers)} 个极端异常值"
                self.quality_issues.append(issue)
                self.logger.warning(issue)

            validity_results['constraint_validity'][column] = {
                'negative_count': int(len(negative_values)),
                'outlier_count': int(len(outliers)),
                'min_value': float(values.min()),
                'max_value': float(values.max()),
                'q99_threshold': float(q99)
            }

        # 参照完整性
        # 检查省市的有效性
        if '省市' in self.data.columns:
            provinces = self.data['省市'].dropna().unique()

            # 中国省市参考列表
            valid_provinces = [
                '北京', '天津', '河北', '山西', '内蒙古', '辽宁', '吉林', '黑龙江',
                '上海', '江苏', '浙江', '安徽', '福建', '江西', '山东', '河南',
                '湖北', '湖南', '广东', '广西', '海南', '重庆', '四川', '贵州',
                '云南', '西藏', '陕西', '甘肃', '青海', '宁夏', '新疆'
            ]

            invalid_provinces = [p for p in provinces if p not in valid_provinces]
            if invalid_provinces:
                issue = f"发现无效省市：{invalid_provinces}"
                self.quality_issues.append(issue)
                self.logger.warning(issue)

            validity_results['reference_validity']['provinces'] = {
                'invalid_provinces': invalid_provinces,
                'total_provinces': int(len(provinces)),
                'valid_count': int(len(provinces) - len(invalid_provinces))
            }

        # 计算有效性得分 (25%)
        validity_score = self._calculate_validity_score(validity_results)

        self.logger.info("有效性检查完成")
        return validity_results, validity_score

    def assess_timeliness(self) -> Dict[str, Any]:
        """评估数据时效性"""
        self.logger.info("开始时效性检查...")

        timeliness_results = {
            'data_currency': {},
            'temporal_consistency': {}
        }

        # 数据货币性检查（2023年排名数据）
        current_year = datetime.now().year
        data_year = 2023
        data_age = current_year - data_year

        timeliness_results['data_currency'] = {
            'data_year': data_year,
            'current_year': current_year,
            'data_age_years': data_age,
            'is_current': data_age <= 2,  # 2年内的数据认为是当前的
            'freshness_score': max(0, 1 - (data_age / 5))  # 5年后完全过时
        }

        if data_age > 2:
            issue = f"数据时效性问题：数据年份为{data_year}年，已过时{data_age}年"
            self.quality_issues.append(issue)
            self.logger.warning(issue)

        # 时效性得分基于数据新鲜度
        timeliness_score = timeliness_results['data_currency']['freshness_score'] * 100

        self.logger.info("时效性检查完成")
        return timeliness_results, timeliness_score

    def detect_outliers(self) -> Dict[str, Any]:
        """检测异常值"""
        self.logger.info("开始异常值检测...")

        outlier_results = {}
        numeric_columns = self.data.select_dtypes(include=[np.number]).columns

        for column in numeric_columns:
            values = self.data[column].dropna()

            if len(values) == 0:
                continue

            # IQR方法检测异常值
            Q1 = values.quantile(0.25)
            Q3 = values.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            outliers = values[(values < lower_bound) | (values > upper_bound)]

            # Z-score方法检测异常值
            z_scores = np.abs((values - values.mean()) / values.std())
            z_outliers = values[z_scores > 3]

            outlier_results[column] = {
                'iqr_outliers': {
                    'count': int(len(outliers)),
                    'percentage': round(len(outliers) / len(values) * 100, 2),
                    'lower_bound': round(lower_bound, 2),
                    'upper_bound': round(upper_bound, 2),
                    'outlier_values': [float(x) for x in outliers.tolist()[:10]]  # 只显示前10个，转换为float
                },
                'zscore_outliers': {
                    'count': int(len(z_outliers)),
                    'percentage': round(len(z_outliers) / len(values) * 100, 2),
                    'outlier_values': [float(x) for x in z_outliers.tolist()[:10]]  # 只显示前10个，转换为float
                }
            }

            if len(outliers) > len(values) * 0.05:  # 超过5%的异常值
                issue = f"字段 '{column}' 异常值过多：{len(outliers)}个 ({len(outliers)/len(values)*100:.1f}%)"
                self.quality_issues.append(issue)
                self.logger.warning(issue)

        self.logger.info("异常值检测完成")
        return outlier_results

    def _infer_expected_type(self, column: str) -> str:
        """推断字段的期望数据类型"""
        if column in ['排名']:
            return 'int'
        elif column in ['总分', '办学层次', '人才培养', '办学资源', '国际竞争',
                       '学科水平', '师资力量', '服务社会', '科学研究', '重大项目', '高端人才']:
            return 'float'
        elif column in ['学校名称', '省市', '学校类型', '是否双一流', '是否985', '是否211']:
            return 'object'
        else:
            return 'object'

    def _calculate_accuracy_score(self) -> float:
        """计算准确性得分"""
        # 基于错误数量计算得分
        total_records = len(self.data)
        if total_records == 0:
            return 0

        error_count = len([issue for issue in self.quality_issues if any(word in issue for word in ['无效值', '异常值', '错误'])])
        accuracy_rate = max(0, 1 - (error_count / total_records))
        return accuracy_rate * 25

    def _calculate_consistency_score(self, results: Dict) -> float:
        """计算一致性得分"""
        duplicate_rate = results['duplicate_records']['duplicate_rate']
        consistency_rate = max(0, 1 - duplicate_rate)
        return consistency_rate * 25

    def _calculate_validity_score(self, results: Dict) -> float:
        """计算有效性得分"""
        # 基于无效值比例计算得分
        total_issues = sum([
            results['constraint_validity'].get(col, {}).get('negative_count', 0) +
            results['constraint_validity'].get(col, {}).get('outlier_count', 0)
            for col in results['constraint_validity']
        ])

        total_records = len(self.data)
        if total_records == 0:
            return 0

        validity_rate = max(0, 1 - (total_issues / total_records))
        return validity_rate * 25

    def generate_overall_score(self, completeness_score: float, accuracy_score: float,
                             consistency_score: float, validity_score: float,
                             timeliness_score: float) -> Dict[str, Any]:
        """生成综合质量得分"""

        # 权重分配
        weights = {
            'completeness': 0.25,
            'accuracy': 0.25,
            'consistency': 0.25,
            'validity': 0.20,
            'timeliness': 0.05
        }

        # 计算加权总分
        overall_score = (
            completeness_score * weights['completeness'] +
            accuracy_score * weights['accuracy'] +
            consistency_score * weights['consistency'] +
            validity_score * weights['validity'] +
            timeliness_score * weights['timeliness']
        )

        # 质量等级评定
        if overall_score >= 90:
            grade = "优秀"
        elif overall_score >= 80:
            grade = "良好"
        elif overall_score >= 70:
            grade = "一般"
        elif overall_score >= 60:
            grade = "较差"
        else:
            grade = "差"

        return {
            'dimension_scores': {
                'completeness': round(completeness_score, 2),
                'accuracy': round(accuracy_score, 2),
                'consistency': round(consistency_score, 2),
                'validity': round(validity_score, 2),
                'timeliness': round(timeliness_score, 2)
            },
            'weights': weights,
            'overall_score': round(overall_score, 2),
            'grade': grade,
            'total_issues': len(self.quality_issues)
        }

    def run_comprehensive_analysis(self) -> Dict[str, Any]:
        """运行全面的数据质量分析"""
        self.logger.info("开始全面数据质量分析...")

        if not self.load_data():
            return {"error": "数据加载失败"}

        # 执行各维度的质量检查
        completeness_results, completeness_score = self.assess_completeness()
        accuracy_results, accuracy_score = self.assess_accuracy()
        consistency_results, consistency_score = self.assess_consistency()
        validity_results, validity_score = self.assess_validity()
        timeliness_results, timeliness_score = self.assess_timeliness()
        outlier_results = self.detect_outliers()

        # 生成综合评分
        overall_assessment = self.generate_overall_score(
            completeness_score, accuracy_score, consistency_score,
            validity_score, timeliness_score
        )

        # 汇总结果
        comprehensive_results = {
            'data_info': {
                'file_path': self.data_path,
                'shape': self.data.shape,
                'columns': list(self.data.columns),
                'analysis_date': datetime.now().isoformat()
            },
            'completeness_assessment': completeness_results,
            'accuracy_assessment': accuracy_results,
            'consistency_assessment': consistency_results,
            'validity_assessment': validity_results,
            'timeliness_assessment': timeliness_results,
            'outlier_detection': outlier_results,
            'overall_assessment': overall_assessment,
            'quality_issues': self.quality_issues
        }

        # 转换numpy类型为Python原生类型
        comprehensive_results = convert_numpy_types(comprehensive_results)

        self.logger.info(f"数据质量分析完成，综合得分：{overall_assessment['overall_score']:.2f}分 ({overall_assessment['grade']})")

        return comprehensive_results

if __name__ == "__main__":
    # 执行数据质量分析
    analyzer = DataQualityAnalyzer("F:/项目/数分项目/2023软科排名分析/data_storage/data.csv")
    results = analyzer.run_comprehensive_analysis()

    # 保存结果
    output_path = "F:/项目/数分项目/2023软科排名分析/complete_analysis/data_quality_report/quality_assessment.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"数据质量分析完成，结果已保存至：{output_path}")
    print(f"综合质量得分：{results['overall_assessment']['overall_score']:.2f}分")
    print(f"质量等级：{results['overall_assessment']['grade']}")