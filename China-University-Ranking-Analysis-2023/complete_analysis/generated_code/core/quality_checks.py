#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据质量检查模块
================

提供全面的数据质量评估功能，包括完整性、准确性、一致性和有效性检查。

主要功能:
- 数据完整性检查
- 数据准确性验证
- 数据一致性分析
- 数据有效性评估
- 质量评分计算
- 质量报告生成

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

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

warnings.filterwarnings('ignore')


@dataclass
class QualityMetrics:
    """质量指标数据类"""
    completeness: float = 0.0  # 完整性
    accuracy: float = 0.0      # 准确性
    consistency: float = 0.0   # 一致性
    validity: float = 0.0      # 有效性
    uniqueness: float = 0.0    # 唯一性
    timeliness: float = 0.0    # 时效性


@dataclass
class QualityIssue:
    """质量问题数据类"""
    column: str
    issue_type: str
    severity: str  # 'low', 'medium', 'high', 'critical'
    description: str
    count: int
    percentage: float
    recommendations: List[str] = field(default_factory=list)


class QualityChecker:
    """
    数据质量检查器

    提供全面的数据质量评估功能，支持多维度质量检查
    和自动化质量报告生成。

    Attributes:
        threshold (float): 质量阈值
        output_dir (Path): 输出目录
        logger (logging.Logger): 日志记录器
        quality_rules (Dict): 质量规则配置
    """

    def __init__(self,
                 threshold: float = 0.8,
                 output_dir: Union[str, Path] = "quality_reports",
                 logger: Optional[logging.Logger] = None):
        """
        初始化质量检查器

        Args:
            threshold (float): 质量阈值，默认0.8
            output_dir (Union[str, Path]): 输出目录
            logger (Optional[logging.Logger]): 日志记录器
        """
        self.threshold = threshold
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.logger = logger or self._setup_logger()

        # 质量规则配置
        self.quality_rules = self._initialize_quality_rules()

        # 质量检查结果
        self.quality_metrics: Optional[QualityMetrics] = None
        self.quality_issues: List[QualityIssue] = []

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

    def _initialize_quality_rules(self) -> Dict[str, Any]:
        """初始化质量规则"""
        return {
            'completeness': {
                'missing_threshold': 0.1,  # 缺失值阈值10%
                'null_patterns': ['', 'null', 'NULL', 'nan', 'NaN', 'None', 'none']
            },
            'accuracy': {
                'ranking_range': (1, 1000),  # 排名范围
                'score_range': (0, 1000),    # 分数范围
                'percentage_range': (0, 100), # 百分比范围
            },
            'consistency': {
                'university_name_patterns': [
                    r'^[\u4e00-\u9fa5a-zA-Z\s]+大学$',  # 中文大学名称
                    r'^[\u4e00-\u9fa5a-zA-Z\s]+学院$',  # 中文学院名称
                    r'^[\u4e00-\u9fa5a-zA-Z\s]+University$',  # 英文大学名称
                ],
                'province_list': [
                    '北京', '上海', '天津', '重庆', '河北', '山西', '辽宁', '吉林',
                    '黑龙江', '江苏', '浙江', '安徽', '福建', '江西', '山东', '河南',
                    '湖北', '湖南', '广东', '广西', '海南', '四川', '贵州', '云南',
                    '西藏', '陕西', '甘肃', '青海', '宁夏', '新疆', '内蒙古', '台湾',
                    '香港', '澳门'
                ]
            },
            'validity': {
                'boolean_columns': ['is_985', 'is_211', 'is_double_first_class'],
                'required_columns': [
                    'ranking', 'university_name', 'province', 'total_score'
                ]
            }
        }

    def check_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        执行全面质量检查

        Args:
            df (pd.DataFrame): 待检查的数据

        Returns:
            Dict[str, Any]: 质量检查结果
        """
        self.logger.info("开始执行数据质量检查...")

        # 重置质量问题列表
        self.quality_issues = []

        # 1. 完整性检查
        completeness_score = self._check_completeness(df)

        # 2. 准确性检查
        accuracy_score = self._check_accuracy(df)

        # 3. 一致性检查
        consistency_score = self._check_consistency(df)

        # 4. 有效性检查
        validity_score = self._check_validity(df)

        # 5. 唯一性检查
        uniqueness_score = self._check_uniqueness(df)

        # 6. 时效性检查（对于排名数据，主要检查数据的完整性）
        timeliness_score = self._check_timeliness(df)

        # 计算总体质量评分
        self.quality_metrics = QualityMetrics(
            completeness=completeness_score,
            accuracy=accuracy_score,
            consistency=consistency_score,
            validity=validity_score,
            uniqueness=uniqueness_score,
            timeliness=timeliness_score
        )

        overall_score = self._calculate_overall_score()

        # 生成质量报告
        quality_report = self._generate_quality_report(df, overall_score)

        # 保存质量报告
        self._save_quality_report(quality_report)

        self.logger.info(f"数据质量检查完成，总体评分: {overall_score:.3f}")

        return quality_report

    def _check_completeness(self, df: pd.DataFrame) -> float:
        """检查数据完整性"""
        self.logger.info("检查数据完整性...")

        total_cells = df.shape[0] * df.shape[1]
        missing_cells = df.isnull().sum().sum()
        completeness_rate = 1 - (missing_cells / total_cells)

        # 检查每列的缺失情况
        for col in df.columns:
            missing_count = df[col].isnull().sum()
            missing_percentage = (missing_count / len(df)) * 100

            if missing_percentage > self.quality_rules['completeness']['missing_threshold'] * 100:
                severity = self._get_severity_level(missing_percentage, [10, 25, 50])

                issue = QualityIssue(
                    column=col,
                    issue_type="completeness",
                    severity=severity,
                    description=f"列 '{col}' 存在 {missing_count} 个缺失值 ({missing_percentage:.1f}%)",
                    count=missing_count,
                    percentage=missing_percentage,
                    recommendations=[
                        "考虑使用适当的填充策略（均值、中位数、众数）",
                        "检查数据收集过程是否存在问题",
                        "如果缺失率过高，考虑删除该列"
                    ]
                )
                self.quality_issues.append(issue)

        return completeness_rate

    def _check_accuracy(self, df: pd.DataFrame) -> float:
        """检查数据准确性"""
        self.logger.info("检查数据准确性...")

        accuracy_issues = 0
        total_checks = 0

        # 检查排名的准确性
        if 'ranking' in df.columns:
            total_checks += 1
            ranking_range = self.quality_rules['accuracy']['ranking_range']
            invalid_rankings = df[
                (df['ranking'] < ranking_range[0]) |
                (df['ranking'] > ranking_range[1])
            ]

            if len(invalid_rankings) > 0:
                accuracy_issues += 1
                issue = QualityIssue(
                    column='ranking',
                    issue_type="accuracy",
                    severity="high",
                    description=f"发现 {len(invalid_rankings)} 个无效排名值",
                    count=len(invalid_rankings),
                    percentage=(len(invalid_rankings) / len(df)) * 100,
                    recommendations=[
                        "检查排名数据的来源和计算方法",
                        "验证排名范围是否合理",
                        "修正异常的排名值"
                    ]
                )
                self.quality_issues.append(issue)

        # 检查分数的准确性
        score_columns = [col for col in df.columns if 'score' in col.lower() or col in [
            'total_score', 'talent_development', 'educational_resources',
            'international_competitiveness', 'discipline_level', 'faculty_strength',
            'social_service', 'scientific_research', 'major_projects', 'high_end_talents'
        ]]

        for col in score_columns:
            if col in df.columns:
                total_checks += 1
                score_range = self.quality_rules['accuracy']['score_range']
                invalid_scores = df[
                    (df[col] < score_range[0]) |
                    (df[col] > score_range[1])
                ]

                if len(invalid_scores) > 0:
                    accuracy_issues += 1
                    issue = QualityIssue(
                        column=col,
                        issue_type="accuracy",
                        severity="medium",
                        description=f"列 '{col}' 存在 {len(invalid_scores)} 个超出合理范围的值",
                        count=len(invalid_scores),
                        percentage=(len(invalid_scores) / len(df)) * 100,
                        recommendations=[
                            "检查数据计算公式是否正确",
                            "验证数据录入是否有误",
                            "确认评分标准和范围"
                        ]
                    )
                    self.quality_issues.append(issue)

        # 计算准确性得分
        accuracy_score = 1 - (accuracy_issues / max(total_checks, 1))
        return accuracy_score

    def _check_consistency(self, df: pd.DataFrame) -> float:
        """检查数据一致性"""
        self.logger.info("检查数据一致性...")

        consistency_issues = 0
        total_checks = 0

        # 检查大学名称格式一致性
        if 'university_name' in df.columns:
            total_checks += 1
            patterns = self.quality_rules['consistency']['university_name_patterns']

            invalid_names = []
            for idx, name in df['university_name'].items():
                if pd.isna(name):
                    continue

                name_str = str(name).strip()
                if not any(re.match(pattern, name_str) for pattern in patterns):
                    invalid_names.append(name_str)

            if len(invalid_names) > 0:
                consistency_issues += 1
                issue = QualityIssue(
                    column='university_name',
                    issue_type="consistency",
                    severity="low",
                    description=f"发现 {len(invalid_names)} 个格式不一致的大学名称",
                    count=len(invalid_names),
                    percentage=(len(invalid_names) / len(df)) * 100,
                    recommendations=[
                        "标准化大学名称格式",
                        "检查是否存在拼写错误",
                        "统一命名规范"
                    ]
                )
                self.quality_issues.append(issue)

        # 检查省市名称一致性
        if 'province' in df.columns:
            total_checks += 1
            valid_provinces = self.quality_rules['consistency']['province_list']
            invalid_provinces = df[~df['province'].isin(valid_provinces + [np.nan])]

            if len(invalid_provinces) > 0:
                consistency_issues += 1
                issue = QualityIssue(
                    column='province',
                    issue_type="consistency",
                    severity="medium",
                    description=f"发现 {len(invalid_provinces)} 个无效的省市名称",
                    count=len(invalid_provinces),
                    percentage=(len(invalid_provinces) / len(df)) * 100,
                    recommendations=[
                        "标准化省市名称",
                        "检查数据录入错误",
                        "使用标准的省市代码"
                    ]
                )
                self.quality_issues.append(issue)

        # 检查逻辑一致性（985必须是211）
        if all(col in df.columns for col in ['is_985', 'is_211']):
            total_checks += 1
            # 985高校必须也是211高校
            inconsistent_985 = df[(df['is_985'] == True) & (df['is_211'] == False)]

            if len(inconsistent_985) > 0:
                consistency_issues += 1
                issue = QualityIssue(
                    column='is_985,is_211',
                    issue_type="consistency",
                    severity="high",
                    description=f"发现 {len(inconsistent_985)} 个985但非211的逻辑错误",
                    count=len(inconsistent_985),
                    percentage=(len(inconsistent_985) / len(df)) * 100,
                    recommendations=[
                        "所有985高校都应该是211高校",
                        "检查数据逻辑关系",
                        "修正标记错误"
                    ]
                )
                self.quality_issues.append(issue)

        # 计算一致性得分
        consistency_score = 1 - (consistency_issues / max(total_checks, 1))
        return consistency_score

    def _check_validity(self, df: pd.DataFrame) -> float:
        """检查数据有效性"""
        self.logger.info("检查数据有效性...")

        validity_issues = 0
        total_checks = 0

        # 检查必需列是否存在
        required_columns = self.quality_rules['validity']['required_columns']
        missing_columns = [col for col in required_columns if col not in df.columns]

        if missing_columns:
            validity_issues += len(missing_columns)
            for col in missing_columns:
                issue = QualityIssue(
                    column=col,
                    issue_type="validity",
                    severity="critical",
                    description=f"缺少必需列: {col}",
                    count=1,
                    percentage=100.0,
                    recommendations=[
                        "添加缺失的必需列",
                        "检查数据源的完整性",
                        "确认列名映射是否正确"
                    ]
                )
                self.quality_issues.append(issue)

        total_checks += len(required_columns)

        # 检查布尔列的有效性
        boolean_columns = [col for col in self.quality_rules['validity']['boolean_columns'] if col in df.columns]

        for col in boolean_columns:
            total_checks += 1
            valid_boolean_values = [True, False, 0, 1, '0', '1', 'True', 'False', 'true', 'false']
            invalid_booleans = df[~df[col].isin(valid_boolean_values + [np.nan])]

            if len(invalid_booleans) > 0:
                validity_issues += 1
                issue = QualityIssue(
                    column=col,
                    issue_type="validity",
                    severity="medium",
                    description=f"列 '{col}' 存在 {len(invalid_booleans)} 个无效的布尔值",
                    count=len(invalid_booleans),
                    percentage=(len(invalid_booleans) / len(df)) * 100,
                    recommendations=[
                        "将无效值转换为标准布尔值",
                        "检查数据类型转换",
                        "统一布尔值表示方式"
                    ]
                )
                self.quality_issues.append(issue)

        # 检查数值列的有效性
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            total_checks += 1

            # 检查无穷大和NaN值
            invalid_numerics = df[np.isinf(df[col]) | (df[col] < 0)]

            if len(invalid_numerics) > 0 and col not in ['ranking']:  # 排名可能从1开始
                validity_issues += 1
                issue = QualityIssue(
                    column=col,
                    issue_type="validity",
                    severity="medium",
                    description=f"列 '{col}' 存在 {len(invalid_numerics)} 个无效数值（负数或无穷大）",
                    count=len(invalid_numerics),
                    percentage=(len(invalid_numerics) / len(df)) * 100,
                    recommendations=[
                        "检查负数值是否合理",
                        "处理无穷大值",
                        "验证数据计算公式"
                    ]
                )
                self.quality_issues.append(issue)

        # 计算有效性得分
        validity_score = 1 - (validity_issues / max(total_checks, 1))
        return validity_score

    def _check_uniqueness(self, df: pd.DataFrame) -> float:
        """检查数据唯一性"""
        self.logger.info("检查数据唯一性...")

        uniqueness_issues = 0
        total_checks = 0

        # 检查大学名称唯一性
        if 'university_name' in df.columns:
            total_checks += 1
            duplicate_names = df[df.duplicated(['university_name'], keep=False)]

            if len(duplicate_names) > 0:
                uniqueness_issues += 1
                issue = QualityIssue(
                    column='university_name',
                    issue_type="uniqueness",
                    severity="high",
                    description=f"发现 {len(duplicate_names)} 个重复的大学名称",
                    count=len(duplicate_names),
                    percentage=(len(duplicate_names) / len(df)) * 100,
                    recommendations=[
                        "检查是否存在数据重复录入",
                        "验证大学名称的唯一性",
                        "合并重复记录或添加区分标识"
                    ]
                )
                self.quality_issues.append(issue)

        # 检查排名唯一性
        if 'ranking' in df.columns:
            total_checks += 1
            duplicate_rankings = df[df.duplicated(['ranking'], keep=False)]

            if len(duplicate_rankings) > 0:
                uniqueness_issues += 1
                issue = QualityIssue(
                    column='ranking',
                    issue_type="uniqueness",
                    severity="critical",
                    description=f"发现 {len(duplicate_rankings)} 个重复的排名",
                    count=len(duplicate_rankings),
                    percentage=(len(duplicate_rankings) / len(df)) * 100,
                    recommendations=[
                        "确保排名的唯一性",
                        "检查排名算法",
                        "处理并列排名情况"
                    ]
                )
                self.quality_issues.append(issue)

        # 计算唯一性得分
        uniqueness_score = 1 - (uniqueness_issues / max(total_checks, 1))
        return uniqueness_score

    def _check_timeliness(self, df: pd.DataFrame) -> float:
        """检查数据时效性"""
        self.logger.info("检查数据时效性...")

        # 对于排名数据，主要检查数据的完整性
        # 假设数据应该包含足够数量的高校
        expected_min_records = 100  # 预期最少记录数

        if len(df) < expected_min_records:
            issue = QualityIssue(
                column='整体数据',
                issue_type="timeliness",
                severity="medium",
                description=f"数据记录数量 ({len(df)}) 少于预期 ({expected_min_records})",
                count=expected_min_records - len(df),
                percentage=((expected_min_records - len(df)) / expected_min_records) * 100,
                recommendations=[
                    "检查数据收集是否完整",
                    "确认数据筛选条件",
                    "补充缺失的数据记录"
                ]
            )
            self.quality_issues.append(issue)
            return len(df) / expected_min_records

        return 1.0

    def _get_severity_level(self, percentage: float, thresholds: List[float]) -> str:
        """根据百分比获取严重程度级别"""
        if percentage <= thresholds[0]:
            return "low"
        elif percentage <= thresholds[1]:
            return "medium"
        elif percentage <= thresholds[2]:
            return "high"
        else:
            return "critical"

    def _calculate_overall_score(self) -> float:
        """计算总体质量评分"""
        if self.quality_metrics is None:
            return 0.0

        # 加权平均（可以根据需要调整权重）
        weights = {
            'completeness': 0.25,
            'accuracy': 0.25,
            'consistency': 0.20,
            'validity': 0.20,
            'uniqueness': 0.10
        }

        overall_score = (
            self.quality_metrics.completeness * weights['completeness'] +
            self.quality_metrics.accuracy * weights['accuracy'] +
            self.quality_metrics.consistency * weights['consistency'] +
            self.quality_metrics.validity * weights['validity'] +
            self.quality_metrics.uniqueness * weights['uniqueness']
        )

        return overall_score

    def _generate_quality_report(self, df: pd.DataFrame, overall_score: float) -> Dict[str, Any]:
        """生成质量报告"""
        report = {
            'timestamp': datetime.now().isoformat(),
            'dataset_info': {
                'shape': df.shape,
                'columns': list(df.columns),
                'memory_usage': df.memory_usage(deep=True).sum()
            },
            'overall_score': overall_score,
            'quality_assessment': self._get_quality_assessment(overall_score),
            'metrics': {
                'completeness': self.quality_metrics.completeness,
                'accuracy': self.quality_metrics.accuracy,
                'consistency': self.quality_metrics.consistency,
                'validity': self.quality_metrics.validity,
                'uniqueness': self.quality_metrics.uniqueness,
                'timeliness': self.quality_metrics.timeliness
            },
            'issues': [
                {
                    'column': issue.column,
                    'type': issue.issue_type,
                    'severity': issue.severity,
                    'description': issue.description,
                    'count': issue.count,
                    'percentage': issue.percentage,
                    'recommendations': issue.recommendations
                }
                for issue in self.quality_issues
            ],
            'summary': self._generate_summary(df),
            'recommendations': self._generate_recommendations()
        }

        return report

    def _get_quality_assessment(self, score: float) -> str:
        """获取质量评估结果"""
        if score >= 0.9:
            return "优秀"
        elif score >= 0.8:
            return "良好"
        elif score >= 0.7:
            return "一般"
        elif score >= 0.6:
            return "较差"
        else:
            return "很差"

    def _generate_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """生成数据摘要"""
        return {
            'total_records': len(df),
            'total_columns': len(df.columns),
            'missing_values': df.isnull().sum().sum(),
            'duplicate_records': df.duplicated().sum(),
            'data_types': df.dtypes.value_counts().to_dict(),
            'numeric_columns': len(df.select_dtypes(include=[np.number]).columns),
            'categorical_columns': len(df.select_dtypes(include=['object']).columns),
            'quality_issues_count': len(self.quality_issues),
            'critical_issues': len([issue for issue in self.quality_issues if issue.severity == 'critical']),
            'high_issues': len([issue for issue in self.quality_issues if issue.severity == 'high']),
            'medium_issues': len([issue for issue in self.quality_issues if issue.severity == 'medium']),
            'low_issues': len([issue for issue in self.quality_issues if issue.severity == 'low'])
        }

    def _generate_recommendations(self) -> List[str]:
        """生成整体建议"""
        recommendations = []

        # 基于质量评分的建议
        overall_score = self._calculate_overall_score()

        if overall_score < 0.7:
            recommendations.append("数据质量较低，建议进行全面的数据清洗和修复")

        if self.quality_metrics.completeness < 0.8:
            recommendations.append("数据完整性不足，需要处理缺失值问题")

        if self.quality_metrics.accuracy < 0.8:
            recommendations.append("数据准确性有待提高，需要验证数据来源和计算方法")

        if self.quality_metrics.consistency < 0.8:
            recommendations.append("数据一致性存在问题，需要标准化数据格式和值")

        if self.quality_metrics.validity < 0.8:
            recommendations.append("数据有效性需要改善，检查数据类型和约束条件")

        if self.quality_metrics.uniqueness < 0.9:
            recommendations.append("存在重复数据，需要去重或合并重复记录")

        # 基于问题严重程度的建议
        critical_issues = [issue for issue in self.quality_issues if issue.severity == 'critical']
        if critical_issues:
            recommendations.append("存在严重质量问题，需要立即处理")

        return recommendations

    def _save_quality_report(self, report: Dict[str, Any]):
        """保存质量报告"""
        try:
            # 保存JSON格式报告
            json_path = self.output_dir / "quality_report.json"
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, ensure_ascii=False, indent=2, default=str)

            # 生成可视化报告
            self._create_quality_visualizations(report)

            self.logger.info(f"质量报告已保存到: {self.output_dir}")

        except Exception as e:
            self.logger.error(f"保存质量报告失败: {e}")

    def _create_quality_visualizations(self, report: Dict[str, Any]):
        """创建质量可视化图表"""
        try:
            # 1. 质量指标雷达图
            metrics = report['metrics']
            categories = list(metrics.keys())
            values = list(metrics.values())

            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('数据质量检查报告', fontsize=16, fontweight='bold')

            # 雷达图
            angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False)
            values_plot = values + [values[0]]  # 闭合图形
            angles_plot = np.concatenate((angles, [angles[0]]))

            ax1.plot(angles_plot, values_plot, 'o-', linewidth=2, label='质量评分')
            ax1.fill(angles_plot, values_plot, alpha=0.25)
            ax1.set_xticks(angles)
            ax1.set_xticklabels([cat.replace('_', '\n') for cat in categories])
            ax1.set_ylim(0, 1)
            ax1.set_title('质量指标雷达图')
            ax1.grid(True)

            # 质量得分条形图
            colors = ['red' if v < 0.6 else 'orange' if v < 0.8 else 'green' for v in values]
            ax2.bar(range(len(categories)), values, color=colors)
            ax2.set_xticks(range(len(categories)))
            ax2.set_xticklabels([cat.replace('_', '\n') for cat in categories], rotation=45)
            ax2.set_ylabel('得分')
            ax2.set_title('各维度质量得分')
            ax2.set_ylim(0, 1)

            # 添加得分标签
            for i, v in enumerate(values):
                ax2.text(i, v + 0.02, f'{v:.2f}', ha='center', va='bottom')

            # 问题严重程度分布
            summary = report['summary']
            severities = ['critical', 'high', 'medium', 'low']
            counts = [summary.get(f'{sev}_issues', 0) for sev in severities]
            colors_sev = ['red', 'orange', 'yellow', 'lightblue']

            ax3.pie(counts, labels=severities, autopct='%1.1f%%', colors=colors_sev, startangle=90)
            ax3.set_title('问题严重程度分布')

            # 数据概览
            data_info = [
                f"总记录数: {summary['total_records']}",
                f"总列数: {summary['total_columns']}",
                f"缺失值: {summary['missing_values']}",
                f"重复记录: {summary['duplicate_records']}",
                f"质量问题: {summary['quality_issues_count']}"
            ]

            ax4.text(0.1, 0.9, '\n'.join(data_info), transform=ax4.transAxes,
                    fontsize=12, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))
            ax4.set_title('数据概览')
            ax4.axis('off')

            plt.tight_layout()
            plt.savefig(self.output_dir / "quality_report.png", dpi=300, bbox_inches='tight')
            plt.close()

            self.logger.info("质量可视化图表已生成")

        except Exception as e:
            self.logger.error(f"生成质量可视化失败: {e}")

    def get_quality_score(self) -> float:
        """获取总体质量评分"""
        if self.quality_metrics is None:
            return 0.0
        return self._calculate_overall_score()

    def get_quality_issues(self, severity: Optional[str] = None) -> List[QualityIssue]:
        """获取质量问题列表"""
        if severity is None:
            return self.quality_issues
        return [issue for issue in self.quality_issues if issue.severity == severity]

    def is_quality_acceptable(self) -> bool:
        """判断数据质量是否可接受"""
        return self.get_quality_score() >= self.threshold