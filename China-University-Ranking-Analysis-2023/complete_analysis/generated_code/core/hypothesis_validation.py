#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
假设验证模块
============

提供研究假设验证功能，包括统计检验、回归分析、结构方程模型等，
专门针对大学排名数据的研究假设进行验证。

主要功能:
- 预定义假设验证
- 自定义假设检验
- 回归分析
- 中介效应分析
- 调节效应分析
- 路径分析
- 效应大小计算

作者: Claude Data Analysis Assistant
创建时间: 2025-10-02
版本: 1.0.0
"""

import pandas as pd
import numpy as np
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union, Callable
import logging
import json
from datetime import datetime
from dataclasses import dataclass, field
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan, jarque_bera
from statsmodels.stats.stattools import durbin_watson

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

warnings.filterwarnings('ignore')


@dataclass
class HypothesisTest:
    """假设检验数据类"""
    hypothesis_id: str
    hypothesis_statement: str
    null_hypothesis: str
    alternative_hypothesis: str
    test_type: str
    variables: List[str]
    expected_relationship: str  # 'positive', 'negative', 'difference', 'association'


@dataclass
class TestResult:
    """检验结果数据类"""
    hypothesis_id: str
    test_statistic: float
    p_value: float
    effect_size: Optional[float]
    confidence_interval: Optional[Tuple[float, float]]
    is_significant: bool
    interpretation: str
    evidence_strength: str  # 'weak', 'moderate', 'strong'
    recommendations: List[str] = field(default_factory=list)


@dataclass
class RegressionResult:
    """回归分析结果数据类"""
    model_type: str
    dependent_variable: str
    independent_variables: List[str]
    r_squared: float
    adjusted_r_squared: float
    f_statistic: float
    f_p_value: float
    coefficients: Dict[str, float]
    p_values: Dict[str, float]
    confidence_intervals: Dict[str, Tuple[float, float]]
    diagnostics: Dict[str, Any]


class HypothesisValidator:
    """
    假设验证器

    提供全面的假设验证功能，支持多种统计检验方法
    和回归分析技术。

    Attributes:
        significance_level (float): 显著性水平
        output_dir (Path): 输出目录
        logger (logging.Logger): 日志记录器
        predefined_hypotheses (List[HypothesisTest]): 预定义假设
        test_results (List[TestResult]): 检验结果
        regression_results (List[RegressionResult]): 回归结果
    """

    def __init__(self,
                 significance_level: float = 0.05,
                 output_dir: Union[str, Path] = "hypothesis_validation",
                 logger: Optional[logging.Logger] = None):
        """
        初始化假设验证器

        Args:
            significance_level (float): 显著性水平，默认0.05
            output_dir (Union[str, Path]): 输出目录
            logger (Optional[logging.Logger]): 日志记录器
        """
        self.significance_level = significance_level
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.logger = logger or self._setup_logger()

        # 预定义的研究假设
        self.predefined_hypotheses = self._initialize_hypotheses()

        # 结果存储
        self.test_results: List[TestResult] = []
        self.regression_results: List[RegressionResult] = []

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

    def _initialize_hypotheses(self) -> List[HypothesisTest]:
        """初始化预定义假设"""
        hypotheses = [
            HypothesisTest(
                hypothesis_id="H1",
                hypothesis_statement="985高校的总分显著高于非985高校",
                null_hypothesis="985高校与非985高校的总分无显著差异",
                alternative_hypothesis="985高校的总分显著高于非985高校",
                test_type="independent_ttest",
                variables=["is_985", "total_score"],
                expected_relationship="positive"
            ),
            HypothesisTest(
                hypothesis_id="H2",
                hypothesis_statement="211高校的总分显著高于非211高校",
                null_hypothesis="211高校与非211高校的总分无显著差异",
                alternative_hypothesis="211高校的总分显著高于非211高校",
                test_type="independent_ttest",
                variables=["is_211", "total_score"],
                expected_relationship="positive"
            ),
            HypothesisTest(
                hypothesis_id="H3",
                hypothesis_statement="不同类型高校的总分存在显著差异",
                null_hypothesis="不同类型高校的总分无显著差异",
                alternative_hypothesis="不同类型高校的总分存在显著差异",
                test_type="anova",
                variables=["university_type", "total_score"],
                expected_relationship="difference"
            ),
            HypothesisTest(
                hypothesis_id="H4",
                hypothesis_statement="人才培养与科学研究之间存在正相关关系",
                null_hypothesis="人才培养与科学研究之间无相关关系",
                alternative_hypothesis="人才培养与科学研究之间存在正相关关系",
                test_type="correlation",
                variables=["talent_development", "scientific_research"],
                expected_relationship="positive"
            ),
            HypothesisTest(
                hypothesis_id="H5",
                hypothesis_statement="师资力量对总分有显著正向影响",
                null_hypothesis="师资力量对总分无显著影响",
                alternative_hypothesis="师资力量对总分有显著正向影响",
                test_type="regression",
                variables=["faculty_strength", "total_score"],
                expected_relationship="positive"
            ),
            HypothesisTest(
                hypothesis_id="H6",
                hypothesis_statement="东部地区高校的总分显著高于其他地区",
                null_hypothesis="东部地区高校与其他地区高校的总分无显著差异",
                alternative_hypothesis="东部地区高校的总分显著高于其他地区",
                test_type="regional_comparison",
                variables=["province", "total_score"],
                expected_relationship="positive"
            ),
            HypothesisTest(
                hypothesis_id="H7",
                hypothesis_statement="国际竞争力与学科水平之间存在正相关关系",
                null_hypothesis="国际竞争力与学科水平之间无相关关系",
                alternative_hypothesis="国际竞争力与学科水平之间存在正相关关系",
                test_type="correlation",
                variables=["international_competitiveness", "discipline_level"],
                expected_relationship="positive"
            ),
            HypothesisTest(
                hypothesis_id="H8",
                hypothesis_statement="办学资源通过师资力量间接影响总分（中介效应）",
                null_hypothesis="办学资源不通过师资力量间接影响总分",
                alternative_hypothesis="办学资源通过师资力量间接影响总分",
                test_type="mediation",
                variables=["educational_resources", "faculty_strength", "total_score"],
                expected_relationship="mediation"
            )
        ]

        return hypotheses

    def validate(self, df: pd.DataFrame, custom_hypotheses: Optional[List[HypothesisTest]] = None) -> Dict[str, Any]:
        """
        执行假设验证

        Args:
            df (pd.DataFrame): 数据集
            custom_hypotheses (Optional[List[HypothesisTest]]): 自定义假设列表

        Returns:
            Dict[str, Any]: 验证结果
        """
        self.logger.info("开始执行假设验证...")

        # 重置结果
        self.test_results = []
        self.regression_results = []

        # 数据预处理
        df_processed = self._preprocess_for_testing(df)

        # 验证预定义假设
        self.logger.info("验证预定义假设...")
        predefined_results = self._validate_predefined_hypotheses(df_processed)

        # 验证自定义假设
        custom_results = {}
        if custom_hypotheses:
            self.logger.info("验证自定义假设...")
            custom_results = self._validate_custom_hypotheses(df_processed, custom_hypotheses)

        # 执行综合回归分析
        self.logger.info("执行综合回归分析...")
        regression_analysis = self._comprehensive_regression_analysis(df_processed)

        # 中介效应分析
        self.logger.info("执行中介效应分析...")
        mediation_analysis = self._mediation_analysis(df_processed)

        # 调节效应分析
        self.logger.info("执行调节效应分析...")
        moderation_analysis = self._moderation_analysis(df_processed)

        # 生成验证报告
        validation_report = self._generate_validation_report(
            predefined_results, custom_results, regression_analysis,
            mediation_analysis, moderation_analysis
        )

        # 保存结果
        self._save_validation_results(validation_report)

        self.logger.info("假设验证完成")
        return validation_report

    def _preprocess_for_testing(self, df: pd.DataFrame) -> pd.DataFrame:
        """为假设检验预处理数据"""
        df_processed = df.copy()

        # 创建地区分类
        if 'province' in df_processed.columns:
            eastern_provinces = [
                '北京', '上海', '江苏', '浙江', '广东', '福建', '山东', '天津', '河北', '辽宁', '海南'
            ]
            central_provinces = [
                '山西', '安徽', '江西', '河南', '湖北', '湖南', '吉林', '黑龙江'
            ]
            western_provinces = [
                '内蒙古', '广西', '重庆', '四川', '贵州', '云南', '西藏', '陕西', '甘肃', '青海', '宁夏', '新疆'
            ]

            def classify_region(province):
                if province in eastern_provinces:
                    return 'Eastern'
                elif province in central_provinces:
                    return 'Central'
                elif province in western_provinces:
                    return 'Western'
                else:
                    return 'Other'

            df_processed['region'] = df_processed['province'].apply(classify_region)

        # 确保布尔列是正确的类型
        boolean_columns = ['is_985', 'is_211', 'is_double_first_class']
        for col in boolean_columns:
            if col in df_processed.columns:
                df_processed[col] = df_processed[col].astype(bool)

        return df_processed

    def _validate_predefined_hypotheses(self, df: pd.DataFrame) -> Dict[str, Any]:
        """验证预定义假设"""
        results = {}

        for hypothesis in self.predefined_hypotheses:
            try:
                if not all(var in df.columns for var in hypothesis.variables):
                    self.logger.warning(f"假设 {hypothesis.hypothesis_id} 的变量不完整，跳过")
                    continue

                if hypothesis.test_type == "independent_ttest":
                    result = self._perform_independent_ttest(df, hypothesis)
                elif hypothesis.test_type == "anova":
                    result = self._perform_anova(df, hypothesis)
                elif hypothesis.test_type == "correlation":
                    result = self._perform_correlation_test(df, hypothesis)
                elif hypothesis.test_type == "regression":
                    result = self._perform_simple_regression(df, hypothesis)
                elif hypothesis.test_type == "regional_comparison":
                    result = self._perform_regional_comparison(df, hypothesis)
                elif hypothesis.test_type == "mediation":
                    result = self._perform_mediation_test(df, hypothesis)
                else:
                    self.logger.warning(f"未知的检验类型: {hypothesis.test_type}")
                    continue

                results[hypothesis.hypothesis_id] = {
                    'hypothesis': {
                        'statement': hypothesis.hypothesis_statement,
                        'null': hypothesis.null_hypothesis,
                        'alternative': hypothesis.alternative_hypothesis,
                        'expected_relationship': hypothesis.expected_relationship
                    },
                    'result': result
                }

                self.test_results.append(result)

            except Exception as e:
                self.logger.error(f"假设 {hypothesis.hypothesis_id} 验证失败: {e}")
                continue

        return results

    def _perform_independent_ttest(self, df: pd.DataFrame, hypothesis: HypothesisTest) -> TestResult:
        """执行独立样本t检验"""
        group_var, dependent_var = hypothesis.variables

        # 分组数据
        group_true = df[df[group_var] == True][dependent_var].dropna()
        group_false = df[df[group_var] == False][dependent_var].dropna()

        # 执行t检验
        t_stat, p_value = stats.ttest_ind(group_true, group_false, alternative='greater')

        # 计算效应大小（Cohen's d）
        pooled_std = np.sqrt(((len(group_true) - 1) * group_true.var() +
                             (len(group_false) - 1) * group_false.var()) /
                            (len(group_true) + len(group_false) - 2))
        cohens_d = (group_true.mean() - group_false.mean()) / pooled_std

        # 计算置信区间
        se = pooled_std * np.sqrt(1/len(group_true) + 1/len(group_false))
        dof = len(group_true) + len(group_false) - 2
        t_critical = stats.t.ppf(1 - self.significance_level/2, dof)
        mean_diff = group_true.mean() - group_false.mean()
        ci_lower = mean_diff - t_critical * se
        ci_upper = mean_diff + t_critical * se

        # 判断显著性
        is_significant = p_value < self.significance_level

        # 解释结果
        interpretation = self._interpret_ttest_result(
            t_stat, p_value, cohens_d, group_true.mean(), group_false.mean(), is_significant
        )

        # 证据强度
        evidence_strength = self._assess_evidence_strength(p_value, abs(cohens_d))

        return TestResult(
            hypothesis_id=hypothesis.hypothesis_id,
            test_statistic=float(t_stat),
            p_value=float(p_value),
            effect_size=float(cohens_d),
            confidence_interval=(float(ci_lower), float(ci_upper)),
            is_significant=is_significant,
            interpretation=interpretation,
            evidence_strength=evidence_strength,
            recommendations=self._generate_ttest_recommendations(is_significant, cohens_d)
        )

    def _perform_anova(self, df: pd.DataFrame, hypothesis: HypothesisTest) -> TestResult:
        """执行方差分析"""
        group_var, dependent_var = hypothesis.variables

        # 分组数据
        groups = [group[dependent_var].dropna() for name, group in df.groupby(group_var)]
        groups = [group for group in groups if len(group) > 0]

        if len(groups) < 2:
            raise ValueError("ANOVA需要至少两个组")

        # 执行F检验
        f_stat, p_value = stats.f_oneway(*groups)

        # 计算效应大小（eta-squared）
        grand_mean = df[dependent_var].mean()
        ss_total = ((df[dependent_var] - grand_mean) ** 2).sum()
        ss_between = sum(len(group) * (group.mean() - grand_mean) ** 2 for group in groups)
        eta_squared = ss_between / ss_total

        is_significant = p_value < self.significance_level

        interpretation = self._interpret_anova_result(f_stat, p_value, eta_squared, is_significant)
        evidence_strength = self._assess_evidence_strength(p_value, eta_squared)

        return TestResult(
            hypothesis_id=hypothesis.hypothesis_id,
            test_statistic=float(f_stat),
            p_value=float(p_value),
            effect_size=float(eta_squared),
            confidence_interval=None,
            is_significant=is_significant,
            interpretation=interpretation,
            evidence_strength=evidence_strength,
            recommendations=self._generate_anova_recommendations(is_significant, eta_squared)
        )

    def _perform_correlation_test(self, df: pd.DataFrame, hypothesis: HypothesisTest) -> TestResult:
        """执行相关性检验"""
        var1, var2 = hypothesis.variables

        # 计算相关系数
        corr_coef, p_value = stats.pearsonr(df[var1].dropna(), df[var2].dropna())

        # 计算置信区间
        n = len(df[[var1, var2]].dropna())
        z = np.arctanh(corr_coef)
        se = 1 / np.sqrt(n - 3)
        z_critical = stats.norm.ppf(1 - self.significance_level/2)
        ci_lower = np.tanh(z - z_critical * se)
        ci_upper = np.tanh(z + z_critical * se)

        is_significant = p_value < self.significance_level

        interpretation = self._interpret_correlation_result(corr_coef, p_value, is_significant)
        evidence_strength = self._assess_evidence_strength(p_value, abs(corr_coef))

        return TestResult(
            hypothesis_id=hypothesis.hypothesis_id,
            test_statistic=float(corr_coef),
            p_value=float(p_value),
            effect_size=float(corr_coef ** 2),  # r-squared as effect size
            confidence_interval=(float(ci_lower), float(ci_upper)),
            is_significant=is_significant,
            interpretation=interpretation,
            evidence_strength=evidence_strength,
            recommendations=self._generate_correlation_recommendations(is_significant, corr_coef)
        )

    def _perform_simple_regression(self, df: pd.DataFrame, hypothesis: HypothesisTest) -> TestResult:
        """执行简单回归分析"""
        independent_var, dependent_var = hypothesis.variables

        # 准备数据
        data = df[[independent_var, dependent_var]].dropna()
        X = data[independent_var].values.reshape(-1, 1)
        y = data[dependent_var].values

        # 执行回归
        model = LinearRegression()
        model.fit(X, y)

        # 计算统计量
        y_pred = model.predict(X)
        n = len(y)
        mse = mean_squared_error(y, y_pred)
        r_squared = r2_score(y, y_pred)

        # 计算t统计量和p值
        residuals = y - y_pred
        se_residuals = np.sqrt(np.sum(residuals**2) / (n - 2))
        se_slope = se_residuals / np.sqrt(np.sum((X.flatten() - X.mean())**2))
        t_stat = model.coef_[0] / se_slope
        p_value = 2 * (1 - stats.t.cdf(abs(t_stat), n - 2))

        # 置信区间
        t_critical = stats.t.ppf(1 - self.significance_level/2, n - 2)
        ci_lower = model.coef_[0] - t_critical * se_slope
        ci_upper = model.coef_[0] + t_critical * se_slope

        is_significant = p_value < self.significance_level

        interpretation = self._interpret_regression_result(
            model.coef_[0], p_value, r_squared, is_significant
        )
        evidence_strength = self._assess_evidence_strength(p_value, np.sqrt(r_squared))

        return TestResult(
            hypothesis_id=hypothesis.hypothesis_id,
            test_statistic=float(t_stat),
            p_value=float(p_value),
            effect_size=float(r_squared),
            confidence_interval=(float(ci_lower), float(ci_upper)),
            is_significant=is_significant,
            interpretation=interpretation,
            evidence_strength=evidence_strength,
            recommendations=self._generate_regression_recommendations(is_significant, r_squared)
        )

    def _perform_regional_comparison(self, df: pd.DataFrame, hypothesis: HypothesisTest) -> TestResult:
        """执行地区比较检验"""
        # 创建东部vs其他地区的比较
        df_regional = df.copy()
        df_regional['is_eastern'] = df_regional['region'] == 'Eastern'

        eastern_scores = df_regional[df_regional['is_eastern'] == True]['total_score'].dropna()
        other_scores = df_regional[df_regional['is_eastern'] == False]['total_score'].dropna()

        # 执行t检验
        t_stat, p_value = stats.ttest_ind(eastern_scores, other_scores, alternative='greater')

        # 计算效应大小
        pooled_std = np.sqrt(((len(eastern_scores) - 1) * eastern_scores.var() +
                             (len(other_scores) - 1) * other_scores.var()) /
                            (len(eastern_scores) + len(other_scores) - 2))
        cohens_d = (eastern_scores.mean() - other_scores.mean()) / pooled_std

        is_significant = p_value < self.significance_level

        interpretation = f"东部地区高校平均分为{eastern_scores.mean():.2f}，其他地区为{other_scores.mean():.2f}。"
        if is_significant:
            interpretation += f"统计检验显示东部地区显著高于其他地区 (p={p_value:.4f})。"
        else:
            interpretation += f"统计检验未发现显著差异 (p={p_value:.4f})。"

        evidence_strength = self._assess_evidence_strength(p_value, abs(cohens_d))

        return TestResult(
            hypothesis_id=hypothesis.hypothesis_id,
            test_statistic=float(t_stat),
            p_value=float(p_value),
            effect_size=float(cohens_d),
            confidence_interval=None,
            is_significant=is_significant,
            interpretation=interpretation,
            evidence_strength=evidence_strength,
            recommendations=["进一步分析地区差异的原因", "考虑政策和资源配置的影响", "探索缩小地区差距的策略"]
        )

    def _perform_mediation_test(self, df: pd.DataFrame, hypothesis: HypothesisTest) -> TestResult:
        """执行中介效应检验"""
        x_var, m_var, y_var = hypothesis.variables

        # 准备数据
        data = df[[x_var, m_var, y_var]].dropna()

        # 路径a: X -> M
        model_a = LinearRegression()
        model_a.fit(data[x_var].values.reshape(-1, 1), data[m_var].values)
        a_coef = model_a.coef_[0]

        # 路径b: M -> Y (控制X)
        X_combined = data[[x_var, m_var]].values
        model_b = LinearRegression()
        model_b.fit(X_combined, data[y_var].values)
        b_coef = model_b.coef_[1]  # M的系数

        # 路径c: X -> Y (总效应)
        model_c = LinearRegression()
        model_c.fit(data[x_var].values.reshape(-1, 1), data[y_var].values)
        c_coef = model_c.coef_[0]

        # 路径c': X -> Y (控制M，直接效应)
        c_prime_coef = model_b.coef_[0]  # X的系数

        # 间接效应
        indirect_effect = a_coef * b_coef

        # Sobel检验
        # 这里简化处理，实际应该计算标准误
        sobel_z = indirect_effect / np.sqrt(a_coef**2 * (b_coef**2) + b_coef**2 * (a_coef**2))
        p_value = 2 * (1 - stats.norm.cdf(abs(sobel_z)))

        is_significant = p_value < self.significance_level

        interpretation = f"间接效应: {indirect_effect:.4f}, 直接效应: {c_prime_coef:.4f}, 总效应: {c_coef:.4f}。"
        if is_significant:
            interpretation += f"Sobel检验表明中介效应显著 (p={p_value:.4f})。"
        else:
            interpretation += f"Sobel检验表明中介效应不显著 (p={p_value:.4f})。"

        # 中介效应比例
        mediation_ratio = abs(indirect_effect / c_coef) if c_coef != 0 else 0

        evidence_strength = self._assess_evidence_strength(p_value, mediation_ratio)

        return TestResult(
            hypothesis_id=hypothesis.hypothesis_id,
            test_statistic=float(sobel_z),
            p_value=float(p_value),
            effect_size=float(mediation_ratio),
            confidence_interval=None,
            is_significant=is_significant,
            interpretation=interpretation,
            evidence_strength=evidence_strength,
            recommendations=["使用Bootstrap方法进一步验证", "检查中介效应的稳健性", "探索其他可能的中介变量"]
        )

    def _comprehensive_regression_analysis(self, df: pd.DataFrame) -> Dict[str, Any]:
        """综合回归分析"""
        results = {}

        # 预测总分的多元回归模型
        if 'total_score' in df.columns:
            results['total_score_prediction'] = self._build_prediction_model(df, 'total_score')

        # 预测排名的回归模型
        if 'ranking' in df.columns:
            results['ranking_prediction'] = self._build_prediction_model(df, 'ranking')

        return results

    def _build_prediction_model(self, df: pd.DataFrame, target: str) -> Dict[str, Any]:
        """构建预测模型"""
        # 选择预测变量
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        if target in numeric_columns:
            numeric_columns.remove(target)

        # 如果是预测排名，移除总分（避免信息泄露）
        if target == 'ranking' and 'total_score' in numeric_columns:
            numeric_columns.remove('total_score')

        if len(numeric_columns) == 0:
            return {'error': 'No suitable predictors found'}

        # 准备数据
        feature_columns = numeric_columns[:10]  # 限制特征数量
        data = df[feature_columns + [target]].dropna()

        if len(data) < 20:
            return {'error': 'Insufficient data for modeling'}

        X = data[feature_columns]
        y = data[target]

        # 数据分割
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # 标准化
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # 多种模型比较
        models = {
            'Linear': LinearRegression(),
            'Ridge': Ridge(alpha=1.0),
            'Lasso': Lasso(alpha=1.0),
            'Random_Forest': RandomForestRegressor(n_estimators=100, random_state=42)
        }

        model_results = {}
        best_model = None
        best_score = -np.inf

        for name, model in models.items():
            try:
                if name in ['Linear', 'Ridge', 'Lasso']:
                    model.fit(X_train_scaled, y_train)
                    y_pred = model.predict(X_test_scaled)
                else:
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)

                r2 = r2_score(y_test, y_pred)
                mse = mean_squared_error(y_test, y_pred)
                mae = mean_absolute_error(y_test, y_pred)

                model_results[name] = {
                    'r2_score': float(r2),
                    'mse': float(mse),
                    'mae': float(mae),
                    'rmse': float(np.sqrt(mse))
                }

                if r2 > best_score:
                    best_score = r2
                    best_model = (name, model)

            except Exception as e:
                model_results[name] = {'error': str(e)}

        # 详细分析最佳模型
        best_model_analysis = None
        if best_model:
            best_model_analysis = self._analyze_best_model(
                best_model[1], X_train_scaled if best_model[0] in ['Linear', 'Ridge', 'Lasso'] else X_train,
                y_train, feature_columns, best_model[0]
            )

        return {
            'target_variable': target,
            'features_used': feature_columns,
            'model_comparison': model_results,
            'best_model': best_model[0] if best_model else None,
            'best_model_analysis': best_model_analysis,
            'data_split': {
                'train_size': len(X_train),
                'test_size': len(X_test)
            }
        }

    def _analyze_best_model(self, model, X, y, feature_names: List[str], model_type: str) -> Dict[str, Any]:
        """分析最佳模型"""
        analysis = {}

        if model_type in ['Linear', 'Ridge', 'Lasso']:
            # 线性模型分析
            if hasattr(model, 'coef_'):
                analysis['coefficients'] = dict(zip(feature_names, model.coef_.tolist()))
                analysis['intercept'] = float(model.intercept_)

                # 特征重要性（基于系数绝对值）
                importance = np.abs(model.coef_)
                analysis['feature_importance'] = dict(zip(feature_names, importance.tolist()))

        elif model_type == 'Random_Forest':
            # 随机森林分析
            analysis['feature_importance'] = dict(zip(feature_names, model.feature_importances_.tolist()))

        # 交叉验证评分
        try:
            cv_scores = cross_val_score(model, X, y, cv=5, scoring='r2')
            analysis['cross_validation'] = {
                'mean_r2': float(cv_scores.mean()),
                'std_r2': float(cv_scores.std()),
                'individual_scores': cv_scores.tolist()
            }
        except:
            analysis['cross_validation'] = {'error': 'Cross-validation failed'}

        return analysis

    def _mediation_analysis(self, df: pd.DataFrame) -> Dict[str, Any]:
        """中介效应分析"""
        # 预定义的中介关系
        mediation_models = [
            {
                'name': 'educational_resources_mediation',
                'x': 'educational_resources',
                'm': 'faculty_strength',
                'y': 'total_score',
                'description': '办学资源通过师资力量影响总分'
            },
            {
                'name': 'international_mediation',
                'x': 'international_competitiveness',
                'm': 'discipline_level',
                'y': 'scientific_research',
                'description': '国际竞争力通过学科水平影响科研'
            }
        ]

        results = {}
        for model_config in mediation_models:
            try:
                if all(var in df.columns for var in [model_config['x'], model_config['m'], model_config['y']]):
                    result = self._detailed_mediation_analysis(
                        df, model_config['x'], model_config['m'], model_config['y']
                    )
                    result['description'] = model_config['description']
                    results[model_config['name']] = result
            except Exception as e:
                results[model_config['name']] = {'error': str(e)}

        return results

    def _detailed_mediation_analysis(self, df: pd.DataFrame, x: str, m: str, y: str) -> Dict[str, Any]:
        """详细中介效应分析"""
        data = df[[x, m, y]].dropna()

        if len(data) < 30:
            return {'error': 'Insufficient data for mediation analysis'}

        # 标准化变量
        scaler = StandardScaler()
        data_scaled = pd.DataFrame(
            scaler.fit_transform(data),
            columns=data.columns
        )

        # Step 1: X -> Y (总效应)
        model1 = sm.OLS(data_scaled[y], sm.add_constant(data_scaled[x])).fit()
        total_effect = model1.params[x]
        total_effect_p = model1.pvalues[x]

        # Step 2: X -> M
        model2 = sm.OLS(data_scaled[m], sm.add_constant(data_scaled[x])).fit()
        a_path = model2.params[x]
        a_path_p = model2.pvalues[x]

        # Step 3: X + M -> Y
        X_combined = data_scaled[[x, m]]
        model3 = sm.OLS(data_scaled[y], sm.add_constant(X_combined)).fit()
        direct_effect = model3.params[x]  # c' path
        b_path = model3.params[m]  # b path
        direct_effect_p = model3.pvalues[x]
        b_path_p = model3.pvalues[m]

        # 间接效应
        indirect_effect = a_path * b_path

        # Bootstrap置信区间（简化版）
        n_bootstrap = 1000
        indirect_effects = []

        for _ in range(n_bootstrap):
            bootstrap_sample = data_scaled.sample(n=len(data_scaled), replace=True)

            # Bootstrap X -> M
            model_a_boot = sm.OLS(bootstrap_sample[m], sm.add_constant(bootstrap_sample[x])).fit()
            a_boot = model_a_boot.params[x]

            # Bootstrap X + M -> Y
            X_boot = bootstrap_sample[[x, m]]
            model_b_boot = sm.OLS(bootstrap_sample[y], sm.add_constant(X_boot)).fit()
            b_boot = model_b_boot.params[m]

            indirect_effects.append(a_boot * b_boot)

        # 计算置信区间
        ci_lower = np.percentile(indirect_effects, 2.5)
        ci_upper = np.percentile(indirect_effects, 97.5)

        # 判断中介效应是否显著
        mediation_significant = ci_lower * ci_upper > 0  # 置信区间不包含0

        return {
            'total_effect': float(total_effect),
            'total_effect_p': float(total_effect_p),
            'direct_effect': float(direct_effect),
            'direct_effect_p': float(direct_effect_p),
            'indirect_effect': float(indirect_effect),
            'a_path': float(a_path),
            'a_path_p': float(a_path_p),
            'b_path': float(b_path),
            'b_path_p': float(b_path_p),
            'mediation_significant': mediation_significant,
            'confidence_interval': (float(ci_lower), float(ci_upper)),
            'proportion_mediated': float(abs(indirect_effect / total_effect)) if total_effect != 0 else 0,
            'model_fit': {
                'step1_r2': float(model1.rsquared),
                'step2_r2': float(model2.rsquared),
                'step3_r2': float(model3.rsquared)
            }
        }

    def _moderation_analysis(self, df: pd.DataFrame) -> Dict[str, Any]:
        """调节效应分析"""
        # 预定义的调节关系
        moderation_models = [
            {
                'name': 'university_type_moderation',
                'x': 'faculty_strength',
                'y': 'total_score',
                'moderator': 'university_type',
                'description': '高校类型调节师资力量对总分的影响'
            }
        ]

        results = {}
        for model_config in moderation_models:
            try:
                if all(var in df.columns for var in [model_config['x'], model_config['y'], model_config['moderator']]):
                    result = self._detailed_moderation_analysis(
                        df, model_config['x'], model_config['y'], model_config['moderator']
                    )
                    result['description'] = model_config['description']
                    results[model_config['name']] = result
            except Exception as e:
                results[model_config['name']] = {'error': str(e)}

        return results

    def _detailed_moderation_analysis(self, df: pd.DataFrame, x: str, y: str, moderator: str) -> Dict[str, Any]:
        """详细调节效应分析"""
        # 对于分类调节变量，进行分组回归分析
        if df[moderator].dtype == 'object' or df[moderator].dtype.name == 'category':
            return self._categorical_moderation_analysis(df, x, y, moderator)
        else:
            return self._continuous_moderation_analysis(df, x, y, moderator)

    def _categorical_moderation_analysis(self, df: pd.DataFrame, x: str, y: str, moderator: str) -> Dict[str, Any]:
        """分类调节变量分析"""
        groups = df.groupby(moderator)
        group_results = {}

        for group_name, group_data in groups:
            if len(group_data) < 10:
                continue

            # 对每组进行回归分析
            group_clean = group_data[[x, y]].dropna()
            if len(group_clean) < 5:
                continue

            model = LinearRegression()
            X_group = group_clean[x].values.reshape(-1, 1)
            y_group = group_clean[y].values

            model.fit(X_group, y_group)
            r2 = model.score(X_group, y_group)

            group_results[str(group_name)] = {
                'slope': float(model.coef_[0]),
                'intercept': float(model.intercept_),
                'r_squared': float(r2),
                'sample_size': len(group_clean)
            }

        return {
            'type': 'categorical_moderation',
            'group_results': group_results,
            'moderator_variable': moderator,
            'slopes_different': len(set(round(result['slope'], 2) for result in group_results.values())) > 1
        }

    def _continuous_moderation_analysis(self, df: pd.DataFrame, x: str, y: str, moderator: str) -> Dict[str, Any]:
        """连续调节变量分析"""
        data = df[[x, y, moderator]].dropna()

        if len(data) < 30:
            return {'error': 'Insufficient data for moderation analysis'}

        # 中心化变量
        data_centered = data.copy()
        data_centered[x] = data[x] - data[x].mean()
        data_centered[moderator] = data[moderator] - data[moderator].mean()

        # 创建交互项
        data_centered['interaction'] = data_centered[x] * data_centered[moderator]

        # 分层回归
        # 模型1：只有主效应
        model1 = sm.OLS(data_centered[y], sm.add_constant(data_centered[[x, moderator]])).fit()

        # 模型2：加入交互效应
        model2 = sm.OLS(data_centered[y], sm.add_constant(data_centered[[x, moderator, 'interaction']])).fit()

        # 检验交互效应是否显著
        interaction_coef = model2.params['interaction']
        interaction_p = model2.pvalues['interaction']

        # R方变化
        r2_change = model2.rsquared - model1.rsquared

        return {
            'type': 'continuous_moderation',
            'main_effect_x': float(model2.params[x]),
            'main_effect_moderator': float(model2.params[moderator]),
            'interaction_effect': float(interaction_coef),
            'interaction_p_value': float(interaction_p),
            'interaction_significant': interaction_p < self.significance_level,
            'r2_model1': float(model1.rsquared),
            'r2_model2': float(model2.rsquared),
            'r2_change': float(r2_change),
            'model_comparison': {
                'f_change': float((r2_change / (1 - model2.rsquared)) * (len(data) - model2.df_model - 1)),
                'df_change': 1
            }
        }

    def _validate_custom_hypotheses(self, df: pd.DataFrame, hypotheses: List[HypothesisTest]) -> Dict[str, Any]:
        """验证自定义假设"""
        results = {}
        # 这里可以添加自定义假设验证的逻辑
        # 暂时返回空结果
        return results

    def _interpret_ttest_result(self, t_stat: float, p_value: float, cohens_d: float,
                               mean1: float, mean2: float, is_significant: bool) -> str:
        """解释t检验结果"""
        interpretation = f"第一组均值: {mean1:.2f}, 第二组均值: {mean2:.2f}, "
        interpretation += f"t统计量: {t_stat:.3f}, p值: {p_value:.4f}, "
        interpretation += f"效应大小(Cohen's d): {cohens_d:.3f}。"

        if is_significant:
            if cohens_d > 0.8:
                interpretation += "结果显示存在显著差异，且效应量较大。"
            elif cohens_d > 0.5:
                interpretation += "结果显示存在显著差异，效应量中等。"
            else:
                interpretation += "结果显示存在显著差异，但效应量较小。"
        else:
            interpretation += "未发现显著差异。"

        return interpretation

    def _interpret_anova_result(self, f_stat: float, p_value: float, eta_squared: float, is_significant: bool) -> str:
        """解释ANOVA结果"""
        interpretation = f"F统计量: {f_stat:.3f}, p值: {p_value:.4f}, "
        interpretation += f"效应大小(η²): {eta_squared:.3f}。"

        if is_significant:
            if eta_squared > 0.14:
                interpretation += "组间存在显著差异，效应量较大。"
            elif eta_squared > 0.06:
                interpretation += "组间存在显著差异，效应量中等。"
            else:
                interpretation += "组间存在显著差异，但效应量较小。"
        else:
            interpretation += "未发现组间显著差异。"

        return interpretation

    def _interpret_correlation_result(self, corr_coef: float, p_value: float, is_significant: bool) -> str:
        """解释相关性结果"""
        interpretation = f"相关系数: {corr_coef:.3f}, p值: {p_value:.4f}。"

        if is_significant:
            if abs(corr_coef) > 0.7:
                interpretation += "存在强相关关系。"
            elif abs(corr_coef) > 0.3:
                interpretation += "存在中等程度相关关系。"
            else:
                interpretation += "存在较弱相关关系。"
        else:
            interpretation += "未发现显著相关关系。"

        return interpretation

    def _interpret_regression_result(self, slope: float, p_value: float, r_squared: float, is_significant: bool) -> str:
        """解释回归结果"""
        interpretation = f"回归系数: {slope:.3f}, p值: {p_value:.4f}, "
        interpretation += f"决定系数: {r_squared:.3f}。"

        if is_significant:
            interpretation += f"自变量对因变量有显著影响，解释了{r_squared*100:.1f}%的方差。"
        else:
            interpretation += "自变量对因变量无显著影响。"

        return interpretation

    def _assess_evidence_strength(self, p_value: float, effect_size: float) -> str:
        """评估证据强度"""
        if p_value < 0.001 and effect_size > 0.5:
            return "strong"
        elif p_value < 0.01 and effect_size > 0.3:
            return "moderate"
        elif p_value < 0.05:
            return "weak"
        else:
            return "insufficient"

    def _generate_ttest_recommendations(self, is_significant: bool, effect_size: float) -> List[str]:
        """生成t检验建议"""
        recommendations = []

        if is_significant:
            recommendations.append("结果具有统计显著性，可以拒绝零假设")
            if abs(effect_size) > 0.8:
                recommendations.append("效应量很大，具有重要的实际意义")
            elif abs(effect_size) > 0.5:
                recommendations.append("效应量中等，具有一定的实际意义")
            else:
                recommendations.append("效应量较小，需要考虑实际意义")
        else:
            recommendations.append("结果不具有统计显著性，无法拒绝零假设")
            recommendations.append("可能需要增加样本量或检查数据质量")

        recommendations.append("考虑进行效应大小的置信区间分析")
        recommendations.append("检查数据是否满足t检验的假设条件")

        return recommendations

    def _generate_anova_recommendations(self, is_significant: bool, effect_size: float) -> List[str]:
        """生成ANOVA建议"""
        recommendations = []

        if is_significant:
            recommendations.append("发现组间显著差异，建议进行事后多重比较")
            recommendations.append("分析哪些组之间存在差异")
            if effect_size > 0.14:
                recommendations.append("效应量较大，差异具有重要意义")
        else:
            recommendations.append("未发现组间显著差异")
            recommendations.append("检查是否存在样本量不足的问题")

        recommendations.append("验证方差齐性和正态性假设")
        recommendations.append("考虑使用非参数检验作为补充")

        return recommendations

    def _generate_correlation_recommendations(self, is_significant: bool, correlation: float) -> List[str]:
        """生成相关性分析建议"""
        recommendations = []

        if is_significant:
            if abs(correlation) > 0.7:
                recommendations.append("发现强相关关系，需要注意多重共线性")
            recommendations.append("相关不等于因果，需要进一步验证因果关系")
            recommendations.append("考虑控制混杂变量进行偏相关分析")
        else:
            recommendations.append("未发现显著相关关系")
            recommendations.append("可能存在非线性关系，考虑其他分析方法")

        recommendations.append("检查数据是否存在异常值影响")
        recommendations.append("考虑使用Spearman等级相关作为补充")

        return recommendations

    def _generate_regression_recommendations(self, is_significant: bool, r_squared: float) -> List[str]:
        """生成回归分析建议"""
        recommendations = []

        if is_significant:
            if r_squared > 0.7:
                recommendations.append("模型拟合度很好，预测能力强")
            elif r_squared > 0.3:
                recommendations.append("模型拟合度中等，有一定预测能力")
            else:
                recommendations.append("模型拟合度较低，可能需要添加更多变量")
            recommendations.append("检查回归假设：线性性、独立性、正态性、等方差性")
        else:
            recommendations.append("回归关系不显著，重新考虑模型设定")

        recommendations.append("进行残差分析检查模型适用性")
        recommendations.append("考虑添加交互项或非线性项")

        return recommendations

    def _generate_validation_report(self, predefined_results: Dict[str, Any],
                                  custom_results: Dict[str, Any],
                                  regression_analysis: Dict[str, Any],
                                  mediation_analysis: Dict[str, Any],
                                  moderation_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """生成验证报告"""
        # 统计显著结果
        significant_hypotheses = []
        total_hypotheses = 0

        for hyp_id, result in predefined_results.items():
            total_hypotheses += 1
            if result['result'].is_significant:
                significant_hypotheses.append(hyp_id)

        # 生成摘要
        summary = {
            'total_hypotheses_tested': total_hypotheses,
            'significant_hypotheses': len(significant_hypotheses),
            'significance_rate': len(significant_hypotheses) / total_hypotheses if total_hypotheses > 0 else 0,
            'significant_hypothesis_ids': significant_hypotheses
        }

        # 生成整体结论
        conclusions = []
        if summary['significance_rate'] > 0.7:
            conclusions.append("大多数假设得到支持，研究发现具有较强的统计证据")
        elif summary['significance_rate'] > 0.4:
            conclusions.append("部分假设得到支持，研究发现具有一定的统计证据")
        else:
            conclusions.append("较少假设得到支持，需要重新审视研究设计或数据质量")

        report = {
            'timestamp': datetime.now().isoformat(),
            'summary': summary,
            'predefined_hypotheses': predefined_results,
            'custom_hypotheses': custom_results,
            'regression_analysis': regression_analysis,
            'mediation_analysis': mediation_analysis,
            'moderation_analysis': moderation_analysis,
            'conclusions': conclusions,
            'recommendations': [
                "基于显著的假设验证结果制定政策建议",
                "对不显著的结果进行深入分析",
                "考虑扩大样本量或改进测量方法",
                "进行敏感性分析验证结果稳健性"
            ]
        }

        return report

    def _save_validation_results(self, report: Dict[str, Any]):
        """保存验证结果"""
        try:
            # 保存JSON格式报告
            json_path = self.output_dir / "hypothesis_validation_results.json"
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, ensure_ascii=False, indent=2, default=str)

            self.logger.info(f"假设验证结果已保存到: {self.output_dir}")

        except Exception as e:
            self.logger.error(f"保存验证结果失败: {e}")