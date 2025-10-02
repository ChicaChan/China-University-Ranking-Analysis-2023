#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据预处理模块
===============

提供数据加载、清洗、标准化和预处理功能，专门针对大学排名数据进行优化。

主要功能:
- 数据加载和格式检查
- 缺失值处理
- 异常值检测和处理
- 数据类型转换和标准化
- 特征工程

作者: Claude Data Analysis Assistant
创建时间: 2025-10-02
版本: 1.0.0
"""

import pandas as pd
import numpy as np
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
import re
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer, KNNImputer
import logging

warnings.filterwarnings('ignore')


class DataPreprocessor:
    """
    数据预处理器

    提供全面的数据预处理功能，包括数据加载、清洗、
    标准化和特征工程。

    Attributes:
        output_dir (Path): 输出目录
        logger (logging.Logger): 日志记录器
        scaler (sklearn.preprocessing): 数据标准化器
        imputer (sklearn.impute): 缺失值填充器
    """

    def __init__(self, output_dir: Union[str, Path], logger: Optional[logging.Logger] = None):
        """
        初始化数据预处理器

        Args:
            output_dir (Union[str, Path]): 输出目录
            logger (Optional[logging.Logger]): 日志记录器
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.logger = logger or self._setup_logger()

        # 预处理组件
        self.scaler: Optional[Any] = None
        self.imputer: Optional[Any] = None

        # 数据映射
        self.column_mappings = self._get_column_mappings()
        self.value_mappings = self._get_value_mappings()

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

    def _get_column_mappings(self) -> Dict[str, str]:
        """获取列名映射"""
        return {
            '排名': 'ranking',
            '学校名称': 'university_name',
            '省市': 'province',
            '学校类型': 'university_type',
            '是否双一流': 'is_double_first_class',
            '是否985': 'is_985',
            '是否211': 'is_211',
            '总分': 'total_score',
            '办学层次': 'educational_level',
            '人才培养': 'talent_development',
            '办学资源': 'educational_resources',
            '国际竞争': 'international_competitiveness',
            '学科水平': 'discipline_level',
            '师资力量': 'faculty_strength',
            '服务社会': 'social_service',
            '科学研究': 'scientific_research',
            '重大项目': 'major_projects',
            '高端人才': 'high_end_talents'
        }

    def _get_value_mappings(self) -> Dict[str, Dict[str, Any]]:
        """获取值映射"""
        return {
            'is_double_first_class': {'双一流': True, '非双一流': False, '': False},
            'is_985': {'985': True, '非985': False, '': False},
            'is_211': {'211': True, '非211': False, '': False},
            'university_type': {
                '综合': 'comprehensive',
                '理工': 'science_engineering',
                '师范': 'normal',
                '农业': 'agriculture',
                '医药': 'medicine',
                '财经': 'finance_economics',
                '政法': 'politics_law',
                '艺术': 'arts',
                '体育': 'sports',
                '民族': 'ethnic',
                '语言': 'language',
                '军事': 'military'
            }
        }

    def load_data(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """
        加载数据文件

        Args:
            file_path (Union[str, Path]): 数据文件路径

        Returns:
            pd.DataFrame: 加载的数据

        Raises:
            FileNotFoundError: 文件不存在
            ValueError: 文件格式不支持或数据格式错误
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"数据文件不存在: {file_path}")

        try:
            # 根据文件扩展名选择加载方法
            if file_path.suffix.lower() == '.csv':
                # 尝试不同的编码
                encodings = ['utf-8', 'gbk', 'gb2312', 'utf-8-sig']
                df = None

                for encoding in encodings:
                    try:
                        df = pd.read_csv(file_path, encoding=encoding)
                        self.logger.info(f"使用 {encoding} 编码成功加载CSV文件")
                        break
                    except UnicodeDecodeError:
                        continue

                if df is None:
                    raise ValueError("无法使用任何编码读取CSV文件")

            elif file_path.suffix.lower() in ['.xlsx', '.xls']:
                df = pd.read_excel(file_path)
                self.logger.info("成功加载Excel文件")

            elif file_path.suffix.lower() == '.json':
                df = pd.read_json(file_path)
                self.logger.info("成功加载JSON文件")

            else:
                raise ValueError(f"不支持的文件格式: {file_path.suffix}")

            # 基础数据验证
            if df.empty:
                raise ValueError("数据文件为空")

            self.logger.info(f"数据加载成功: {df.shape[0]} 行, {df.shape[1]} 列")

            # 保存原始数据副本
            self._save_data(df, "raw_data.csv")

            return df

        except Exception as e:
            self.logger.error(f"数据加载失败: {e}")
            raise

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        数据清洗

        Args:
            df (pd.DataFrame): 原始数据

        Returns:
            pd.DataFrame: 清洗后的数据
        """
        df_clean = df.copy()

        self.logger.info("开始数据清洗...")

        # 1. 清理列名
        df_clean = self._clean_column_names(df_clean)

        # 2. 标准化列名（如果有映射）
        df_clean = self._standardize_column_names(df_clean)

        # 3. 清理数据值
        df_clean = self._clean_data_values(df_clean)

        # 4. 处理数据类型
        df_clean = self._convert_data_types(df_clean)

        # 5. 清理异常值
        df_clean = self._clean_outliers(df_clean)

        self.logger.info("数据清洗完成")

        # 保存清洗后的数据
        self._save_data(df_clean, "cleaned_data.csv")

        return df_clean

    def _clean_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """清理列名"""
        df_clean = df.copy()

        # 移除列名中的空格和特殊字符
        df_clean.columns = df_clean.columns.str.strip()

        # 移除BOM字符（如果存在）
        df_clean.columns = [col.replace('\ufeff', '') for col in df_clean.columns]

        return df_clean

    def _standardize_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """标准化列名"""
        df_clean = df.copy()

        # 使用列名映射
        for chinese_name, english_name in self.column_mappings.items():
            if chinese_name in df_clean.columns:
                df_clean = df_clean.rename(columns={chinese_name: english_name})

        return df_clean

    def _clean_data_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """清理数据值"""
        df_clean = df.copy()

        # 清理字符串列
        string_columns = df_clean.select_dtypes(include=['object']).columns

        for col in string_columns:
            if col in df_clean.columns:
                # 移除前后空格
                df_clean[col] = df_clean[col].astype(str).str.strip()

                # 处理空字符串
                df_clean[col] = df_clean[col].replace(['', 'nan', 'None', 'null'], np.nan)

        # 清理数值列
        numeric_columns = df_clean.select_dtypes(include=[np.number]).columns

        for col in numeric_columns:
            if col in df_clean.columns:
                # 处理无穷大值
                df_clean[col] = df_clean[col].replace([np.inf, -np.inf], np.nan)

        return df_clean

    def _convert_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """转换数据类型"""
        df_clean = df.copy()

        # 转换布尔类型列
        boolean_columns = ['is_double_first_class', 'is_985', 'is_211']
        for col in boolean_columns:
            if col in df_clean.columns:
                df_clean[col] = self._convert_to_boolean(df_clean[col])

        # 转换数值类型列
        numeric_columns = [
            'ranking', 'total_score', 'educational_level', 'talent_development',
            'educational_resources', 'international_competitiveness', 'discipline_level',
            'faculty_strength', 'social_service', 'scientific_research',
            'major_projects', 'high_end_talents'
        ]

        for col in numeric_columns:
            if col in df_clean.columns:
                df_clean[col] = self._convert_to_numeric(df_clean[col])

        # 转换分类类型列
        categorical_columns = ['province', 'university_type']
        for col in categorical_columns:
            if col in df_clean.columns:
                df_clean[col] = df_clean[col].astype('category')

        return df_clean

    def _convert_to_boolean(self, series: pd.Series) -> pd.Series:
        """转换为布尔类型"""
        # 根据值映射转换
        if series.name in self.value_mappings:
            mapping = self.value_mappings[series.name]
            return series.map(mapping).fillna(False)

        # 通用布尔转换
        return series.map({
            '是': True, '否': False, 'True': True, 'False': False,
            '1': True, '0': False, 1: True, 0: False
        }).fillna(False)

    def _convert_to_numeric(self, series: pd.Series) -> pd.Series:
        """转换为数值类型"""
        try:
            # 尝试直接转换
            return pd.to_numeric(series, errors='coerce')
        except:
            # 如果失败，先清理字符串
            if series.dtype == 'object':
                # 移除非数字字符（保留小数点和负号）
                cleaned = series.astype(str).str.replace(r'[^\d.-]', '', regex=True)
                return pd.to_numeric(cleaned, errors='coerce')
            return series

    def _clean_outliers(self, df: pd.DataFrame, method: str = 'iqr') -> pd.DataFrame:
        """清理异常值"""
        df_clean = df.copy()

        numeric_columns = df_clean.select_dtypes(include=[np.number]).columns

        for col in numeric_columns:
            if col in df_clean.columns and col != 'ranking':  # 排名列不清理异常值
                df_clean[col] = self._detect_and_handle_outliers(
                    df_clean[col], method=method
                )

        return df_clean

    def _detect_and_handle_outliers(self, series: pd.Series, method: str = 'iqr') -> pd.Series:
        """检测和处理异常值"""
        if method == 'iqr':
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            # 使用边界值替换异常值
            series_clean = series.clip(lower=lower_bound, upper=upper_bound)

        elif method == 'zscore':
            z_scores = np.abs((series - series.mean()) / series.std())
            threshold = 3
            series_clean = series.mask(z_scores > threshold, series.median())

        elif method == 'percentile':
            lower_percentile = series.quantile(0.01)
            upper_percentile = series.quantile(0.99)
            series_clean = series.clip(lower=lower_percentile, upper=upper_percentile)

        else:
            series_clean = series

        return series_clean

    def handle_missing_values(self, df: pd.DataFrame, strategy: str = 'auto') -> pd.DataFrame:
        """
        处理缺失值

        Args:
            df (pd.DataFrame): 输入数据
            strategy (str): 处理策略 ('auto', 'drop', 'mean', 'median', 'mode', 'knn')

        Returns:
            pd.DataFrame: 处理后的数据
        """
        df_filled = df.copy()

        self.logger.info(f"开始处理缺失值，策略: {strategy}")

        # 计算缺失值统计
        missing_stats = df_filled.isnull().sum()
        missing_percent = (missing_stats / len(df_filled)) * 100

        self.logger.info(f"缺失值统计:\n{missing_stats[missing_stats > 0]}")

        if strategy == 'auto':
            # 自动选择策略
            df_filled = self._auto_handle_missing_values(df_filled)

        elif strategy == 'drop':
            # 删除有缺失值的行
            df_filled = df_filled.dropna()

        elif strategy in ['mean', 'median', 'most_frequent']:
            # 使用SimpleImputer
            numeric_columns = df_filled.select_dtypes(include=[np.number]).columns
            categorical_columns = df_filled.select_dtypes(include=['object', 'category']).columns

            if len(numeric_columns) > 0:
                num_strategy = 'mean' if strategy == 'mean' else 'median'
                num_imputer = SimpleImputer(strategy=num_strategy)
                df_filled[numeric_columns] = num_imputer.fit_transform(df_filled[numeric_columns])

            if len(categorical_columns) > 0:
                cat_imputer = SimpleImputer(strategy='most_frequent')
                df_filled[categorical_columns] = cat_imputer.fit_transform(df_filled[categorical_columns])

        elif strategy == 'knn':
            # 使用KNN填充
            numeric_columns = df_filled.select_dtypes(include=[np.number]).columns

            if len(numeric_columns) > 0:
                knn_imputer = KNNImputer(n_neighbors=5)
                df_filled[numeric_columns] = knn_imputer.fit_transform(df_filled[numeric_columns])

        self.logger.info("缺失值处理完成")

        # 保存处理后的数据
        self._save_data(df_filled, "missing_values_handled.csv")

        return df_filled

    def _auto_handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """自动处理缺失值"""
        df_filled = df.copy()

        for col in df_filled.columns:
            missing_percent = (df_filled[col].isnull().sum() / len(df_filled)) * 100

            if missing_percent == 0:
                continue

            elif missing_percent > 50:
                # 缺失值过多，考虑删除列
                self.logger.warning(f"列 {col} 缺失值过多 ({missing_percent:.1f}%)，保留但标记")

            elif df_filled[col].dtype in [np.number]:
                # 数值列使用中位数填充
                df_filled[col] = df_filled[col].fillna(df_filled[col].median())

            elif df_filled[col].dtype in ['object', 'category']:
                # 分类列使用众数填充
                df_filled[col] = df_filled[col].fillna(df_filled[col].mode().iloc[0] if not df_filled[col].mode().empty else 'Unknown')

        return df_filled

    def normalize_data(self, df: pd.DataFrame, method: str = 'standard') -> pd.DataFrame:
        """
        数据标准化

        Args:
            df (pd.DataFrame): 输入数据
            method (str): 标准化方法 ('standard', 'minmax', 'robust')

        Returns:
            pd.DataFrame: 标准化后的数据
        """
        df_normalized = df.copy()

        self.logger.info(f"开始数据标准化，方法: {method}")

        # 选择数值列（排除排名列）
        numeric_columns = df_normalized.select_dtypes(include=[np.number]).columns
        numeric_columns = [col for col in numeric_columns if col != 'ranking']

        if len(numeric_columns) == 0:
            self.logger.warning("没有找到需要标准化的数值列")
            return df_normalized

        # 选择标准化器
        if method == 'standard':
            self.scaler = StandardScaler()
        elif method == 'minmax':
            self.scaler = MinMaxScaler()
        elif method == 'robust':
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"不支持的标准化方法: {method}")

        # 执行标准化
        df_normalized[numeric_columns] = self.scaler.fit_transform(df_normalized[numeric_columns])

        self.logger.info("数据标准化完成")

        # 保存标准化后的数据
        self._save_data(df_normalized, "normalized_data.csv")

        return df_normalized

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        特征工程

        Args:
            df (pd.DataFrame): 输入数据

        Returns:
            pd.DataFrame: 添加特征后的数据
        """
        df_features = df.copy()

        self.logger.info("开始特征工程...")

        # 1. 创建综合指标
        df_features = self._create_composite_indicators(df_features)

        # 2. 创建分类特征
        df_features = self._create_categorical_features(df_features)

        # 3. 创建比例特征
        df_features = self._create_ratio_features(df_features)

        # 4. 创建等级特征
        df_features = self._create_ranking_features(df_features)

        self.logger.info("特征工程完成")

        # 保存特征工程后的数据
        self._save_data(df_features, "engineered_features.csv")

        return df_features

    def _create_composite_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """创建综合指标"""
        df_comp = df.copy()

        # 教学质量综合指标
        if all(col in df_comp.columns for col in ['talent_development', 'educational_resources']):
            df_comp['teaching_quality_index'] = (
                df_comp['talent_development'] * 0.6 +
                df_comp['educational_resources'] * 0.4
            )

        # 科研实力综合指标
        if all(col in df_comp.columns for col in ['scientific_research', 'major_projects', 'high_end_talents']):
            df_comp['research_strength_index'] = (
                df_comp['scientific_research'] * 0.5 +
                df_comp['major_projects'] * 0.3 +
                df_comp['high_end_talents'] * 0.2
            )

        # 国际化水平
        if 'international_competitiveness' in df_comp.columns:
            df_comp['internationalization_level'] = df_comp['international_competitiveness']

        return df_comp

    def _create_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """创建分类特征"""
        df_cat = df.copy()

        # 高校等级分类
        if all(col in df_cat.columns for col in ['is_985', 'is_211', 'is_double_first_class']):
            def get_university_tier(row):
                if row['is_985']:
                    return 'T1_985'
                elif row['is_211']:
                    return 'T2_211'
                elif row['is_double_first_class']:
                    return 'T3_DoubleFirstClass'
                else:
                    return 'T4_Regular'

            df_cat['university_tier'] = df_cat.apply(get_university_tier, axis=1)

        # 排名分组
        if 'ranking' in df_cat.columns:
            df_cat['ranking_group'] = pd.cut(
                df_cat['ranking'],
                bins=[0, 10, 50, 100, 200, float('inf')],
                labels=['Top10', 'Top50', 'Top100', 'Top200', 'Others']
            )

        # 地区分类
        if 'province' in df_cat.columns:
            eastern_provinces = ['北京', '上海', '江苏', '浙江', '广东', '福建', '山东', '天津', '河北', '辽宁', '海南']
            central_provinces = ['山西', '安徽', '江西', '河南', '湖北', '湖南', '吉林', '黑龙江']
            western_provinces = ['内蒙古', '广西', '重庆', '四川', '贵州', '云南', '西藏', '陕西', '甘肃', '青海', '宁夏', '新疆']

            def get_region(province):
                if province in eastern_provinces:
                    return 'Eastern'
                elif province in central_provinces:
                    return 'Central'
                elif province in western_provinces:
                    return 'Western'
                else:
                    return 'Other'

            df_cat['region'] = df_cat['province'].apply(get_region)

        return df_cat

    def _create_ratio_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """创建比例特征"""
        df_ratio = df.copy()

        # 总分相关比例
        if 'total_score' in df_ratio.columns:
            score_columns = [
                'talent_development', 'educational_resources', 'international_competitiveness',
                'discipline_level', 'faculty_strength', 'social_service', 'scientific_research'
            ]

            for col in score_columns:
                if col in df_ratio.columns:
                    df_ratio[f'{col}_ratio'] = df_ratio[col] / df_ratio['total_score']

        return df_ratio

    def _create_ranking_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """创建排名特征"""
        df_rank = df.copy()

        # 各维度排名
        score_columns = [
            'total_score', 'talent_development', 'educational_resources',
            'international_competitiveness', 'discipline_level', 'faculty_strength',
            'social_service', 'scientific_research', 'major_projects', 'high_end_talents'
        ]

        for col in score_columns:
            if col in df_rank.columns:
                df_rank[f'{col}_rank'] = df_rank[col].rank(ascending=False, method='min')

        return df_rank

    def preprocess(self, df: pd.DataFrame,
                   handle_missing: bool = True,
                   normalize: bool = False,
                   create_features: bool = True,
                   outlier_method: str = 'iqr') -> pd.DataFrame:
        """
        完整预处理流程

        Args:
            df (pd.DataFrame): 原始数据
            handle_missing (bool): 是否处理缺失值
            normalize (bool): 是否标准化数据
            create_features (bool): 是否创建新特征
            outlier_method (str): 异常值处理方法

        Returns:
            pd.DataFrame: 预处理后的数据
        """
        self.logger.info("开始完整数据预处理流程...")

        # 1. 数据清洗
        df_processed = self.clean_data(df)

        # 2. 处理缺失值
        if handle_missing:
            df_processed = self.handle_missing_values(df_processed, strategy='auto')

        # 3. 特征工程
        if create_features:
            df_processed = self.create_features(df_processed)

        # 4. 数据标准化（可选）
        if normalize:
            df_processed = self.normalize_data(df_processed, method='standard')

        # 保存最终处理结果
        self._save_data(df_processed, "final_processed_data.csv")

        self.logger.info(f"数据预处理完成，最终数据形状: {df_processed.shape}")

        return df_processed

    def _save_data(self, df: pd.DataFrame, filename: str):
        """保存数据到文件"""
        try:
            output_path = self.output_dir / filename
            df.to_csv(output_path, index=False, encoding='utf-8-sig')
            self.logger.debug(f"数据已保存到: {output_path}")
        except Exception as e:
            self.logger.warning(f"保存数据失败: {e}")

    def get_preprocessing_summary(self, original_df: pd.DataFrame, processed_df: pd.DataFrame) -> Dict[str, Any]:
        """
        获取预处理摘要

        Args:
            original_df (pd.DataFrame): 原始数据
            processed_df (pd.DataFrame): 处理后数据

        Returns:
            Dict[str, Any]: 预处理摘要
        """
        return {
            "原始数据形状": original_df.shape,
            "处理后数据形状": processed_df.shape,
            "原始列数": len(original_df.columns),
            "处理后列数": len(processed_df.columns),
            "新增特征数": len(processed_df.columns) - len(original_df.columns),
            "原始缺失值": original_df.isnull().sum().sum(),
            "处理后缺失值": processed_df.isnull().sum().sum(),
            "数据类型分布": {
                "数值型": len(processed_df.select_dtypes(include=[np.number]).columns),
                "分类型": len(processed_df.select_dtypes(include=['object', 'category']).columns),
                "布尔型": len(processed_df.select_dtypes(include=[bool]).columns)
            }
        }