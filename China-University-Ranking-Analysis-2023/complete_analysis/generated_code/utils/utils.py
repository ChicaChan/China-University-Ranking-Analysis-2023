#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通用工具函数模块
================

提供数据分析过程中需要的各种工具函数和辅助类。

主要功能:
- 日志管理
- 结果管理
- 数据验证
- 配置管理
- 文件管理
- 统计辅助
- 绘图辅助

作者: Claude Data Analysis Assistant
创建时间: 2025-10-02
版本: 1.0.0
"""

import os
import sys
import logging
import json
import pickle
import yaml
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union, Callable
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass, asdict
import re

warnings.filterwarnings('ignore')


@dataclass
class AnalysisMetrics:
    """分析指标数据类"""
    start_time: datetime
    end_time: Optional[datetime] = None
    processing_time: Optional[float] = None
    memory_usage: Optional[float] = None
    data_shape: Optional[Tuple[int, int]] = None
    error_count: int = 0
    warning_count: int = 0


class AnalysisLogger:
    """
    分析日志管理器

    提供统一的日志管理功能，支持多级别日志记录、
    文件输出和格式化显示。

    Attributes:
        log_dir (Path): 日志目录
        verbose (bool): 是否详细输出
        logger (logging.Logger): 日志记录器
        metrics (AnalysisMetrics): 分析指标
    """

    def __init__(self, log_dir: Union[str, Path] = "logs", verbose: bool = True):
        """
        初始化日志管理器

        Args:
            log_dir (Union[str, Path]): 日志目录
            verbose (bool): 是否详细输出
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose

        # 创建日志记录器
        self.logger = self._setup_logger()

        # 初始化分析指标
        self.metrics = AnalysisMetrics(start_time=datetime.now())

    def _setup_logger(self) -> logging.Logger:
        """设置日志记录器"""
        # 创建日志记录器
        logger = logging.getLogger(f"analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        logger.setLevel(logging.DEBUG if self.verbose else logging.INFO)

        # 清除现有处理器
        logger.handlers.clear()

        # 创建格式化器
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        # 控制台处理器
        if self.verbose:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(logging.INFO)
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)

        # 文件处理器
        log_file = self.log_dir / f"analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        return logger

    def info(self, message: str):
        """记录信息日志"""
        self.logger.info(message)

    def warning(self, message: str):
        """记录警告日志"""
        self.logger.warning(message)
        self.metrics.warning_count += 1

    def error(self, message: str):
        """记录错误日志"""
        self.logger.error(message)
        self.metrics.error_count += 1

    def debug(self, message: str):
        """记录调试日志"""
        self.logger.debug(message)

    def log_step(self, step_name: str, details: Optional[Dict[str, Any]] = None):
        """记录分析步骤"""
        message = f"执行步骤: {step_name}"
        if details:
            message += f" - {details}"
        self.info(message)

    def log_data_info(self, df: pd.DataFrame, name: str = "数据"):
        """记录数据基本信息"""
        info = {
            "形状": df.shape,
            "内存使用": f"{df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB",
            "缺失值": df.isnull().sum().sum(),
            "数据类型": df.dtypes.value_counts().to_dict()
        }
        self.info(f"{name}信息: {info}")

        # 更新指标
        self.metrics.data_shape = df.shape
        self.metrics.memory_usage = df.memory_usage(deep=True).sum() / 1024 / 1024

    def log_performance(self, operation: str, execution_time: float):
        """记录性能指标"""
        self.info(f"性能指标 - {operation}: {execution_time:.4f} 秒")

    def finalize(self):
        """完成日志记录"""
        self.metrics.end_time = datetime.now()
        if self.metrics.start_time:
            self.metrics.processing_time = (
                self.metrics.end_time - self.metrics.start_time
            ).total_seconds()

        summary = {
            "总处理时间": f"{self.metrics.processing_time:.2f} 秒",
            "错误数量": self.metrics.error_count,
            "警告数量": self.metrics.warning_count,
            "数据形状": self.metrics.data_shape,
            "内存使用": f"{self.metrics.memory_usage:.2f} MB" if self.metrics.memory_usage else "未知"
        }

        self.info(f"分析完成 - {summary}")

    def get_metrics(self) -> Dict[str, Any]:
        """获取分析指标"""
        return asdict(self.metrics)


class ResultsManager:
    """
    结果管理器

    负责分析结果的存储、加载和管理。

    Attributes:
        output_dir (Path): 输出目录
        enable_cache (bool): 是否启用缓存
        logger (AnalysisLogger): 日志记录器
    """

    def __init__(self,
                 output_dir: Union[str, Path] = "results",
                 enable_cache: bool = True,
                 logger: Optional[AnalysisLogger] = None):
        """
        初始化结果管理器

        Args:
            output_dir (Union[str, Path]): 输出目录
            enable_cache (bool): 是否启用缓存
            logger (Optional[AnalysisLogger]): 日志记录器
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.enable_cache = enable_cache
        self.logger = logger

        # 创建子目录
        self.cache_dir = self.output_dir / "cache"
        self.exports_dir = self.output_dir / "exports"
        self.cache_dir.mkdir(exist_ok=True)
        self.exports_dir.mkdir(exist_ok=True)

    def save_results(self, results: Any, filename: str, format: str = 'json'):
        """
        保存分析结果

        Args:
            results (Any): 分析结果
            filename (str): 文件名
            format (str): 保存格式 ('json', 'pickle', 'csv', 'excel')
        """
        try:
            if format == 'json':
                file_path = self.output_dir / f"{filename}.json"
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(results, f, ensure_ascii=False, indent=2, default=str)

            elif format == 'pickle':
                file_path = self.output_dir / f"{filename}.pkl"
                with open(file_path, 'wb') as f:
                    pickle.dump(results, f)

            elif format == 'csv' and isinstance(results, pd.DataFrame):
                file_path = self.output_dir / f"{filename}.csv"
                results.to_csv(file_path, index=False, encoding='utf-8-sig')

            elif format == 'excel' and isinstance(results, pd.DataFrame):
                file_path = self.output_dir / f"{filename}.xlsx"
                results.to_excel(file_path, index=False)

            else:
                raise ValueError(f"不支持的格式: {format}")

            if self.logger:
                self.logger.info(f"结果已保存: {file_path}")

        except Exception as e:
            if self.logger:
                self.logger.error(f"保存结果失败: {e}")
            raise

    def load_results(self, filename: str, format: str = 'json') -> Any:
        """
        加载分析结果

        Args:
            filename (str): 文件名
            format (str): 文件格式

        Returns:
            Any: 加载的结果
        """
        try:
            if format == 'json':
                file_path = self.output_dir / f"{filename}.json"
                with open(file_path, 'r', encoding='utf-8') as f:
                    return json.load(f)

            elif format == 'pickle':
                file_path = self.output_dir / f"{filename}.pkl"
                with open(file_path, 'rb') as f:
                    return pickle.load(f)

            elif format == 'csv':
                file_path = self.output_dir / f"{filename}.csv"
                return pd.read_csv(file_path)

            elif format == 'excel':
                file_path = self.output_dir / f"{filename}.xlsx"
                return pd.read_excel(file_path)

            else:
                raise ValueError(f"不支持的格式: {format}")

        except Exception as e:
            if self.logger:
                self.logger.error(f"加载结果失败: {e}")
            raise

    def cache_result(self, key: str, value: Any):
        """缓存结果"""
        if not self.enable_cache:
            return

        try:
            cache_file = self.cache_dir / f"{key}.pkl"
            with open(cache_file, 'wb') as f:
                pickle.dump(value, f)

            if self.logger:
                self.logger.debug(f"结果已缓存: {key}")

        except Exception as e:
            if self.logger:
                self.logger.warning(f"缓存失败: {e}")

    def get_cached_result(self, key: str) -> Optional[Any]:
        """获取缓存结果"""
        if not self.enable_cache:
            return None

        try:
            cache_file = self.cache_dir / f"{key}.pkl"
            if cache_file.exists():
                with open(cache_file, 'rb') as f:
                    return pickle.load(f)

        except Exception as e:
            if self.logger:
                self.logger.warning(f"读取缓存失败: {e}")

        return None

    def clear_cache(self):
        """清除缓存"""
        try:
            for cache_file in self.cache_dir.glob("*.pkl"):
                cache_file.unlink()

            if self.logger:
                self.logger.info("缓存已清除")

        except Exception as e:
            if self.logger:
                self.logger.error(f"清除缓存失败: {e}")

    def export_summary(self) -> Dict[str, Any]:
        """导出结果摘要"""
        summary = {
            "输出目录": str(self.output_dir),
            "缓存启用": self.enable_cache,
            "结果文件": [f.name for f in self.output_dir.glob("*") if f.is_file()],
            "缓存文件": [f.name for f in self.cache_dir.glob("*.pkl")],
            "导出文件": [f.name for f in self.exports_dir.glob("*")]
        }

        return summary


class DataValidator:
    """
    数据验证器

    提供数据验证和质量检查功能。

    Attributes:
        logger (Optional[AnalysisLogger]): 日志记录器
        validation_rules (Dict): 验证规则
    """

    def __init__(self, logger: Optional[AnalysisLogger] = None):
        """
        初始化数据验证器

        Args:
            logger (Optional[AnalysisLogger]): 日志记录器
        """
        self.logger = logger
        self.validation_rules = self._initialize_rules()

    def _initialize_rules(self) -> Dict[str, Any]:
        """初始化验证规则"""
        return {
            'required_columns': [
                'university_name', 'ranking', 'total_score'
            ],
            'numeric_columns': [
                'ranking', 'total_score', 'talent_development',
                'scientific_research', 'faculty_strength'
            ],
            'categorical_columns': [
                'university_type', 'province'
            ],
            'boolean_columns': [
                'is_985', 'is_211', 'is_double_first_class'
            ],
            'value_ranges': {
                'ranking': (1, 1000),
                'total_score': (0, 1000)
            }
        }

    def validate_dataframe(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        验证DataFrame

        Args:
            df (pd.DataFrame): 待验证的数据

        Returns:
            Dict[str, Any]: 验证结果
        """
        validation_results = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'summary': {}
        }

        try:
            # 检查必需列
            missing_columns = [col for col in self.validation_rules['required_columns']
                             if col not in df.columns]
            if missing_columns:
                validation_results['errors'].append(f"缺少必需列: {missing_columns}")
                validation_results['is_valid'] = False

            # 检查数据类型
            self._validate_data_types(df, validation_results)

            # 检查值范围
            self._validate_value_ranges(df, validation_results)

            # 检查数据质量
            self._validate_data_quality(df, validation_results)

            # 生成摘要
            validation_results['summary'] = {
                '总行数': len(df),
                '总列数': len(df.columns),
                '错误数': len(validation_results['errors']),
                '警告数': len(validation_results['warnings']),
                '验证通过': validation_results['is_valid']
            }

            if self.logger:
                if validation_results['is_valid']:
                    self.logger.info("数据验证通过")
                else:
                    self.logger.error(f"数据验证失败: {validation_results['errors']}")

        except Exception as e:
            validation_results['errors'].append(f"验证过程出错: {str(e)}")
            validation_results['is_valid'] = False

            if self.logger:
                self.logger.error(f"数据验证异常: {e}")

        return validation_results

    def _validate_data_types(self, df: pd.DataFrame, results: Dict[str, Any]):
        """验证数据类型"""
        # 检查数值列
        for col in self.validation_rules['numeric_columns']:
            if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
                results['warnings'].append(f"列 {col} 应为数值类型")

        # 检查布尔列
        for col in self.validation_rules['boolean_columns']:
            if col in df.columns:
                unique_values = df[col].dropna().unique()
                valid_bool_values = [True, False, 0, 1, '0', '1', 'True', 'False']
                if not all(val in valid_bool_values for val in unique_values):
                    results['warnings'].append(f"列 {col} 包含无效布尔值")

    def _validate_value_ranges(self, df: pd.DataFrame, results: Dict[str, Any]):
        """验证值范围"""
        for col, (min_val, max_val) in self.validation_rules['value_ranges'].items():
            if col in df.columns:
                out_of_range = df[(df[col] < min_val) | (df[col] > max_val)]
                if len(out_of_range) > 0:
                    results['warnings'].append(
                        f"列 {col} 有 {len(out_of_range)} 个值超出范围 [{min_val}, {max_val}]"
                    )

    def _validate_data_quality(self, df: pd.DataFrame, results: Dict[str, Any]):
        """验证数据质量"""
        # 检查重复行
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            results['warnings'].append(f"发现 {duplicates} 行重复数据")

        # 检查缺失值
        missing_percent = (df.isnull().sum() / len(df) * 100)
        high_missing = missing_percent[missing_percent > 20]
        if len(high_missing) > 0:
            results['warnings'].append(f"以下列缺失值超过20%: {high_missing.to_dict()}")

    def validate_university_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        """专门验证大学数据"""
        validation_results = self.validate_dataframe(df)

        # 大学数据特定验证
        if 'university_name' in df.columns:
            # 检查大学名称唯一性
            duplicate_names = df[df.duplicated(['university_name'], keep=False)]
            if len(duplicate_names) > 0:
                validation_results['errors'].append(
                    f"发现重复的大学名称: {duplicate_names['university_name'].unique()}"
                )
                validation_results['is_valid'] = False

        # 检查985、211逻辑关系
        if all(col in df.columns for col in ['is_985', 'is_211']):
            invalid_985 = df[(df['is_985'] == True) & (df['is_211'] == False)]
            if len(invalid_985) > 0:
                validation_results['errors'].append(
                    "985高校必须也是211高校，发现逻辑错误"
                )
                validation_results['is_valid'] = False

        return validation_results


class ConfigManager:
    """
    配置管理器

    负责配置文件的加载、保存和管理。
    """

    def __init__(self, config_dir: Union[str, Path] = "configs"):
        """
        初始化配置管理器

        Args:
            config_dir (Union[str, Path]): 配置目录
        """
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)

    def load_config(self, config_name: str) -> Dict[str, Any]:
        """
        加载配置文件

        Args:
            config_name (str): 配置文件名

        Returns:
            Dict[str, Any]: 配置内容
        """
        config_file = self.config_dir / f"{config_name}.yaml"

        if not config_file.exists():
            return self._get_default_config(config_name)

        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except Exception as e:
            print(f"加载配置文件失败: {e}")
            return self._get_default_config(config_name)

    def save_config(self, config_name: str, config: Dict[str, Any]):
        """保存配置文件"""
        config_file = self.config_dir / f"{config_name}.yaml"

        try:
            with open(config_file, 'w', encoding='utf-8') as f:
                yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        except Exception as e:
            print(f"保存配置文件失败: {e}")

    def _get_default_config(self, config_name: str) -> Dict[str, Any]:
        """获取默认配置"""
        default_configs = {
            'analysis': {
                'quality_threshold': 0.8,
                'significance_level': 0.05,
                'correlation_threshold': 0.5,
                'outlier_method': 'iqr',
                'enable_parallel': True,
                'cache_results': True
            },
            'visualization': {
                'figure_size': [12, 8],
                'dpi': 300,
                'color_palette': 'husl',
                'chinese_font': 'SimHei',
                'save_format': 'png'
            },
            'reporting': {
                'formats': ['html', 'markdown'],
                'include_interactive': True,
                'template_style': 'default'
            }
        }

        return default_configs.get(config_name, {})


class FileManager:
    """
    文件管理器

    提供文件操作的便利方法。
    """

    @staticmethod
    def ensure_directory(directory: Union[str, Path]):
        """确保目录存在"""
        Path(directory).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def clean_filename(filename: str) -> str:
        """清理文件名，移除非法字符"""
        # 移除非法字符
        filename = re.sub(r'[<>:"/\\|?*]', '_', filename)
        # 移除多余的空格和点
        filename = re.sub(r'\s+', '_', filename.strip())
        filename = re.sub(r'\.+', '.', filename)
        return filename

    @staticmethod
    def get_file_size(file_path: Union[str, Path]) -> str:
        """获取文件大小的友好显示"""
        size = Path(file_path).stat().st_size

        for unit in ['B', 'KB', 'MB', 'GB']:
            if size < 1024:
                return f"{size:.1f} {unit}"
            size /= 1024

        return f"{size:.1f} TB"

    @staticmethod
    def backup_file(file_path: Union[str, Path], backup_dir: Optional[Union[str, Path]] = None):
        """备份文件"""
        import shutil

        file_path = Path(file_path)
        if not file_path.exists():
            return

        if backup_dir is None:
            backup_dir = file_path.parent / "backups"

        backup_dir = Path(backup_dir)
        backup_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        backup_name = f"{file_path.stem}_{timestamp}{file_path.suffix}"
        backup_path = backup_dir / backup_name

        shutil.copy2(file_path, backup_path)
        return backup_path


class StatisticsHelper:
    """
    统计辅助类

    提供常用的统计计算函数。
    """

    @staticmethod
    def calculate_effect_size(group1: np.ndarray, group2: np.ndarray, method: str = 'cohens_d') -> float:
        """
        计算效应大小

        Args:
            group1 (np.ndarray): 第一组数据
            group2 (np.ndarray): 第二组数据
            method (str): 计算方法

        Returns:
            float: 效应大小
        """
        if method == 'cohens_d':
            # Cohen's d
            pooled_std = np.sqrt(((len(group1) - 1) * np.var(group1, ddof=1) +
                                 (len(group2) - 1) * np.var(group2, ddof=1)) /
                                (len(group1) + len(group2) - 2))

            if pooled_std == 0:
                return 0

            return (np.mean(group1) - np.mean(group2)) / pooled_std

        elif method == 'glass_delta':
            # Glass's Delta
            if np.std(group2, ddof=1) == 0:
                return 0
            return (np.mean(group1) - np.mean(group2)) / np.std(group2, ddof=1)

        else:
            raise ValueError(f"未知的效应大小计算方法: {method}")

    @staticmethod
    def interpret_correlation(r: float) -> str:
        """解释相关系数"""
        abs_r = abs(r)

        if abs_r < 0.1:
            strength = "微弱"
        elif abs_r < 0.3:
            strength = "弱"
        elif abs_r < 0.5:
            strength = "中等"
        elif abs_r < 0.7:
            strength = "强"
        elif abs_r < 0.9:
            strength = "很强"
        else:
            strength = "几乎完全"

        direction = "正" if r > 0 else "负"

        return f"{direction}相关，强度为{strength}"

    @staticmethod
    def interpret_p_value(p: float, alpha: float = 0.05) -> str:
        """解释p值"""
        if p < 0.001:
            return "极其显著 (p < 0.001)"
        elif p < 0.01:
            return "非常显著 (p < 0.01)"
        elif p < alpha:
            return f"显著 (p < {alpha})"
        else:
            return f"不显著 (p ≥ {alpha})"

    @staticmethod
    def bootstrap_confidence_interval(data: np.ndarray,
                                    statistic: Callable = np.mean,
                                    confidence_level: float = 0.95,
                                    n_bootstrap: int = 1000) -> Tuple[float, float]:
        """
        Bootstrap置信区间

        Args:
            data (np.ndarray): 数据
            statistic (Callable): 统计量函数
            confidence_level (float): 置信水平
            n_bootstrap (int): Bootstrap次数

        Returns:
            Tuple[float, float]: 置信区间下界和上界
        """
        bootstrap_stats = []

        for _ in range(n_bootstrap):
            bootstrap_sample = np.random.choice(data, size=len(data), replace=True)
            bootstrap_stats.append(statistic(bootstrap_sample))

        alpha = 1 - confidence_level
        lower = np.percentile(bootstrap_stats, (alpha/2) * 100)
        upper = np.percentile(bootstrap_stats, (1 - alpha/2) * 100)

        return lower, upper


class PlotHelper:
    """
    绘图辅助类

    提供常用的绘图工具函数。
    """

    @staticmethod
    def setup_chinese_font():
        """设置中文字体"""
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

    @staticmethod
    def save_figure(fig, filename: str, output_dir: Union[str, Path] = "plots",
                   dpi: int = 300, bbox_inches: str = 'tight'):
        """保存图形"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        file_path = output_dir / filename
        fig.savefig(file_path, dpi=dpi, bbox_inches=bbox_inches)

        return file_path

    @staticmethod
    def create_color_palette(n_colors: int, palette: str = 'husl') -> List[str]:
        """创建颜色调色板"""
        return sns.color_palette(palette, n_colors).as_hex()

    @staticmethod
    def format_axis_labels(ax, x_label: str = None, y_label: str = None,
                         title: str = None, rotation: float = 0):
        """格式化坐标轴标签"""
        if x_label:
            ax.set_xlabel(x_label)
        if y_label:
            ax.set_ylabel(y_label)
        if title:
            ax.set_title(title)

        if rotation != 0:
            ax.tick_params(axis='x', rotation=rotation)

    @staticmethod
    def add_value_labels(ax, bars, format_str: str = '{:.1f}'):
        """为柱状图添加数值标签"""
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   format_str.format(height),
                   ha='center', va='bottom')


def timing_decorator(func):
    """计时装饰器"""
    def wrapper(*args, **kwargs):
        start_time = datetime.now()
        result = func(*args, **kwargs)
        end_time = datetime.now()
        execution_time = (end_time - start_time).total_seconds()

        print(f"{func.__name__} 执行时间: {execution_time:.4f} 秒")
        return result

    return wrapper


def memory_usage_decorator(func):
    """内存使用监控装饰器"""
    def wrapper(*args, **kwargs):
        import psutil
        import os

        process = psutil.Process(os.getpid())
        memory_before = process.memory_info().rss / 1024 / 1024  # MB

        result = func(*args, **kwargs)

        memory_after = process.memory_info().rss / 1024 / 1024  # MB
        memory_diff = memory_after - memory_before

        print(f"{func.__name__} 内存使用变化: {memory_diff:+.2f} MB")
        return result

    return wrapper