#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工具模块初始化文件
==================

导入所有工具类和函数，提供统一的接口。

作者: Claude Data Analysis Assistant
创建时间: 2025-10-02
版本: 1.0.0
"""

from .utils import (
    AnalysisLogger,
    ResultsManager,
    DataValidator,
    ConfigManager,
    FileManager,
    StatisticsHelper,
    PlotHelper
)

from .constants import (
    DATA_TYPES,
    QUALITY_THRESHOLDS,
    STATISTICAL_SIGNIFICANCE_LEVELS,
    CHART_COLORS,
    UNIVERSITY_CATEGORIES,
    REGIONAL_MAPPING
)

from .exceptions import (
    DataAnalysisError,
    DataQualityError,
    ValidationError,
    ConfigurationError,
    ProcessingError
)

__all__ = [
    # 工具类
    'AnalysisLogger',
    'ResultsManager',
    'DataValidator',
    'ConfigManager',
    'FileManager',
    'StatisticsHelper',
    'PlotHelper',

    # 常量
    'DATA_TYPES',
    'QUALITY_THRESHOLDS',
    'STATISTICAL_SIGNIFICANCE_LEVELS',
    'CHART_COLORS',
    'UNIVERSITY_CATEGORIES',
    'REGIONAL_MAPPING',

    # 异常类
    'DataAnalysisError',
    'DataQualityError',
    'ValidationError',
    'ConfigurationError',
    'ProcessingError'
]

__version__ = "1.0.0"
__author__ = "Claude Data Analysis Assistant"