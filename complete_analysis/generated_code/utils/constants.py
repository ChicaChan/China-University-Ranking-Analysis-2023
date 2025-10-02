#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
常量定义模块
============

定义数据分析过程中使用的各种常量。

作者: Claude Data Analysis Assistant
创建时间: 2025-10-02
版本: 1.0.0
"""

from typing import Dict, List, Tuple

# 数据类型映射
DATA_TYPES = {
    'numeric': [
        'ranking', 'total_score', 'educational_level', 'talent_development',
        'educational_resources', 'international_competitiveness', 'discipline_level',
        'faculty_strength', 'social_service', 'scientific_research',
        'major_projects', 'high_end_talents'
    ],
    'categorical': [
        'university_name', 'province', 'university_type'
    ],
    'boolean': [
        'is_985', 'is_211', 'is_double_first_class'
    ]
}

# 数据质量阈值
QUALITY_THRESHOLDS = {
    'completeness': {
        'excellent': 0.95,
        'good': 0.90,
        'acceptable': 0.80,
        'poor': 0.70
    },
    'accuracy': {
        'excellent': 0.98,
        'good': 0.95,
        'acceptable': 0.90,
        'poor': 0.80
    },
    'consistency': {
        'excellent': 0.95,
        'good': 0.90,
        'acceptable': 0.85,
        'poor': 0.75
    },
    'missing_values': {
        'low': 0.05,
        'medium': 0.15,
        'high': 0.30
    }
}

# 统计显著性水平
STATISTICAL_SIGNIFICANCE_LEVELS = {
    'very_strict': 0.001,
    'strict': 0.01,
    'standard': 0.05,
    'lenient': 0.10
}

# 相关性强度阈值
CORRELATION_STRENGTH = {
    'very_weak': 0.1,
    'weak': 0.3,
    'moderate': 0.5,
    'strong': 0.7,
    'very_strong': 0.9
}

# 效应大小解释（Cohen's d）
EFFECT_SIZE_INTERPRETATION = {
    'negligible': 0.2,
    'small': 0.5,
    'medium': 0.8,
    'large': 1.2,
    'very_large': 2.0
}

# 图表颜色配置
CHART_COLORS = {
    'primary': '#1f77b4',
    'secondary': '#ff7f0e',
    'success': '#2ca02c',
    'danger': '#d62728',
    'warning': '#ff9500',
    'info': '#17a2b8',
    'light': '#f8f9fa',
    'dark': '#343a40',

    # 大学类型颜色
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

    # 地区颜色
    'regions': {
        'Eastern': '#1f77b4',
        'Central': '#ff7f0e',
        'Western': '#2ca02c',
        'Other': '#d62728'
    },

    # 高校等级颜色
    'university_tiers': {
        'T1_985': '#d62728',      # 红色
        'T2_211': '#ff7f0e',      # 橙色
        'T3_DoubleFirstClass': '#2ca02c',  # 绿色
        'T4_Regular': '#1f77b4'   # 蓝色
    }
}

# 大学分类
UNIVERSITY_CATEGORIES = {
    'types': {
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
    },

    'tiers': {
        '985': 'T1_985',
        '211': 'T2_211',
        '双一流': 'T3_DoubleFirstClass',
        '普通': 'T4_Regular'
    }
}

# 地区映射
REGIONAL_MAPPING = {
    'eastern_provinces': [
        '北京', '上海', '江苏', '浙江', '广东', '福建',
        '山东', '天津', '河北', '辽宁', '海南'
    ],

    'central_provinces': [
        '山西', '安徽', '江西', '河南', '湖北', '湖南',
        '吉林', '黑龙江'
    ],

    'western_provinces': [
        '内蒙古', '广西', '重庆', '四川', '贵州', '云南',
        '西藏', '陕西', '甘肃', '青海', '宁夏', '新疆'
    ],

    'special_regions': [
        '台湾', '香港', '澳门'
    ]
}

# 评分维度
SCORING_DIMENSIONS = {
    'core_indicators': [
        'talent_development',      # 人才培养
        'scientific_research',     # 科学研究
        'social_service',         # 服务社会
        'international_competitiveness'  # 国际竞争力
    ],

    'secondary_indicators': [
        'educational_resources',   # 办学资源
        'discipline_level',       # 学科水平
        'faculty_strength',       # 师资力量
        'major_projects',         # 重大项目
        'high_end_talents'        # 高端人才
    ],

    'indicator_weights': {
        'talent_development': 0.30,
        'scientific_research': 0.30,
        'social_service': 0.20,
        'international_competitiveness': 0.20
    }
}

# 排名区间
RANKING_GROUPS = {
    'top_tier': {
        'name': 'Top 10',
        'range': (1, 10),
        'description': '顶尖高校'
    },
    'first_class': {
        'name': 'Top 11-50',
        'range': (11, 50),
        'description': '一流高校'
    },
    'high_level': {
        'name': 'Top 51-100',
        'range': (51, 100),
        'description': '高水平高校'
    },
    'good_level': {
        'name': 'Top 101-200',
        'range': (101, 200),
        'description': '良好水平高校'
    },
    'regular': {
        'name': 'Top 201-500',
        'range': (201, 500),
        'description': '一般水平高校'
    },
    'others': {
        'name': '500+',
        'range': (501, 999),
        'description': '其他高校'
    }
}

# 分析配置
ANALYSIS_CONFIG = {
    'default_significance_level': 0.05,
    'default_correlation_threshold': 0.5,
    'default_quality_threshold': 0.8,
    'outlier_detection_methods': ['iqr', 'zscore', 'isolation_forest'],
    'clustering_methods': ['kmeans', 'hierarchical', 'dbscan'],
    'dimensionality_reduction_methods': ['pca', 'tsne', 'umap']
}

# 可视化配置
VISUALIZATION_CONFIG = {
    'default_figure_size': (12, 8),
    'default_dpi': 300,
    'default_style': 'whitegrid',
    'chinese_fonts': ['SimHei', 'Microsoft YaHei', 'DejaVu Sans'],
    'color_palettes': ['husl', 'viridis', 'Set1', 'tab10'],
    'file_formats': ['png', 'jpg', 'pdf', 'svg']
}

# 报告配置
REPORT_CONFIG = {
    'supported_formats': ['html', 'markdown', 'pdf'],
    'default_template': 'standard',
    'section_order': [
        'data_overview',
        'quality_analysis',
        'exploratory_analysis',
        'hypothesis_validation',
        'key_findings',
        'conclusions',
        'technical_appendix'
    ]
}

# 文件路径配置
FILE_PATHS = {
    'data_dir': 'data_storage',
    'output_dir': 'analysis_results',
    'plots_dir': 'visualizations',
    'reports_dir': 'reports',
    'cache_dir': 'cache',
    'logs_dir': 'logs',
    'config_dir': 'configs'
}

# 数据验证规则
VALIDATION_RULES = {
    'required_columns': [
        'university_name', 'ranking', 'total_score'
    ],

    'column_patterns': {
        'university_name': r'^[\u4e00-\u9fa5a-zA-Z\s]+[大学|学院|University|College].*$',
        'province': r'^[\u4e00-\u9fa5]{2,10}$'
    },

    'value_ranges': {
        'ranking': (1, 1000),
        'total_score': (0, 1000),
        'talent_development': (0, 500),
        'scientific_research': (0, 500)
    },

    'missing_value_tolerance': {
        'critical': 0.0,    # 关键列不允许缺失
        'important': 0.05,  # 重要列最多5%缺失
        'optional': 0.20    # 可选列最多20%缺失
    }
}

# 错误码定义
ERROR_CODES = {
    'DATA_LOADING_ERROR': 1001,
    'DATA_VALIDATION_ERROR': 1002,
    'DATA_PREPROCESSING_ERROR': 1003,
    'ANALYSIS_ERROR': 1004,
    'VISUALIZATION_ERROR': 1005,
    'REPORT_GENERATION_ERROR': 1006,
    'CONFIGURATION_ERROR': 1007,
    'FILE_IO_ERROR': 1008
}

# 警告信息
WARNING_MESSAGES = {
    'high_missing_values': "数据集中存在大量缺失值，可能影响分析结果的可靠性",
    'small_sample_size': "样本量较小，统计推断可能不够稳健",
    'outliers_detected': "检测到异常值，建议进一步检查数据质量",
    'low_correlation': "变量间相关性较低，可能需要重新考虑分析策略",
    'non_normal_distribution': "数据不符合正态分布，建议使用非参数方法"
}

# 成功信息
SUCCESS_MESSAGES = {
    'data_loaded': "数据加载成功",
    'quality_check_passed': "数据质量检查通过",
    'analysis_completed': "数据分析完成",
    'visualization_generated': "可视化图表生成成功",
    'report_generated': "分析报告生成成功"
}

# 模型配置
MODEL_CONFIG = {
    'regression': {
        'methods': ['linear', 'ridge', 'lasso', 'random_forest'],
        'default_cv_folds': 5,
        'default_test_size': 0.2
    },

    'clustering': {
        'kmeans': {
            'n_clusters_range': (2, 10),
            'random_state': 42,
            'n_init': 10
        },
        'dbscan': {
            'eps_range': (0.3, 2.0),
            'min_samples': 5
        }
    },

    'dimensionality_reduction': {
        'pca': {
            'variance_threshold': 0.90,
            'max_components': None
        }
    }
}

# 国际化配置
I18N_CONFIG = {
    'default_language': 'zh_CN',
    'supported_languages': ['zh_CN', 'en_US'],
    'date_format': {
        'zh_CN': '%Y年%m月%d日',
        'en_US': '%Y-%m-%d'
    },
    'number_format': {
        'zh_CN': '{:,.0f}',
        'en_US': '{:,}'
    }
}