#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2023软科排名数据完整分析管道
==============================

这是一个集成化的数据分析平台，整合了数据质量检查、探索性分析、
假设验证和可视化等所有分析步骤。

作者: Claude Data Analysis Assistant
创建时间: 2025-10-02
版本: 1.0.0
"""

import os
import sys
import logging
import warnings
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
import yaml
import pandas as pd
import numpy as np
from datetime import datetime

# 导入分析模块
from data_preprocessing import DataPreprocessor
from quality_checks import QualityChecker
from exploratory_analysis import ExploratoryAnalyzer
from hypothesis_validation import HypothesisValidator
from visualization_engine import VisualizationEngine
from report_generator import ReportGenerator
from utils import AnalysisLogger, ResultsManager

# 抑制警告
warnings.filterwarnings('ignore')


@dataclass
class AnalysisConfig:
    """分析配置类"""
    # 数据路径
    data_path: str = ""
    output_dir: str = "analysis_results"

    # 分析参数
    quality_threshold: float = 0.8
    significance_level: float = 0.05
    correlation_threshold: float = 0.5
    outlier_method: str = "iqr"

    # 可视化配置
    figure_size: Tuple[int, int] = (12, 8)
    dpi: int = 300
    color_palette: str = "husl"
    chinese_font: str = "SimHei"

    # 报告配置
    report_format: List[str] = field(default_factory=lambda: ["html", "pdf"])
    include_interactive: bool = True

    # 高级配置
    enable_parallel: bool = True
    cache_results: bool = True
    verbose_logging: bool = True


@dataclass
class AnalysisResults:
    """分析结果数据类"""
    timestamp: datetime
    data_shape: Tuple[int, int]
    quality_score: float
    quality_report: Dict[str, Any]
    exploratory_results: Dict[str, Any]
    hypothesis_results: Dict[str, Any]
    visualizations: Dict[str, str]
    report_paths: Dict[str, str]
    processing_time: float
    success_status: bool
    error_messages: List[str] = field(default_factory=list)


class UniversityRankingAnalyzer:
    """
    2023软科大学排名数据分析器

    这是一个完整的数据分析平台，提供从数据预处理到报告生成的
    端到端分析流程。

    主要功能:
    - 数据质量检查和预处理
    - 全面探索性数据分析
    - 研究假设验证
    - 可视化图表生成
    - 自动化报告生成

    Attributes:
        config (AnalysisConfig): 分析配置
        logger (AnalysisLogger): 日志记录器
        data_preprocessor (DataPreprocessor): 数据预处理器
        quality_checker (QualityChecker): 质量检查器
        exploratory_analyzer (ExploratoryAnalyzer): 探索性分析器
        hypothesis_validator (HypothesisValidator): 假设验证器
        visualization_engine (VisualizationEngine): 可视化引擎
        report_generator (ReportGenerator): 报告生成器
        results_manager (ResultsManager): 结果管理器
    """

    def __init__(self, config: Optional[AnalysisConfig] = None, config_path: Optional[str] = None):
        """
        初始化分析器

        Args:
            config (AnalysisConfig, optional): 分析配置对象
            config_path (str, optional): 配置文件路径
        """
        # 加载配置
        if config_path:
            self.config = self._load_config_from_file(config_path)
        elif config:
            self.config = config
        else:
            self.config = AnalysisConfig()

        # 设置输出目录
        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 初始化日志系统
        self.logger = AnalysisLogger(
            log_dir=self.output_dir / "logs",
            verbose=self.config.verbose_logging
        )

        # 初始化各个分析模块
        self._initialize_modules()

        # 数据存储
        self.raw_data: Optional[pd.DataFrame] = None
        self.processed_data: Optional[pd.DataFrame] = None
        self.analysis_results: Optional[AnalysisResults] = None

        self.logger.info("大学排名数据分析器初始化完成")

    def _load_config_from_file(self, config_path: str) -> AnalysisConfig:
        """从文件加载配置"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config_dict = yaml.safe_load(f)

            return AnalysisConfig(**config_dict)
        except Exception as e:
            self.logger.error(f"加载配置文件失败: {e}")
            return AnalysisConfig()

    def _initialize_modules(self):
        """初始化各个分析模块"""
        try:
            self.data_preprocessor = DataPreprocessor(
                output_dir=self.output_dir / "preprocessing",
                logger=self.logger
            )

            self.quality_checker = QualityChecker(
                threshold=self.config.quality_threshold,
                output_dir=self.output_dir / "quality",
                logger=self.logger
            )

            self.exploratory_analyzer = ExploratoryAnalyzer(
                output_dir=self.output_dir / "exploratory",
                correlation_threshold=self.config.correlation_threshold,
                logger=self.logger
            )

            self.hypothesis_validator = HypothesisValidator(
                significance_level=self.config.significance_level,
                output_dir=self.output_dir / "hypothesis",
                logger=self.logger
            )

            self.visualization_engine = VisualizationEngine(
                output_dir=self.output_dir / "visualizations",
                figure_size=self.config.figure_size,
                dpi=self.config.dpi,
                color_palette=self.config.color_palette,
                chinese_font=self.config.chinese_font,
                logger=self.logger
            )

            self.report_generator = ReportGenerator(
                output_dir=self.output_dir / "reports",
                formats=self.config.report_format,
                include_interactive=self.config.include_interactive,
                logger=self.logger
            )

            self.results_manager = ResultsManager(
                output_dir=self.output_dir,
                enable_cache=self.config.cache_results,
                logger=self.logger
            )

        except Exception as e:
            self.logger.error(f"模块初始化失败: {e}")
            raise

    def load_data(self, data_path: Optional[str] = None) -> pd.DataFrame:
        """
        加载和基础预处理数据

        Args:
            data_path (str, optional): 数据文件路径

        Returns:
            pd.DataFrame: 加载的数据

        Raises:
            FileNotFoundError: 数据文件不存在
            ValueError: 数据格式不正确
        """
        if data_path:
            self.config.data_path = data_path

        if not self.config.data_path:
            raise ValueError("未指定数据文件路径")

        try:
            self.logger.info(f"开始加载数据: {self.config.data_path}")

            # 使用数据预处理器加载数据
            self.raw_data = self.data_preprocessor.load_data(self.config.data_path)

            self.logger.info(f"数据加载成功，形状: {self.raw_data.shape}")
            return self.raw_data

        except Exception as e:
            self.logger.error(f"数据加载失败: {e}")
            raise

    def preprocess_data(self) -> pd.DataFrame:
        """
        数据预处理

        Returns:
            pd.DataFrame: 预处理后的数据
        """
        if self.raw_data is None:
            raise ValueError("请先加载数据")

        try:
            self.logger.info("开始数据预处理")

            # 执行数据预处理
            self.processed_data = self.data_preprocessor.preprocess(
                self.raw_data,
                outlier_method=self.config.outlier_method
            )

            self.logger.info("数据预处理完成")
            return self.processed_data

        except Exception as e:
            self.logger.error(f"数据预处理失败: {e}")
            raise

    def check_quality(self) -> Dict[str, Any]:
        """
        执行数据质量检查

        Returns:
            Dict[str, Any]: 质量检查结果
        """
        if self.processed_data is None:
            raise ValueError("请先进行数据预处理")

        try:
            self.logger.info("开始数据质量检查")

            # 执行质量检查
            quality_results = self.quality_checker.check_quality(self.processed_data)

            self.logger.info(f"数据质量检查完成，总体评分: {quality_results['overall_score']:.3f}")
            return quality_results

        except Exception as e:
            self.logger.error(f"数据质量检查失败: {e}")
            raise

    def explore_data(self) -> Dict[str, Any]:
        """
        执行探索性数据分析

        Returns:
            Dict[str, Any]: 探索性分析结果
        """
        if self.processed_data is None:
            raise ValueError("请先进行数据预处理")

        try:
            self.logger.info("开始探索性数据分析")

            # 执行探索性分析
            exploratory_results = self.exploratory_analyzer.analyze(self.processed_data)

            self.logger.info("探索性数据分析完成")
            return exploratory_results

        except Exception as e:
            self.logger.error(f"探索性数据分析失败: {e}")
            raise

    def validate_hypotheses(self) -> Dict[str, Any]:
        """
        验证研究假设

        Returns:
            Dict[str, Any]: 假设验证结果
        """
        if self.processed_data is None:
            raise ValueError("请先进行数据预处理")

        try:
            self.logger.info("开始研究假设验证")

            # 执行假设验证
            hypothesis_results = self.hypothesis_validator.validate(self.processed_data)

            self.logger.info("研究假设验证完成")
            return hypothesis_results

        except Exception as e:
            self.logger.error(f"研究假设验证失败: {e}")
            raise

    def create_visualizations(self) -> Dict[str, str]:
        """
        生成可视化图表

        Returns:
            Dict[str, str]: 可视化文件路径字典
        """
        if self.processed_data is None:
            raise ValueError("请先进行数据预处理")

        try:
            self.logger.info("开始生成可视化图表")

            # 生成可视化
            visualization_paths = self.visualization_engine.create_all_visualizations(
                self.processed_data
            )

            self.logger.info(f"可视化图表生成完成，共生成 {len(visualization_paths)} 个图表")
            return visualization_paths

        except Exception as e:
            self.logger.error(f"可视化生成失败: {e}")
            raise

    def generate_report(self, format: str = 'html') -> Dict[str, str]:
        """
        生成综合分析报告

        Args:
            format (str): 报告格式 ('html', 'pdf', 'markdown')

        Returns:
            Dict[str, str]: 报告文件路径字典
        """
        if self.analysis_results is None:
            raise ValueError("请先运行完整分析流程")

        try:
            self.logger.info(f"开始生成{format}格式报告")

            # 准备报告数据
            report_data = {
                'timestamp': self.analysis_results.timestamp,
                'data_info': {
                    'shape': self.analysis_results.data_shape,
                    'quality_score': self.analysis_results.quality_score
                },
                'quality_report': self.analysis_results.quality_report,
                'exploratory_results': self.analysis_results.exploratory_results,
                'hypothesis_results': self.analysis_results.hypothesis_results,
                'visualizations': self.analysis_results.visualizations,
                'processing_time': self.analysis_results.processing_time
            }

            # 生成报告
            report_paths = self.report_generator.generate_report(
                data=self.processed_data,
                results=report_data,
                format=format
            )

            self.logger.info("综合分析报告生成完成")
            return report_paths

        except Exception as e:
            self.logger.error(f"报告生成失败: {e}")
            raise

    def run_complete_analysis(self, data_path: Optional[str] = None) -> AnalysisResults:
        """
        执行完整分析流程

        这是主要的分析入口点，会按顺序执行所有分析步骤：
        1. 数据加载和预处理
        2. 数据质量检查
        3. 探索性数据分析
        4. 研究假设验证
        5. 可视化生成
        6. 报告生成

        Args:
            data_path (str, optional): 数据文件路径

        Returns:
            AnalysisResults: 完整分析结果
        """
        start_time = datetime.now()
        error_messages = []

        try:
            self.logger.info("=" * 60)
            self.logger.info("开始执行完整数据分析流程")
            self.logger.info("=" * 60)

            # 步骤1: 数据加载和预处理
            self.logger.info("步骤 1/6: 数据加载和预处理")
            self.load_data(data_path)
            self.preprocess_data()

            # 步骤2: 数据质量检查
            self.logger.info("步骤 2/6: 数据质量检查")
            quality_results = self.check_quality()

            # 步骤3: 探索性数据分析
            self.logger.info("步骤 3/6: 探索性数据分析")
            exploratory_results = self.explore_data()

            # 步骤4: 研究假设验证
            self.logger.info("步骤 4/6: 研究假设验证")
            hypothesis_results = self.validate_hypotheses()

            # 步骤5: 可视化生成
            self.logger.info("步骤 5/6: 可视化生成")
            visualization_paths = self.create_visualizations()

            # 计算处理时间
            processing_time = (datetime.now() - start_time).total_seconds()

            # 创建结果对象
            self.analysis_results = AnalysisResults(
                timestamp=start_time,
                data_shape=self.processed_data.shape,
                quality_score=quality_results['overall_score'],
                quality_report=quality_results,
                exploratory_results=exploratory_results,
                hypothesis_results=hypothesis_results,
                visualizations=visualization_paths,
                report_paths={},
                processing_time=processing_time,
                success_status=True,
                error_messages=error_messages
            )

            # 步骤6: 报告生成
            self.logger.info("步骤 6/6: 报告生成")
            for format in self.config.report_format:
                try:
                    report_paths = self.generate_report(format)
                    self.analysis_results.report_paths.update(report_paths)
                except Exception as e:
                    error_messages.append(f"生成{format}格式报告失败: {str(e)}")
                    self.logger.warning(f"生成{format}格式报告失败: {e}")

            # 保存结果
            self.results_manager.save_results(self.analysis_results)

            self.logger.info("=" * 60)
            self.logger.info(f"完整分析流程执行完成! 耗时: {processing_time:.2f} 秒")
            self.logger.info(f"结果保存在: {self.output_dir}")
            self.logger.info("=" * 60)

            return self.analysis_results

        except Exception as e:
            # 处理异常
            processing_time = (datetime.now() - start_time).total_seconds()
            error_messages.append(str(e))

            self.analysis_results = AnalysisResults(
                timestamp=start_time,
                data_shape=(0, 0) if self.processed_data is None else self.processed_data.shape,
                quality_score=0.0,
                quality_report={},
                exploratory_results={},
                hypothesis_results={},
                visualizations={},
                report_paths={},
                processing_time=processing_time,
                success_status=False,
                error_messages=error_messages
            )

            self.logger.error(f"分析流程执行失败: {e}")
            raise

    def get_summary(self) -> Dict[str, Any]:
        """
        获取分析结果摘要

        Returns:
            Dict[str, Any]: 分析结果摘要
        """
        if self.analysis_results is None:
            return {"status": "未执行分析"}

        return {
            "分析状态": "成功" if self.analysis_results.success_status else "失败",
            "处理时间": f"{self.analysis_results.processing_time:.2f} 秒",
            "数据规模": f"{self.analysis_results.data_shape[0]} 行 × {self.analysis_results.data_shape[1]} 列",
            "数据质量评分": f"{self.analysis_results.quality_score:.3f}",
            "生成的可视化": len(self.analysis_results.visualizations),
            "生成的报告": len(self.analysis_results.report_paths),
            "错误信息": self.analysis_results.error_messages if self.analysis_results.error_messages else "无"
        }


def main():
    """
    主函数 - 命令行入口点
    """
    import argparse

    parser = argparse.ArgumentParser(description='2023软科大学排名数据分析')
    parser.add_argument('--data', '-d', type=str, required=True, help='数据文件路径')
    parser.add_argument('--config', '-c', type=str, help='配置文件路径')
    parser.add_argument('--output', '-o', type=str, default='analysis_results', help='输出目录')
    parser.add_argument('--verbose', '-v', action='store_true', help='详细日志输出')

    args = parser.parse_args()

    try:
        # 创建配置
        if args.config:
            config = None
            config_path = args.config
        else:
            config = AnalysisConfig(
                data_path=args.data,
                output_dir=args.output,
                verbose_logging=args.verbose
            )
            config_path = None

        # 创建分析器
        analyzer = UniversityRankingAnalyzer(config=config, config_path=config_path)

        # 执行分析
        results = analyzer.run_complete_analysis(args.data)

        # 输出摘要
        summary = analyzer.get_summary()
        print("\n" + "=" * 50)
        print("分析结果摘要:")
        print("=" * 50)
        for key, value in summary.items():
            print(f"{key}: {value}")
        print("=" * 50)

        return 0

    except Exception as e:
        print(f"分析失败: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())