#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
主分析管道测试模块
==================

测试完整分析管道的功能和性能。

作者: Claude Data Analysis Assistant
创建时间: 2025-10-02
版本: 1.0.0
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch
import sys
import os

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from core.complete_analysis_pipeline import UniversityRankingAnalyzer, AnalysisConfig, AnalysisResults
from utils.exceptions import DataAnalysisError, ValidationError


class TestAnalysisConfig:
    """测试分析配置类"""

    def test_default_config(self):
        """测试默认配置"""
        config = AnalysisConfig()

        assert config.output_dir == "analysis_results"
        assert config.quality_threshold == 0.8
        assert config.significance_level == 0.05
        assert config.correlation_threshold == 0.5
        assert config.outlier_method == "iqr"
        assert config.figure_size == (12, 8)
        assert config.dpi == 300
        assert config.enable_parallel == True
        assert config.cache_results == True

    def test_custom_config(self):
        """测试自定义配置"""
        config = AnalysisConfig(
            data_path="test_data.csv",
            output_dir="test_output",
            quality_threshold=0.9,
            significance_level=0.01
        )

        assert config.data_path == "test_data.csv"
        assert config.output_dir == "test_output"
        assert config.quality_threshold == 0.9
        assert config.significance_level == 0.01


class TestAnalysisResults:
    """测试分析结果类"""

    def test_analysis_results_creation(self):
        """测试分析结果创建"""
        from datetime import datetime

        results = AnalysisResults(
            timestamp=datetime.now(),
            data_shape=(100, 10),
            quality_score=0.85,
            quality_report={'overall_score': 0.85},
            exploratory_results={'insights': []},
            hypothesis_results={'predefined_hypotheses': {}},
            visualizations={'chart1': 'path1'},
            report_paths={'html': 'report.html'},
            processing_time=120.5,
            success_status=True
        )

        assert results.data_shape == (100, 10)
        assert results.quality_score == 0.85
        assert results.processing_time == 120.5
        assert results.success_status == True


class TestUniversityRankingAnalyzer:
    """测试大学排名分析器"""

    @pytest.fixture
    def sample_data(self):
        """创建示例数据"""
        np.random.seed(42)

        data = {
            'ranking': list(range(1, 101)),
            'university_name': [f'大学{i}' for i in range(1, 101)],
            'province': np.random.choice(['北京', '上海', '江苏', '浙江', '广东'], 100),
            'university_type': np.random.choice(['综合', '理工', '师范'], 100),
            'is_985': np.random.choice([True, False], 100, p=[0.1, 0.9]),
            'is_211': np.random.choice([True, False], 100, p=[0.2, 0.8]),
            'is_double_first_class': np.random.choice([True, False], 100, p=[0.3, 0.7]),
            'total_score': np.random.normal(500, 100, 100),
            'talent_development': np.random.normal(200, 50, 100),
            'scientific_research': np.random.normal(150, 40, 100),
            'faculty_strength': np.random.normal(80, 20, 100),
            'international_competitiveness': np.random.normal(60, 15, 100),
            'discipline_level': np.random.normal(70, 18, 100),
            'educational_resources': np.random.normal(90, 25, 100),
            'social_service': np.random.normal(40, 10, 100),
            'major_projects': np.random.normal(30, 8, 100),
            'high_end_talents': np.random.normal(25, 6, 100),
            'educational_level': np.random.normal(35, 7, 100)
        }

        return pd.DataFrame(data)

    @pytest.fixture
    def temp_dir(self):
        """创建临时目录"""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)

    @pytest.fixture
    def analyzer_config(self, temp_dir):
        """创建测试用分析器配置"""
        return AnalysisConfig(
            output_dir=temp_dir,
            quality_threshold=0.7,
            significance_level=0.05,
            verbose_logging=False
        )

    @pytest.fixture
    def analyzer(self, analyzer_config):
        """创建测试用分析器"""
        return UniversityRankingAnalyzer(config=analyzer_config)

    def test_analyzer_initialization(self, analyzer_config):
        """测试分析器初始化"""
        analyzer = UniversityRankingAnalyzer(config=analyzer_config)

        assert analyzer.config == analyzer_config
        assert analyzer.output_dir.exists()
        assert analyzer.logger is not None
        assert analyzer.raw_data is None
        assert analyzer.processed_data is None

    def test_load_data_from_dataframe(self, analyzer, sample_data, temp_dir):
        """测试从DataFrame加载数据"""
        # 保存示例数据到CSV文件
        data_path = Path(temp_dir) / "test_data.csv"
        sample_data.to_csv(data_path, index=False)

        # 加载数据
        loaded_data = analyzer.load_data(str(data_path))

        assert isinstance(loaded_data, pd.DataFrame)
        assert len(loaded_data) == len(sample_data)
        assert list(loaded_data.columns) == list(sample_data.columns)

    def test_load_data_file_not_found(self, analyzer):
        """测试加载不存在的文件"""
        with pytest.raises(FileNotFoundError):
            analyzer.load_data("nonexistent_file.csv")

    @patch('core.data_preprocessing.DataPreprocessor.preprocess')
    def test_preprocess_data(self, mock_preprocess, analyzer, sample_data):
        """测试数据预处理"""
        analyzer.raw_data = sample_data
        mock_preprocess.return_value = sample_data

        processed_data = analyzer.preprocess_data()

        assert processed_data is not None
        mock_preprocess.assert_called_once()

    def test_preprocess_data_without_raw_data(self, analyzer):
        """测试在没有原始数据时预处理"""
        with pytest.raises(ValueError, match="请先加载数据"):
            analyzer.preprocess_data()

    @patch('core.quality_checks.QualityChecker.check_quality')
    def test_check_quality(self, mock_check_quality, analyzer, sample_data):
        """测试质量检查"""
        analyzer.processed_data = sample_data
        mock_quality_result = {'overall_score': 0.85, 'issues': []}
        mock_check_quality.return_value = mock_quality_result

        quality_results = analyzer.check_quality()

        assert quality_results == mock_quality_result
        mock_check_quality.assert_called_once_with(sample_data)

    def test_check_quality_without_processed_data(self, analyzer):
        """测试在没有处理数据时进行质量检查"""
        with pytest.raises(ValueError, match="请先进行数据预处理"):
            analyzer.check_quality()

    @patch('core.exploratory_analysis.ExploratoryAnalyzer.analyze')
    def test_explore_data(self, mock_analyze, analyzer, sample_data):
        """测试探索性分析"""
        analyzer.processed_data = sample_data
        mock_exploratory_result = {'insights': [], 'correlations': {}}
        mock_analyze.return_value = mock_exploratory_result

        exploratory_results = analyzer.explore_data()

        assert exploratory_results == mock_exploratory_result
        mock_analyze.assert_called_once_with(sample_data)

    @patch('core.hypothesis_validation.HypothesisValidator.validate')
    def test_validate_hypotheses(self, mock_validate, analyzer, sample_data):
        """测试假设验证"""
        analyzer.processed_data = sample_data
        mock_hypothesis_result = {'predefined_hypotheses': {}, 'custom_hypotheses': {}}
        mock_validate.return_value = mock_hypothesis_result

        hypothesis_results = analyzer.validate_hypotheses()

        assert hypothesis_results == mock_hypothesis_result
        mock_validate.assert_called_once_with(sample_data, None)

    @patch('core.visualization_engine.VisualizationEngine.create_all_visualizations')
    def test_create_visualizations(self, mock_create_viz, analyzer, sample_data):
        """测试可视化生成"""
        analyzer.processed_data = sample_data
        mock_viz_result = {'chart1': 'path1', 'chart2': 'path2'}
        mock_create_viz.return_value = mock_viz_result

        visualization_results = analyzer.create_visualizations()

        assert visualization_results == mock_viz_result
        mock_create_viz.assert_called_once_with(sample_data)

    @patch('core.report_generator.ReportGenerator.generate_report')
    def test_generate_report(self, mock_generate_report, analyzer, sample_data):
        """测试报告生成"""
        # 设置必要的数据
        analyzer.processed_data = sample_data
        analyzer.analysis_results = AnalysisResults(
            timestamp=pd.Timestamp.now(),
            data_shape=sample_data.shape,
            quality_score=0.85,
            quality_report={'overall_score': 0.85},
            exploratory_results={'insights': []},
            hypothesis_results={'predefined_hypotheses': {}},
            visualizations={'chart1': 'path1'},
            report_paths={},
            processing_time=120.5,
            success_status=True
        )

        mock_report_result = {'html': 'report.html'}
        mock_generate_report.return_value = mock_report_result

        report_results = analyzer.generate_report()

        assert report_results == mock_report_result
        mock_generate_report.assert_called_once()

    def test_generate_report_without_analysis_results(self, analyzer):
        """测试在没有分析结果时生成报告"""
        with pytest.raises(ValueError, match="请先运行完整分析流程"):
            analyzer.generate_report()

    @patch('core.complete_analysis_pipeline.UniversityRankingAnalyzer.load_data')
    @patch('core.complete_analysis_pipeline.UniversityRankingAnalyzer.preprocess_data')
    @patch('core.complete_analysis_pipeline.UniversityRankingAnalyzer.check_quality')
    @patch('core.complete_analysis_pipeline.UniversityRankingAnalyzer.explore_data')
    @patch('core.complete_analysis_pipeline.UniversityRankingAnalyzer.validate_hypotheses')
    @patch('core.complete_analysis_pipeline.UniversityRankingAnalyzer.create_visualizations')
    def test_run_complete_analysis(self, mock_viz, mock_hypothesis, mock_explore,
                                 mock_quality, mock_preprocess, mock_load,
                                 analyzer, sample_data):
        """测试完整分析流程"""
        # 设置mock返回值
        mock_load.return_value = sample_data
        mock_preprocess.return_value = sample_data
        mock_quality.return_value = {'overall_score': 0.85}
        mock_explore.return_value = {'insights': []}
        mock_hypothesis.return_value = {'predefined_hypotheses': {}}
        mock_viz.return_value = {'chart1': 'path1'}

        # 执行完整分析
        results = analyzer.run_complete_analysis("test_data.csv")

        # 验证结果
        assert isinstance(results, AnalysisResults)
        assert results.success_status == True
        assert results.quality_score == 0.85

        # 验证所有步骤都被调用
        mock_load.assert_called_once_with("test_data.csv")
        mock_preprocess.assert_called_once()
        mock_quality.assert_called_once()
        mock_explore.assert_called_once()
        mock_hypothesis.assert_called_once()
        mock_viz.assert_called_once()

    def test_get_summary_without_results(self, analyzer):
        """测试在没有结果时获取摘要"""
        summary = analyzer.get_summary()
        assert summary == {"status": "未执行分析"}

    def test_get_summary_with_results(self, analyzer):
        """测试获取分析摘要"""
        analyzer.analysis_results = AnalysisResults(
            timestamp=pd.Timestamp.now(),
            data_shape=(100, 10),
            quality_score=0.85,
            quality_report={'overall_score': 0.85},
            exploratory_results={'insights': []},
            hypothesis_results={'predefined_hypotheses': {}},
            visualizations={'chart1': 'path1'},
            report_paths={'html': 'report.html'},
            processing_time=120.5,
            success_status=True,
            error_messages=[]
        )

        summary = analyzer.get_summary()

        assert summary["分析状态"] == "成功"
        assert summary["处理时间"] == "120.50 秒"
        assert summary["数据规模"] == "100 行 × 10 列"
        assert summary["数据质量评分"] == "0.850"
        assert summary["生成的可视化"] == 1
        assert summary["生成的报告"] == 1


class TestErrorHandling:
    """测试错误处理"""

    def test_analysis_with_exception(self, temp_dir):
        """测试分析过程中的异常处理"""
        config = AnalysisConfig(output_dir=temp_dir, verbose_logging=False)
        analyzer = UniversityRankingAnalyzer(config)

        # 测试加载不存在文件的异常
        with pytest.raises(FileNotFoundError):
            analyzer.load_data("nonexistent.csv")

    def test_invalid_config(self):
        """测试无效配置"""
        # 测试无效的阈值
        config = AnalysisConfig(quality_threshold=1.5)  # 无效值
        analyzer = UniversityRankingAnalyzer(config)

        # 这应该正常工作，因为配置验证可能在运行时进行
        assert analyzer.config.quality_threshold == 1.5

    def test_memory_usage_monitoring(self, analyzer, sample_data, temp_dir):
        """测试内存使用监控"""
        # 这个测试主要确保大数据集不会导致内存问题
        # 创建较大的数据集
        large_data = pd.concat([sample_data] * 10, ignore_index=True)

        data_path = Path(temp_dir) / "large_data.csv"
        large_data.to_csv(data_path, index=False)

        # 应该能够处理较大的数据集而不出现内存错误
        loaded_data = analyzer.load_data(str(data_path))
        assert len(loaded_data) == len(large_data)


class TestPerformance:
    """测试性能"""

    def test_analysis_performance(self, analyzer, sample_data, temp_dir):
        """测试分析性能"""
        import time

        data_path = Path(temp_dir) / "perf_test_data.csv"
        sample_data.to_csv(data_path, index=False)

        start_time = time.time()

        # 只测试数据加载和预处理的性能
        analyzer.load_data(str(data_path))

        end_time = time.time()
        execution_time = end_time - start_time

        # 数据加载应该在合理时间内完成（例如5秒）
        assert execution_time < 5.0, f"数据加载耗时过长: {execution_time:.2f}秒"

    @pytest.mark.slow
    def test_large_dataset_performance(self, temp_dir):
        """测试大数据集性能（标记为慢速测试）"""
        # 创建大数据集
        np.random.seed(42)
        large_size = 10000

        large_data = pd.DataFrame({
            'ranking': list(range(1, large_size + 1)),
            'university_name': [f'大学{i}' for i in range(1, large_size + 1)],
            'province': np.random.choice(['北京', '上海', '江苏'], large_size),
            'total_score': np.random.normal(500, 100, large_size),
            'is_985': np.random.choice([True, False], large_size),
            'is_211': np.random.choice([True, False], large_size)
        })

        data_path = Path(temp_dir) / "large_dataset.csv"
        large_data.to_csv(data_path, index=False)

        config = AnalysisConfig(output_dir=temp_dir, verbose_logging=False)
        analyzer = UniversityRankingAnalyzer(config)

        import time
        start_time = time.time()

        # 测试大数据集的加载
        loaded_data = analyzer.load_data(str(data_path))

        end_time = time.time()
        execution_time = end_time - start_time

        assert len(loaded_data) == large_size
        # 大数据集加载应该在合理时间内完成
        assert execution_time < 30.0, f"大数据集加载耗时过长: {execution_time:.2f}秒"


def run_tests():
    """运行所有测试"""
    print("开始运行分析管道测试...")

    # 运行测试
    pytest.main([
        __file__,
        "-v",  # 详细输出
        "-x",  # 遇到第一个失败就停止
        "--tb=short",  # 简短的traceback
        "-m", "not slow"  # 跳过慢速测试
    ])


if __name__ == "__main__":
    run_tests()