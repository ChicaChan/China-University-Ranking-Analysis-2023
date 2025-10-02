#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基础使用示例
============

演示如何使用2023软科大学排名数据分析平台进行基础分析。

作者: Claude Data Analysis Assistant
创建时间: 2025-10-02
版本: 1.0.0
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from core.complete_analysis_pipeline import UniversityRankingAnalyzer, AnalysisConfig


def basic_analysis_example():
    """基础分析示例"""
    print("=" * 60)
    print("2023软科大学排名数据分析 - 基础使用示例")
    print("=" * 60)

    try:
        # 方法1: 使用默认配置
        print("\n1. 使用默认配置进行分析...")
        analyzer = UniversityRankingAnalyzer()

        # 假设数据文件位于上级目录的data_storage中
        data_path = project_root.parent / "data_storage" / "data.csv"

        if data_path.exists():
            results = analyzer.run_complete_analysis(str(data_path))

            print("✅ 分析完成!")
            summary = analyzer.get_summary()

            print("\n📊 分析结果摘要:")
            for key, value in summary.items():
                print(f"   {key}: {value}")

        else:
            print(f"❌ 数据文件不存在: {data_path}")
            print("请确保数据文件位于正确位置")

    except Exception as e:
        print(f"❌ 分析过程中出现错误: {e}")


def custom_config_example():
    """自定义配置示例"""
    print("\n" + "=" * 60)
    print("自定义配置分析示例")
    print("=" * 60)

    try:
        # 方法2: 使用自定义配置
        print("\n2. 使用自定义配置进行分析...")

        # 创建自定义配置
        config = AnalysisConfig(
            data_path="",  # 稍后设置
            output_dir="custom_analysis_results",
            quality_threshold=0.85,      # 提高质量阈值
            significance_level=0.01,     # 更严格的显著性水平
            correlation_threshold=0.6,   # 更高的相关性阈值
            outlier_method="zscore",     # 使用Z-score方法检测异常值
            figure_size=(14, 10),        # 更大的图表尺寸
            dpi=300,                     # 高分辨率
            color_palette="viridis",     # 不同的颜色主题
            report_format=["html", "markdown"],  # 生成多种格式报告
            include_interactive=True,    # 包含交互式图表
            enable_parallel=True,        # 启用并行处理
            cache_results=True,          # 启用缓存
            verbose_logging=True         # 详细日志
        )

        # 创建分析器
        analyzer = UniversityRankingAnalyzer(config)

        # 设置数据路径
        data_path = project_root.parent / "data_storage" / "data.csv"
        config.data_path = str(data_path)

        if data_path.exists():
            print(f"📁 数据文件: {data_path}")
            print(f"📂 输出目录: {config.output_dir}")
            print(f"⚙️ 质量阈值: {config.quality_threshold}")
            print(f"🔬 显著性水平: {config.significance_level}")

            # 执行分析
            results = analyzer.run_complete_analysis()

            print("✅ 自定义分析完成!")

            # 显示详细摘要
            summary = analyzer.get_summary()
            print("\n📊 详细分析结果:")
            for key, value in summary.items():
                print(f"   {key}: {value}")

        else:
            print(f"❌ 数据文件不存在: {data_path}")

    except Exception as e:
        print(f"❌ 自定义分析过程中出现错误: {e}")


def step_by_step_example():
    """分步骤分析示例"""
    print("\n" + "=" * 60)
    print("分步骤分析示例")
    print("=" * 60)

    try:
        print("\n3. 分步骤执行分析...")

        # 创建分析器
        analyzer = UniversityRankingAnalyzer()
        data_path = project_root.parent / "data_storage" / "data.csv"

        if not data_path.exists():
            print(f"❌ 数据文件不存在: {data_path}")
            return

        # 步骤1: 加载数据
        print("\n📥 步骤1: 加载数据...")
        data = analyzer.load_data(str(data_path))
        print(f"   数据形状: {data.shape}")
        print(f"   列名: {list(data.columns)}")

        # 步骤2: 数据预处理
        print("\n🔧 步骤2: 数据预处理...")
        processed_data = analyzer.preprocess_data()
        print(f"   处理后数据形状: {processed_data.shape}")

        # 步骤3: 质量检查
        print("\n🔍 步骤3: 数据质量检查...")
        quality_results = analyzer.check_quality()
        print(f"   质量评分: {quality_results['overall_score']:.3f}")
        print(f"   质量等级: {quality_results['quality_assessment']}")

        # 步骤4: 探索性分析
        print("\n📊 步骤4: 探索性分析...")
        exploratory_results = analyzer.explore_data()
        insights = exploratory_results.get('insights', [])
        print(f"   发现洞察: {len(insights)} 个")
        for i, insight in enumerate(insights[:3], 1):  # 显示前3个洞察
            print(f"   {i}. {insight['title']}")

        # 步骤5: 假设验证
        print("\n🧪 步骤5: 假设验证...")
        hypothesis_results = analyzer.validate_hypotheses()
        predefined_results = hypothesis_results.get('predefined_hypotheses', {})
        print(f"   验证假设: {len(predefined_results)} 个")

        significant_count = sum(1 for result in predefined_results.values()
                              if result['result']['is_significant'])
        print(f"   显著假设: {significant_count} 个")

        # 步骤6: 可视化
        print("\n📈 步骤6: 生成可视化...")
        visualizations = analyzer.create_visualizations()
        print(f"   生成图表: {len(visualizations)} 个")

        # 步骤7: 报告生成
        print("\n📄 步骤7: 生成报告...")
        report_paths = analyzer.generate_report()
        print(f"   生成报告: {len(report_paths)} 个")
        for format, path in report_paths.items():
            print(f"   {format.upper()}: {path}")

        print("\n✅ 分步骤分析完成!")

    except Exception as e:
        print(f"❌ 分步骤分析过程中出现错误: {e}")


def configuration_file_example():
    """配置文件使用示例"""
    print("\n" + "=" * 60)
    print("配置文件使用示例")
    print("=" * 60)

    try:
        print("\n4. 使用配置文件进行分析...")

        # 检查配置文件是否存在
        config_path = project_root / "configs" / "config.yaml"

        if config_path.exists():
            print(f"📄 配置文件: {config_path}")

            # 使用配置文件创建分析器
            analyzer = UniversityRankingAnalyzer(config_path=str(config_path))

            # 设置数据路径
            data_path = project_root.parent / "data_storage" / "data.csv"

            if data_path.exists():
                # 执行分析
                results = analyzer.run_complete_analysis(str(data_path))

                print("✅ 基于配置文件的分析完成!")

                # 显示结果
                summary = analyzer.get_summary()
                print("\n📊 分析结果摘要:")
                for key, value in summary.items():
                    print(f"   {key}: {value}")

            else:
                print(f"❌ 数据文件不存在: {data_path}")

        else:
            print(f"❌ 配置文件不存在: {config_path}")
            print("请确保配置文件位于正确位置")

    except Exception as e:
        print(f"❌ 配置文件分析过程中出现错误: {e}")


def main():
    """主函数"""
    print("🎓 2023软科大学排名数据分析平台使用示例")
    print("作者: Claude Data Analysis Assistant")
    print("版本: 1.0.0")

    try:
        # 基础分析示例
        basic_analysis_example()

        # 自定义配置示例
        custom_config_example()

        # 分步骤分析示例
        step_by_step_example()

        # 配置文件使用示例
        configuration_file_example()

        print("\n" + "=" * 60)
        print("🎉 所有示例执行完成!")
        print("=" * 60)
        print("\n💡 提示:")
        print("1. 确保数据文件位于 data_storage/data.csv")
        print("2. 检查生成的结果文件在 analysis_results/ 目录")
        print("3. 查看生成的报告和可视化图表")
        print("4. 根据需要调整配置参数")

    except KeyboardInterrupt:
        print("\n⚠️ 用户中断执行")

    except Exception as e:
        print(f"\n❌ 示例执行过程中出现未知错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()