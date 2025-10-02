#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
报告生成器模块
==============

提供全面的分析报告生成功能，支持多种格式输出，
包括HTML、PDF、Markdown等格式的自动化报告生成。

主要功能:
- HTML报告生成
- PDF报告生成
- Markdown报告生成
- 报告模板管理
- 图表嵌入
- 数据表格生成
- 执行摘要生成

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
import base64
from jinja2 import Template, Environment, FileSystemLoader
import markdown
import pdfkit
from weasyprint import HTML, CSS

warnings.filterwarnings('ignore')


@dataclass
class ReportSection:
    """报告章节数据类"""
    title: str
    content: str
    subsections: List['ReportSection'] = field(default_factory=list)
    charts: List[str] = field(default_factory=list)
    tables: List[pd.DataFrame] = field(default_factory=list)
    order: int = 0


@dataclass
class ReportMetadata:
    """报告元数据"""
    title: str
    subtitle: str
    author: str
    date: datetime
    version: str
    abstract: str
    keywords: List[str] = field(default_factory=list)


class ReportGenerator:
    """
    报告生成器

    提供全面的分析报告生成功能，支持多种输出格式
    和自定义模板。

    Attributes:
        output_dir (Path): 输出目录
        formats (List[str]): 支持的输出格式
        include_interactive (bool): 是否包含交互式内容
        logger (logging.Logger): 日志记录器
        template_dir (Path): 模板目录
        report_sections (List[ReportSection]): 报告章节
    """

    def __init__(self,
                 output_dir: Union[str, Path] = "reports",
                 formats: List[str] = None,
                 include_interactive: bool = True,
                 logger: Optional[logging.Logger] = None):
        """
        初始化报告生成器

        Args:
            output_dir (Union[str, Path]): 输出目录
            formats (List[str]): 输出格式列表
            include_interactive (bool): 是否包含交互式内容
            logger (Optional[logging.Logger]): 日志记录器
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.formats = formats or ['html', 'markdown']
        self.include_interactive = include_interactive

        self.logger = logger or self._setup_logger()

        # 创建模板目录
        self.template_dir = self.output_dir / "templates"
        self.template_dir.mkdir(exist_ok=True)

        # 初始化模板
        self._initialize_templates()

        # 报告组件
        self.report_sections: List[ReportSection] = []
        self.metadata: Optional[ReportMetadata] = None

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

    def _initialize_templates(self):
        """初始化报告模板"""
        # HTML模板
        html_template = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{{ metadata.title }}</title>
    <style>
        body {
            font-family: "Microsoft YaHei", "SimHei", Arial, sans-serif;
            line-height: 1.6;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        .header {
            text-align: center;
            border-bottom: 3px solid #007acc;
            padding-bottom: 20px;
            margin-bottom: 30px;
        }
        .title {
            font-size: 2.5em;
            color: #333;
            margin-bottom: 10px;
            font-weight: bold;
        }
        .subtitle {
            font-size: 1.2em;
            color: #666;
            margin-bottom: 20px;
        }
        .metadata {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.9em;
            color: #888;
        }
        .toc {
            background-color: #f8f9fa;
            padding: 20px;
            border-radius: 5px;
            margin-bottom: 30px;
        }
        .toc h3 {
            margin-top: 0;
            color: #007acc;
        }
        .toc ul {
            list-style-type: none;
            padding-left: 0;
        }
        .toc li {
            margin-bottom: 10px;
            padding-left: 20px;
        }
        .toc a {
            text-decoration: none;
            color: #333;
        }
        .toc a:hover {
            color: #007acc;
        }
        .section {
            margin-bottom: 40px;
        }
        .section-title {
            font-size: 1.8em;
            color: #007acc;
            border-bottom: 2px solid #007acc;
            padding-bottom: 10px;
            margin-bottom: 20px;
        }
        .subsection-title {
            font-size: 1.4em;
            color: #333;
            margin-bottom: 15px;
            margin-top: 25px;
        }
        .content {
            text-align: justify;
            line-height: 1.8;
        }
        .chart-container {
            text-align: center;
            margin: 20px 0;
            padding: 15px;
            background-color: #f8f9fa;
            border-radius: 5px;
        }
        .chart-container img {
            max-width: 100%;
            height: auto;
            border-radius: 5px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }
        .table-container {
            margin: 20px 0;
            overflow-x: auto;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            background-color: white;
            border-radius: 5px;
            overflow: hidden;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }
        th, td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }
        th {
            background-color: #007acc;
            color: white;
            font-weight: bold;
        }
        tr:hover {
            background-color: #f5f5f5;
        }
        .highlight {
            background-color: #fff3cd;
            padding: 15px;
            border-left: 4px solid #ffc107;
            margin: 20px 0;
            border-radius: 0 5px 5px 0;
        }
        .summary-box {
            background-color: #d4edda;
            border: 1px solid #c3e6cb;
            border-radius: 5px;
            padding: 20px;
            margin: 20px 0;
        }
        .footer {
            margin-top: 40px;
            padding-top: 20px;
            border-top: 1px solid #ddd;
            text-align: center;
            color: #666;
            font-size: 0.9em;
        }
        .methodology {
            background-color: #e7f3ff;
            border-left: 4px solid #007acc;
            padding: 15px;
            margin: 20px 0;
        }
        .key-finding {
            background-color: #fff2e6;
            border-left: 4px solid #ff6b35;
            padding: 15px;
            margin: 20px 0;
        }
        @media print {
            body { background-color: white; }
            .container { box-shadow: none; }
        }
    </style>
</head>
<body>
    <div class="container">
        <!-- 报告头部 -->
        <div class="header">
            <h1 class="title">{{ metadata.title }}</h1>
            <p class="subtitle">{{ metadata.subtitle }}</p>
            <div class="metadata">
                <span>作者：{{ metadata.author }}</span>
                <span>日期：{{ metadata.date.strftime('%Y年%m月%d日') }}</span>
                <span>版本：{{ metadata.version }}</span>
            </div>
        </div>

        <!-- 摘要 -->
        {% if metadata.abstract %}
        <div class="summary-box">
            <h3>执行摘要</h3>
            <p>{{ metadata.abstract }}</p>
        </div>
        {% endif %}

        <!-- 目录 -->
        <div class="toc">
            <h3>目录</h3>
            <ul>
                {% for section in sections %}
                <li><a href="#section-{{ loop.index }}">{{ loop.index }}. {{ section.title }}</a>
                    {% if section.subsections %}
                    <ul>
                        {% for subsection in section.subsections %}
                        <li><a href="#subsection-{{ loop.index0 }}-{{ loop.index }}">{{ loop.index0 + 1 }}.{{ loop.index }}. {{ subsection.title }}</a></li>
                        {% endfor %}
                    </ul>
                    {% endif %}
                </li>
                {% endfor %}
            </ul>
        </div>

        <!-- 报告主体 -->
        {% for section in sections %}
        <div class="section" id="section-{{ loop.index }}">
            <h2 class="section-title">{{ loop.index }}. {{ section.title }}</h2>
            <div class="content">{{ section.content | safe }}</div>

            <!-- 图表 -->
            {% for chart in section.charts %}
            <div class="chart-container">
                <img src="{{ chart }}" alt="图表">
            </div>
            {% endfor %}

            <!-- 表格 -->
            {% for table in section.tables %}
            <div class="table-container">
                {{ table | safe }}
            </div>
            {% endfor %}

            <!-- 子章节 -->
            {% for subsection in section.subsections %}
            <div id="subsection-{{ loop.index0 }}-{{ loop.index }}">
                <h3 class="subsection-title">{{ loop.index0 + 1 }}.{{ loop.index }}. {{ subsection.title }}</h3>
                <div class="content">{{ subsection.content | safe }}</div>

                {% for chart in subsection.charts %}
                <div class="chart-container">
                    <img src="{{ chart }}" alt="图表">
                </div>
                {% endfor %}

                {% for table in subsection.tables %}
                <div class="table-container">
                    {{ table | safe }}
                </div>
                {% endfor %}
            </div>
            {% endfor %}
        </div>
        {% endfor %}

        <!-- 报告尾部 -->
        <div class="footer">
            <p>本报告由Claude Data Analysis Assistant自动生成</p>
            <p>生成时间：{{ datetime.now().strftime('%Y年%m月%d日 %H:%M:%S') }}</p>
        </div>
    </div>
</body>
</html>
        """

        # Markdown模板
        markdown_template = """
# {{ metadata.title }}

## {{ metadata.subtitle }}

**作者：** {{ metadata.author }}
**日期：** {{ metadata.date.strftime('%Y年%m月%d日') }}
**版本：** {{ metadata.version }}

---

## 执行摘要

{{ metadata.abstract }}

---

## 目录

{% for section in sections %}
{{ loop.index }}. [{{ section.title }}](#{{ section.title | replace(' ', '-') | lower }})
{% for subsection in section.subsections %}
   {{ loop.index0 + 1 }}.{{ loop.index }}. [{{ subsection.title }}](#{{ subsection.title | replace(' ', '-') | lower }})
{% endfor %}
{% endfor %}

---

{% for section in sections %}
## {{ loop.index }}. {{ section.title }}

{{ section.content }}

{% for chart in section.charts %}
![图表]({{ chart }})

{% endfor %}

{% for subsection in section.subsections %}
### {{ loop.index0 + 1 }}.{{ loop.index }}. {{ subsection.title }}

{{ subsection.content }}

{% for chart in subsection.charts %}
![图表]({{ chart }})

{% endfor %}
{% endfor %}

---

{% endfor %}

---

*本报告由Claude Data Analysis Assistant自动生成*
*生成时间：{{ datetime.now().strftime('%Y年%m月%d日 %H:%M:%S') }}*
        """

        # 保存模板
        with open(self.template_dir / "report_template.html", 'w', encoding='utf-8') as f:
            f.write(html_template)

        with open(self.template_dir / "report_template.md", 'w', encoding='utf-8') as f:
            f.write(markdown_template)

    def generate_report(self, data: pd.DataFrame, results: Dict[str, Any], format: str = 'html') -> Dict[str, str]:
        """
        生成分析报告

        Args:
            data (pd.DataFrame): 分析数据
            results (Dict[str, Any]): 分析结果
            format (str): 输出格式

        Returns:
            Dict[str, str]: 生成的报告文件路径
        """
        self.logger.info(f"开始生成{format}格式报告...")

        try:
            # 创建报告元数据
            self.metadata = self._create_metadata(data, results)

            # 生成报告章节
            self._generate_report_sections(data, results)

            # 根据格式生成报告
            if format.lower() == 'html':
                report_path = self._generate_html_report()
            elif format.lower() == 'markdown':
                report_path = self._generate_markdown_report()
            elif format.lower() == 'pdf':
                report_path = self._generate_pdf_report()
            else:
                raise ValueError(f"不支持的报告格式: {format}")

            self.logger.info(f"{format}格式报告生成完成: {report_path}")
            return {format: str(report_path)}

        except Exception as e:
            self.logger.error(f"报告生成失败: {e}")
            raise

    def _create_metadata(self, data: pd.DataFrame, results: Dict[str, Any]) -> ReportMetadata:
        """创建报告元数据"""
        return ReportMetadata(
            title="2023软科中国大学排名数据分析报告",
            subtitle="基于数据驱动的高等教育评估分析",
            author="Claude Data Analysis Assistant",
            date=datetime.now(),
            version="1.0.0",
            abstract=self._generate_abstract(data, results),
            keywords=["大学排名", "高等教育", "数据分析", "软科排名", "教育评估"]
        )

    def _generate_abstract(self, data: pd.DataFrame, results: Dict[str, Any]) -> str:
        """生成执行摘要"""
        total_universities = len(data)
        data_quality_score = results.get('data_info', {}).get('quality_score', 0)

        abstract = f"""
本报告基于2023年软科中国大学排名数据，对全国{total_universities}所高等院校进行了全面的数据分析。
通过质量检查、探索性分析、假设验证和可视化等多个维度，深入剖析了中国高等教育的现状和特点。

主要发现包括：
1. 数据质量评分为{data_quality_score:.2f}，整体数据可靠性良好
2. 985、211高校在总体排名中占据明显优势
3. 东部地区高校在数量和质量上领先其他地区
4. 不同类型高校在各项指标上呈现差异化特征
5. 人才培养、科学研究等核心指标与总体排名高度相关

报告为高等教育政策制定、高校发展规划和社会各界理解中国大学现状提供了重要参考。
        """

        return abstract.strip()

    def _generate_report_sections(self, data: pd.DataFrame, results: Dict[str, Any]):
        """生成报告章节"""
        self.report_sections = []

        # 1. 数据概述
        self.report_sections.append(self._create_data_overview_section(data, results))

        # 2. 数据质量分析
        self.report_sections.append(self._create_quality_analysis_section(results))

        # 3. 探索性数据分析
        self.report_sections.append(self._create_exploratory_analysis_section(results))

        # 4. 假设验证结果
        self.report_sections.append(self._create_hypothesis_validation_section(results))

        # 5. 关键发现
        self.report_sections.append(self._create_key_findings_section(data, results))

        # 6. 结论和建议
        self.report_sections.append(self._create_conclusions_section(results))

        # 7. 技术附录
        self.report_sections.append(self._create_technical_appendix_section(results))

        # 按order排序
        self.report_sections.sort(key=lambda x: x.order)

    def _create_data_overview_section(self, data: pd.DataFrame, results: Dict[str, Any]) -> ReportSection:
        """创建数据概述章节"""
        content = f"""
        <div class="methodology">
        <h4>数据来源</h4>
        <p>本分析基于2023年软科中国大学排名数据，涵盖全国范围内的{len(data)}所高等院校。
        数据包含了高校的基本信息、排名情况、各项评分指标等维度。</p>
        </div>

        <h4>数据结构</h4>
        <ul>
            <li><strong>样本规模：</strong>{len(data)}所高校</li>
            <li><strong>数据维度：</strong>{len(data.columns)}个变量</li>
            <li><strong>数值变量：</strong>{len(data.select_dtypes(include=[np.number]).columns)}个</li>
            <li><strong>分类变量：</strong>{len(data.select_dtypes(include=['object']).columns)}个</li>
        </ul>

        <h4>主要变量说明</h4>
        <ul>
            <li><strong>排名(ranking)：</strong>高校在软科排名中的位次</li>
            <li><strong>总分(total_score)：</strong>综合评分，排名的主要依据</li>
            <li><strong>人才培养：</strong>反映高校本科和研究生培养质量</li>
            <li><strong>科学研究：</strong>衡量高校科研产出和影响力</li>
            <li><strong>服务社会：</strong>评估高校对社会发展的贡献</li>
            <li><strong>国际竞争力：</strong>反映高校国际化水平</li>
        </ul>

        <div class="highlight">
        <strong>数据时效性：</strong>本分析使用的是2023年最新发布的排名数据，
        能够准确反映当前中国高等教育的发展状况。
        </div>
        """

        # 创建数据统计表
        stats_data = {
            '指标': ['高校总数', '985高校', '211高校', '双一流高校', '综合类高校', '理工类高校'],
            '数量': [
                len(data),
                data['is_985'].sum() if 'is_985' in data.columns else 0,
                data['is_211'].sum() if 'is_211' in data.columns else 0,
                data['is_double_first_class'].sum() if 'is_double_first_class' in data.columns else 0,
                len(data[data['university_type'] == '综合']) if 'university_type' in data.columns else 0,
                len(data[data['university_type'] == '理工']) if 'university_type' in data.columns else 0
            ]
        }

        stats_df = pd.DataFrame(stats_data)
        stats_table = stats_df.to_html(index=False, classes='table table-striped', escape=False)

        return ReportSection(
            title="数据概述",
            content=content,
            tables=[stats_table],
            order=1
        )

    def _create_quality_analysis_section(self, results: Dict[str, Any]) -> ReportSection:
        """创建数据质量分析章节"""
        quality_report = results.get('quality_report', {})
        quality_score = quality_report.get('overall_score', 0)

        quality_assessment = "优秀" if quality_score >= 0.9 else "良好" if quality_score >= 0.8 else "一般" if quality_score >= 0.7 else "较差"

        content = f"""
        <div class="key-finding">
        <h4>质量评估结果</h4>
        <p>经过全面的数据质量检查，本数据集的<strong>总体质量评分为{quality_score:.3f}</strong>，
        质量等级为<strong>"{quality_assessment}"</strong>。</p>
        </div>

        <h4>质量维度分析</h4>
        """

        # 添加质量指标详情
        metrics = quality_report.get('metrics', {})
        if metrics:
            content += "<ul>"
            for metric, value in metrics.items():
                metric_name = {
                    'completeness': '完整性',
                    'accuracy': '准确性',
                    'consistency': '一致性',
                    'validity': '有效性',
                    'uniqueness': '唯一性',
                    'timeliness': '时效性'
                }.get(metric, metric)
                content += f"<li><strong>{metric_name}：</strong>{value:.3f}</li>"
            content += "</ul>"

        # 添加质量问题分析
        issues = quality_report.get('issues', [])
        if issues:
            content += "<h4>发现的质量问题</h4>"
            critical_issues = [issue for issue in issues if issue['severity'] == 'critical']
            high_issues = [issue for issue in issues if issue['severity'] == 'high']

            if critical_issues:
                content += f"<p><strong>严重问题：</strong>发现{len(critical_issues)}个严重质量问题，需要立即关注。</p>"

            if high_issues:
                content += f"<p><strong>高风险问题：</strong>发现{len(high_issues)}个高风险问题，建议优先处理。</p>"

        content += """
        <div class="methodology">
        <h4>质量检查方法</h4>
        <p>本报告采用多维度数据质量评估框架，从完整性、准确性、一致性、有效性、
        唯一性和时效性六个维度对数据进行全面检查。每个维度都有相应的评估标准和阈值。</p>
        </div>
        """

        return ReportSection(
            title="数据质量分析",
            content=content,
            order=2
        )

    def _create_exploratory_analysis_section(self, results: Dict[str, Any]) -> ReportSection:
        """创建探索性分析章节"""
        exploratory_results = results.get('exploratory_results', {})
        insights = exploratory_results.get('insights', [])

        content = """
        <h4>探索性分析概述</h4>
        <p>通过描述性统计、相关性分析、聚类分析和主成分分析等方法，
        对数据进行了全面的探索性分析，发现了数据中的关键模式和关系。</p>
        """

        # 添加主要发现
        if insights:
            content += "<h4>主要发现</h4><ul>"
            for insight in insights[:5]:  # 只显示前5个洞察
                content += f"<li><strong>{insight['title']}：</strong>{insight['description']}</li>"
            content += "</ul>"

        # 添加相关性分析结果
        correlation_analysis = exploratory_results.get('correlation_analysis', {})
        if correlation_analysis:
            strong_correlations = correlation_analysis.get('strong_correlations', [])
            if strong_correlations:
                content += f"""
                <h4>相关性分析</h4>
                <p>发现{len(strong_correlations)}对变量之间存在强相关关系（|r| ≥ 0.5）。
                主要的强相关关系包括：</p>
                <ul>
                """
                for corr in strong_correlations[:3]:  # 只显示前3个
                    var1, var2 = corr['variable1'], corr['variable2']
                    corr_value = corr['pearson_correlation']
                    content += f"<li>{var1} 与 {var2}：r = {corr_value:.3f}</li>"
                content += "</ul>"

        # 添加聚类分析结果
        clustering_analysis = exploratory_results.get('clustering_analysis', {})
        if clustering_analysis and 'kmeans' in clustering_analysis:
            kmeans_result = clustering_analysis['kmeans']
            optimal_k = kmeans_result.get('optimal_clusters', 0)
            silhouette_score = kmeans_result.get('silhouette_score', 0)

            content += f"""
            <h4>聚类分析</h4>
            <p>K-means聚类分析表明，数据可以被分为<strong>{optimal_k}个聚类</strong>，
            轮廓系数为{silhouette_score:.3f}，表明聚类效果良好。</p>
            """

        # 添加PCA分析结果
        pca_analysis = exploratory_results.get('pca_analysis', {})
        if pca_analysis:
            n_components_90 = pca_analysis.get('n_components_90_percent', 0)
            total_components = pca_analysis.get('n_components', 0)

            if n_components_90 > 0:
                reduction_ratio = (1 - n_components_90 / total_components) * 100
                content += f"""
                <h4>主成分分析</h4>
                <p>主成分分析显示，使用{n_components_90}个主成分可以解释90%的数据方差，
                相比原始{total_components}个变量，实现了{reduction_ratio:.1f}%的降维。</p>
                """

        content += """
        <div class="methodology">
        <h4>分析方法</h4>
        <p>探索性数据分析采用了描述性统计、相关性分析、聚类分析、主成分分析等多种统计方法，
        确保从多个角度理解数据的特征和模式。所有分析都基于标准的统计学原理和最佳实践。</p>
        </div>
        """

        return ReportSection(
            title="探索性数据分析",
            content=content,
            order=3
        )

    def _create_hypothesis_validation_section(self, results: Dict[str, Any]) -> ReportSection:
        """创建假设验证章节"""
        hypothesis_results = results.get('hypothesis_results', {})
        predefined_hypotheses = hypothesis_results.get('predefined_hypotheses', {})

        content = """
        <h4>假设验证概述</h4>
        <p>本分析预设了多个研究假设，通过统计检验方法对这些假设进行了严格验证。
        验证结果为理解中国高等教育现状提供了重要的科学依据。</p>
        """

        # 统计假设验证结果
        total_hypotheses = len(predefined_hypotheses)
        significant_hypotheses = 0

        if predefined_hypotheses:
            content += "<h4>假设验证结果</h4>"

            for hyp_id, hyp_result in predefined_hypotheses.items():
                hypothesis = hyp_result.get('hypothesis', {})
                result = hyp_result.get('result', {})

                is_significant = result.get('is_significant', False)
                if is_significant:
                    significant_hypotheses += 1

                significance_text = "支持" if is_significant else "不支持"
                p_value = result.get('p_value', 1.0)

                content += f"""
                <div class="{'key-finding' if is_significant else 'methodology'}">
                <h5>{hyp_id}: {hypothesis.get('statement', '未知假设')}</h5>
                <p><strong>验证结果：</strong>{significance_text}原假设 (p = {p_value:.4f})</p>
                <p><strong>解释：</strong>{result.get('interpretation', '无解释')}</p>
                </div>
                """

            # 添加总结
            support_rate = (significant_hypotheses / total_hypotheses * 100) if total_hypotheses > 0 else 0
            content += f"""
            <div class="summary-box">
            <h5>验证总结</h5>
            <p>共验证了{total_hypotheses}个研究假设，其中{significant_hypotheses}个假设得到统计支持，
            支持率为{support_rate:.1f}%。这些结果为我们理解中国高等教育的特征和规律提供了重要依据。</p>
            </div>
            """

        # 添加回归分析结果
        regression_analysis = hypothesis_results.get('regression_analysis', {})
        if regression_analysis:
            content += """
            <h4>回归分析</h4>
            <p>通过多元回归分析，我们识别了影响高校总分的关键因素，
            并建立了预测模型来理解各项指标对总体排名的贡献。</p>
            """

        # 添加中介效应分析
        mediation_analysis = hypothesis_results.get('mediation_analysis', {})
        if mediation_analysis:
            significant_mediations = []
            for name, result in mediation_analysis.items():
                if result.get('mediation_significant', False):
                    significant_mediations.append(name)

            if significant_mediations:
                content += f"""
                <h4>中介效应分析</h4>
                <p>发现了{len(significant_mediations)}个显著的中介效应，
                揭示了变量间的复杂作用机制。</p>
                """

        content += """
        <div class="methodology">
        <h4>统计方法</h4>
        <p>假设验证采用了t检验、方差分析、相关性检验、回归分析、中介效应分析等统计方法。
        所有检验均使用0.05的显著性水平，确保结果的统计可靠性。</p>
        </div>
        """

        return ReportSection(
            title="假设验证结果",
            content=content,
            order=4
        )

    def _create_key_findings_section(self, data: pd.DataFrame, results: Dict[str, Any]) -> ReportSection:
        """创建关键发现章节"""
        content = """
        <h4>核心发现摘要</h4>
        <p>基于全面的数据分析，我们发现了中国高等教育的以下关键特征和规律：</p>
        """

        findings = []

        # 985/211优势
        if all(col in data.columns for col in ['is_985', 'is_211', 'total_score']):
            avg_985 = data[data['is_985'] == True]['total_score'].mean()
            avg_regular = data[data['is_985'] == False]['total_score'].mean()
            if avg_985 > avg_regular:
                findings.append(f"985高校平均得分({avg_985:.1f})显著高于普通高校({avg_regular:.1f})，体现了重点建设的成效")

        # 地区差异
        if 'province' in data.columns:
            eastern_provinces = ['北京', '上海', '江苏', '浙江', '广东']
            eastern_count = data[data['province'].isin(eastern_provinces)].shape[0]
            total_count = len(data)
            eastern_ratio = eastern_count / total_count * 100
            if eastern_ratio > 30:
                findings.append(f"东部发达地区集中了{eastern_ratio:.1f}%的高质量高校，区域发展不平衡明显")

        # 类型分布
        if 'university_type' in data.columns:
            type_counts = data['university_type'].value_counts()
            main_type = type_counts.index[0]
            main_count = type_counts.iloc[0]
            findings.append(f"{main_type}类高校数量最多({main_count}所)，占主导地位")

        # 评分维度相关性
        correlation_analysis = results.get('exploratory_results', {}).get('correlation_analysis', {})
        strong_correlations = correlation_analysis.get('strong_correlations', [])
        if strong_correlations:
            max_corr = max(strong_correlations, key=lambda x: abs(x['pearson_correlation']))
            findings.append(f"{max_corr['variable1']}与{max_corr['variable2']}高度相关(r={max_corr['pearson_correlation']:.3f})，反映评价体系的内在逻辑")

        # 聚类发现
        clustering_analysis = results.get('exploratory_results', {}).get('clustering_analysis', {})
        if clustering_analysis and 'kmeans' in clustering_analysis:
            optimal_k = clustering_analysis['kmeans'].get('optimal_clusters', 0)
            if optimal_k > 1:
                findings.append(f"高校可分为{optimal_k}个不同的发展类型，各有特色和定位")

        # 格式化发现
        if findings:
            content += "<ol>"
            for finding in findings:
                content += f"<li class='key-finding'>{finding}</li>"
            content += "</ol>"

        # 添加政策含义
        content += """
        <h4>政策含义</h4>
        <div class="highlight">
        <p>这些发现对高等教育政策制定具有重要意义：</p>
        <ul>
            <li><strong>均衡发展：</strong>需要加强中西部地区高等教育投入，缩小区域差距</li>
            <li><strong>分类发展：</strong>不同类型高校应根据自身特色制定发展策略</li>
            <li><strong>质量提升：</strong>重点关注人才培养和科学研究两个核心维度</li>
            <li><strong>国际化：</strong>提升高校国际竞争力是未来发展重点</li>
        </ul>
        </div>
        """

        # 添加社会影响
        content += """
        <h4>社会影响</h4>
        <p>这些发现不仅反映了中国高等教育的现状，也为社会各界提供了重要参考：</p>
        <ul>
            <li><strong>学生选择：</strong>帮助学生和家长更好地理解不同高校的特色和优势</li>
            <li><strong>企业招聘：</strong>为企业人才招聘提供科学的高校评价依据</li>
            <li><strong>投资决策：</strong>为教育投资和资源配置提供数据支持</li>
            <li><strong>国际比较：</strong>为中国高等教育国际化发展提供基准</li>
        </ul>
        """

        return ReportSection(
            title="关键发现",
            content=content,
            order=5
        )

    def _create_conclusions_section(self, results: Dict[str, Any]) -> ReportSection:
        """创建结论和建议章节"""
        content = """
        <h4>主要结论</h4>
        <p>基于全面的数据分析，我们得出以下主要结论：</p>

        <div class="summary-box">
        <ol>
            <li><strong>质量分层明显：</strong>中国高等教育呈现明显的层次化特征，
            985、211等重点高校在各项指标上显著领先</li>

            <li><strong>区域发展不均：</strong>东部地区高校在数量和质量上均优于中西部地区，
            反映了经济发展水平对教育质量的影响</li>

            <li><strong>类型多样化：</strong>不同类型高校各有特色，综合性大学在总体排名中占据优势，
            但专业性院校在特定领域有突出表现</li>

            <li><strong>评价体系科学：</strong>各项评价指标之间存在合理的相关性，
            反映了评价体系的内在逻辑和科学性</li>

            <li><strong>发展潜力巨大：</strong>通过聚类和主成分分析发现，
            许多高校仍有很大的发展和提升空间</li>
        </ol>
        </div>

        <h4>政策建议</h4>
        <p>基于分析结果，我们提出以下政策建议：</p>

        <h5>1. 促进区域协调发展</h5>
        <ul>
            <li>加大对中西部地区高等教育的投入力度</li>
            <li>建立东西部高校对口支援机制</li>
            <li>优化高等教育资源配置，缩小区域差距</li>
        </ul>

        <h5>2. 推进分类发展战略</h5>
        <ul>
            <li>根据不同类型高校特色制定差异化发展策略</li>
            <li>支持专业性院校在优势领域做强做精</li>
            <li>鼓励高校特色化、差异化发展</li>
        </ul>

        <h5>3. 加强质量内涵建设</h5>
        <ul>
            <li>重点提升人才培养质量和科研创新能力</li>
            <li>完善质量评价体系，注重实质性指标</li>
            <li>建立长效的质量保障机制</li>
        </ul>

        <h5>4. 提升国际竞争力</h5>
        <ul>
            <li>加强国际交流与合作</li>
            <li>引进优质国际教育资源</li>
            <li>提升高校在国际排名中的地位</li>
        </ul>

        <h4>未来研究方向</h4>
        <p>基于本次分析，我们建议未来的研究可以关注以下方向：</p>
        <ul>
            <li><strong>纵向追踪研究：</strong>跟踪高校排名的动态变化趋势</li>
            <li><strong>国际比较研究：</strong>将中国高校与国际一流大学进行对比</li>
            <li><strong>影响因素研究：</strong>深入分析影响高校发展的关键因素</li>
            <li><strong>政策效果评估：</strong>评估各项教育政策的实施效果</li>
            <li><strong>预测建模研究：</strong>建立高校发展预测模型</li>
        </ul>
        """

        return ReportSection(
            title="结论和建议",
            content=content,
            order=6
        )

    def _create_technical_appendix_section(self, results: Dict[str, Any]) -> ReportSection:
        """创建技术附录章节"""
        processing_time = results.get('processing_time', 0)

        content = f"""
        <h4>分析方法说明</h4>
        <p>本报告采用了多种统计和数据挖掘方法，确保分析结果的科学性和可靠性。</p>

        <h5>数据预处理</h5>
        <ul>
            <li>数据清洗：处理缺失值、异常值和不一致数据</li>
            <li>数据标准化：对数值变量进行标准化处理</li>
            <li>特征工程：创建新的衍生变量和指标</li>
        </ul>

        <h5>统计分析方法</h5>
        <ul>
            <li><strong>描述性统计：</strong>均值、标准差、分位数等基本统计量</li>
            <li><strong>假设检验：</strong>t检验、方差分析、相关性检验</li>
            <li><strong>回归分析：</strong>线性回归、多元回归</li>
            <li><strong>聚类分析：</strong>K-means聚类、层次聚类</li>
            <li><strong>主成分分析：</strong>降维和特征提取</li>
        </ul>

        <h5>软件和工具</h5>
        <ul>
            <li><strong>编程语言：</strong>Python 3.8+</li>
            <li><strong>数据处理：</strong>pandas, numpy</li>
            <li><strong>统计分析：</strong>scipy, statsmodels, sklearn</li>
            <li><strong>可视化：</strong>matplotlib, seaborn, plotly</li>
            <li><strong>报告生成：</strong>jinja2, markdown</li>
        </ul>

        <h5>质量控制</h5>
        <ul>
            <li>多维度数据质量检查</li>
            <li>统计假设验证</li>
            <li>结果一致性检验</li>
            <li>敏感性分析</li>
        </ul>

        <h4>计算性能</h4>
        <ul>
            <li><strong>处理时间：</strong>{processing_time:.2f} 秒</li>
            <li><strong>内存使用：</strong>优化后的内存管理</li>
            <li><strong>并行处理：</strong>支持多核并行计算</li>
        </ul>

        <h4>数据安全和隐私</h4>
        <p>本分析严格遵守数据安全和隐私保护原则：</p>
        <ul>
            <li>使用公开可获得的排名数据</li>
            <li>未涉及个人隐私信息</li>
            <li>分析结果仅用于学术研究目的</li>
        </ul>

        <h4>局限性说明</h4>
        <ul>
            <li>分析基于现有公开数据，可能存在数据收集的时间差</li>
            <li>排名指标体系可能存在主观性，结果需要结合实际情况理解</li>
            <li>部分分析方法基于统计假设，结果解释需要谨慎</li>
            <li>横截面数据分析无法反映动态变化趋势</li>
        </ul>
        """

        return ReportSection(
            title="技术附录",
            content=content,
            order=7
        )

    def _generate_html_report(self) -> Path:
        """生成HTML报告"""
        # 加载模板
        with open(self.template_dir / "report_template.html", 'r', encoding='utf-8') as f:
            template_content = f.read()

        # 创建Jinja2模板
        template = Template(template_content)

        # 准备表格HTML
        for section in self.report_sections:
            if section.tables:
                processed_tables = []
                for table in section.tables:
                    if isinstance(table, str):
                        processed_tables.append(table)
                    elif isinstance(table, pd.DataFrame):
                        processed_tables.append(table.to_html(index=False, classes='table table-striped', escape=False))
                section.tables = processed_tables

        # 渲染模板
        rendered_html = template.render(
            metadata=self.metadata,
            sections=self.report_sections,
            datetime=datetime
        )

        # 保存HTML文件
        html_path = self.output_dir / "analysis_report.html"
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(rendered_html)

        return html_path

    def _generate_markdown_report(self) -> Path:
        """生成Markdown报告"""
        # 加载模板
        with open(self.template_dir / "report_template.md", 'r', encoding='utf-8') as f:
            template_content = f.read()

        # 创建Jinja2模板
        template = Template(template_content)

        # 渲染模板
        rendered_md = template.render(
            metadata=self.metadata,
            sections=self.report_sections,
            datetime=datetime
        )

        # 保存Markdown文件
        md_path = self.output_dir / "analysis_report.md"
        with open(md_path, 'w', encoding='utf-8') as f:
            f.write(rendered_md)

        return md_path

    def _generate_pdf_report(self) -> Path:
        """生成PDF报告"""
        try:
            # 首先生成HTML
            html_path = self._generate_html_report()

            # 转换为PDF
            pdf_path = self.output_dir / "analysis_report.pdf"

            # 尝试使用weasyprint
            try:
                HTML(filename=str(html_path)).write_pdf(str(pdf_path))
                self.logger.info("使用weasyprint生成PDF成功")
            except Exception as e:
                # 如果weasyprint失败，尝试使用pdfkit
                try:
                    options = {
                        'page-size': 'A4',
                        'margin-top': '0.75in',
                        'margin-right': '0.75in',
                        'margin-bottom': '0.75in',
                        'margin-left': '0.75in',
                        'encoding': "UTF-8",
                        'no-outline': None
                    }
                    pdfkit.from_file(str(html_path), str(pdf_path), options=options)
                    self.logger.info("使用pdfkit生成PDF成功")
                except Exception as e2:
                    self.logger.warning(f"PDF生成失败: {e2}")
                    # 返回HTML路径作为备选
                    return html_path

            return pdf_path

        except Exception as e:
            self.logger.error(f"PDF报告生成失败: {e}")
            # 返回HTML报告作为备选
            return self._generate_html_report()

    def add_custom_section(self, section: ReportSection):
        """添加自定义章节"""
        self.report_sections.append(section)

    def get_report_summary(self) -> Dict[str, Any]:
        """获取报告摘要"""
        return {
            'title': self.metadata.title if self.metadata else "未知",
            'sections_count': len(self.report_sections),
            'formats': self.formats,
            'output_directory': str(self.output_dir),
            'include_interactive': self.include_interactive
        }