# 2023软科大学排名数据分析平台

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code Style](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

一个基于2023年软科中国大学排名数据的全面数据分析平台，提供从数据预处理到报告生成的端到端分析流程。

## 🎯 项目概述

本项目旨在通过科学的数据分析方法，深入挖掘2023年软科中国大学排名数据的价值，为高等教育政策制定、高校发展规划和社会各界理解中国大学现状提供重要参考。

### 主要特性

- 🔍 **全面的数据质量检查** - 多维度数据质量评估和验证
- 📊 **深度探索性分析** - 描述性统计、相关性分析、聚类分析等
- 🧪 **科学假设验证** - 统计检验、回归分析、中介效应分析
- 📈 **丰富的数据可视化** - 静态图表、交互式可视化、地理分析
- 📄 **自动化报告生成** - HTML、PDF、Markdown多格式报告

## 🏗️ 系统架构

```
complete_analysis_pipeline.py          # 主分析管道
├── data_preprocessing.py              # 数据预处理模块
├── quality_checks.py                  # 数据质量检查模块
├── exploratory_analysis.py            # 探索性分析模块
├── hypothesis_validation.py           # 假设验证模块
├── visualization_engine.py            # 可视化引擎模块
├── report_generator.py                # 报告生成器模块
└── utils/                             # 工具模块
    ├── utils.py                       # 通用工具函数
    ├── constants.py                   # 常量定义
    └── exceptions.py                  # 自定义异常
```

## 🚀 快速开始

### 环境要求

- Python 3.8 或更高版本
- 8GB 或更多内存推荐
- 足够的磁盘空间用于存储结果

### 安装步骤

1. **克隆项目**
```bash
git clone <repository-url>
cd 2023软科排名分析
```

2. **创建虚拟环境**
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

3. **安装依赖**
```bash
pip install -r requirements.txt
```

4. **准备数据**
将数据文件放置在 `data_storage/` 目录下，确保文件名为 `data.csv`

### 基本使用

#### 方法一：直接运行主脚本

```bash
python complete_analysis_pipeline.py --data data_storage/data.csv --output analysis_results
```

#### 方法二：使用Python代码

```python
from complete_analysis_pipeline import UniversityRankingAnalyzer, AnalysisConfig

# 创建配置
config = AnalysisConfig(
    data_path="data_storage/data.csv",
    output_dir="analysis_results",
    quality_threshold=0.8,
    significance_level=0.05
)

# 创建分析器
analyzer = UniversityRankingAnalyzer(config)

# 执行完整分析
results = analyzer.run_complete_analysis()

# 查看结果摘要
print(analyzer.get_summary())
```

#### 方法三：使用配置文件

```bash
python complete_analysis_pipeline.py --config configs/config.yaml --data data_storage/data.csv
```

## 📊 分析功能详解

### 1. 数据预处理 (data_preprocessing.py)

- **数据加载**: 支持CSV、Excel、JSON格式
- **数据清洗**: 处理缺失值、异常值、重复值
- **数据标准化**: 数值标准化、分类编码
- **特征工程**: 创建衍生变量和综合指标

```python
from data_preprocessing import DataPreprocessor

preprocessor = DataPreprocessor()
cleaned_data = preprocessor.preprocess(raw_data)
```

### 2. 数据质量检查 (quality_checks.py)

- **完整性检查**: 缺失值分析
- **准确性验证**: 数值范围、格式验证
- **一致性分析**: 逻辑关系检查
- **唯一性检查**: 重复数据检测

```python
from quality_checks import QualityChecker

checker = QualityChecker()
quality_report = checker.check_quality(data)
```

### 3. 探索性分析 (exploratory_analysis.py)

- **描述性统计**: 基本统计量、分布分析
- **相关性分析**: Pearson、Spearman相关系数
- **聚类分析**: K-means、层次聚类、DBSCAN
- **主成分分析**: 降维和特征提取

```python
from exploratory_analysis import ExploratoryAnalyzer

analyzer = ExploratoryAnalyzer()
results = analyzer.analyze(data)
```

### 4. 假设验证 (hypothesis_validation.py)

- **统计检验**: t检验、方差分析、卡方检验
- **回归分析**: 线性回归、多元回归
- **中介效应**: Sobel检验、Bootstrap方法
- **调节效应**: 交互项分析

```python
from hypothesis_validation import HypothesisValidator

validator = HypothesisValidator()
validation_results = validator.validate(data)
```

### 5. 数据可视化 (visualization_engine.py)

- **静态图表**: matplotlib、seaborn图表
- **交互式图表**: plotly可视化
- **地理分析**: 省份分布地图
- **专业图表**: 雷达图、树状图、网络图

```python
from visualization_engine import VisualizationEngine

viz_engine = VisualizationEngine()
charts = viz_engine.create_all_visualizations(data)
```

### 6. 报告生成 (report_generator.py)

- **多格式输出**: HTML、PDF、Markdown
- **模板系统**: 可自定义报告模板
- **自动化**: 一键生成完整分析报告
- **交互性**: 支持交互式元素嵌入

```python
from report_generator import ReportGenerator

generator = ReportGenerator()
report_paths = generator.generate_report(data, results, format='html')
```

## ⚙️ 配置说明

项目支持通过 `configs/config.yaml` 文件进行详细配置：

```yaml
# 全局配置
global:
  project_name: "2023软科大学排名数据分析"
  version: "1.0.0"

# 数据质量配置
quality:
  overall_threshold: 0.8
  outlier_detection:
    method: "iqr"

# 可视化配置
visualization:
  figure_size: [12, 8]
  dpi: 300
  color_palette: "husl"
```

主要配置项包括：

- **数据配置**: 文件路径、编码、列定义
- **质量配置**: 阈值设置、检查规则
- **分析配置**: 统计参数、算法选择
- **可视化配置**: 样式、颜色、尺寸
- **报告配置**: 格式、模板、内容

## 📁 输出结果

完整的分析过程会在输出目录生成以下结构：

```
analysis_results/
├── preprocessing/              # 预处理结果
│   ├── cleaned_data.csv
│   └── preprocessing_log.txt
├── quality/                   # 质量检查结果
│   ├── quality_report.json
│   └── quality_report.png
├── exploratory/              # 探索性分析结果
│   ├── correlation_matrix.csv
│   ├── clustering_results.json
│   └── pca_results.json
├── hypothesis/               # 假设验证结果
│   ├── hypothesis_results.json
│   └── regression_analysis.json
├── visualizations/           # 可视化图表
│   ├── static/              # 静态图表
│   └── interactive/         # 交互式图表
├── reports/                 # 分析报告
│   ├── analysis_report.html
│   ├── analysis_report.md
│   └── analysis_report.pdf
└── logs/                    # 运行日志
    └── analysis_20231002_*.log
```

## 🔧 高级用法

### 自定义分析流程

```python
# 创建自定义分析器
analyzer = UniversityRankingAnalyzer()

# 单独执行各个步骤
analyzer.load_data("data.csv")
analyzer.preprocess_data()
quality_results = analyzer.check_quality()
exploratory_results = analyzer.explore_data()
hypothesis_results = analyzer.validate_hypotheses()
visualizations = analyzer.create_visualizations()
reports = analyzer.generate_report()
```

### 添加自定义假设

```python
from hypothesis_validation import HypothesisTest

# 定义自定义假设
custom_hypothesis = HypothesisTest(
    hypothesis_id="H_custom",
    hypothesis_statement="自定义研究假设",
    null_hypothesis="零假设",
    alternative_hypothesis="备择假设",
    test_type="correlation",
    variables=["var1", "var2"],
    expected_relationship="positive"
)

# 验证自定义假设
validator.validate_custom_hypotheses(data, [custom_hypothesis])
```

### 批量分析

```python
# 批量处理多个数据文件
data_files = ["data2022.csv", "data2023.csv", "data2024.csv"]

for file in data_files:
    config.data_path = file
    config.output_dir = f"results_{file.split('.')[0]}"

    analyzer = UniversityRankingAnalyzer(config)
    analyzer.run_complete_analysis()
```

## 🎨 可视化示例

### 1. 大学排名分布

```python
# 排名分布直方图
viz_engine.create_ranking_distribution(data)
```

### 2. 985/211对比分析

```python
# 985/211高校对比箱线图
viz_engine.create_985_211_comparison(data)
```

### 3. 地区分布分析

```python
# 省份分布地图
viz_engine.create_provincial_map(data)
```

### 4. 相关性热力图

```python
# 变量相关性热力图
viz_engine.create_correlation_heatmap(data)
```

## 📈 性能优化

### 并行处理

```python
# 启用并行处理
config = AnalysisConfig(
    enable_parallel=True,
    n_jobs=-1  # 使用所有CPU核心
)
```

### 内存优化

```python
# 数据分块处理
config = AnalysisConfig(
    chunk_size=10000,
    memory_limit="8GB"
)
```

### 缓存机制

```python
# 启用结果缓存
config = AnalysisConfig(
    cache_results=True,
    cache_dir="cache"
)
```

## 🧪 测试

运行测试套件：

```bash
# 运行所有测试
pytest tests/

# 运行特定模块测试
pytest tests/test_data_preprocessing.py

# 生成覆盖率报告
pytest --cov=core tests/
```

## 📝 API 文档

详细的API文档可以通过以下方式生成：

```bash
# 生成文档
cd docs/
make html

# 查看文档
open _build/html/index.html
```

## 🤝 贡献指南

欢迎贡献代码和建议！请遵循以下步骤：

1. Fork 项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 打开 Pull Request

### 代码规范

- 使用 [Black](https://black.readthedocs.io/) 进行代码格式化
- 使用 [flake8](https://flake8.pycqa.org/) 进行代码检查
- 添加适当的类型注解
- 编写单元测试

## 📄 许可证

本项目采用 MIT 许可证。详见 [LICENSE](LICENSE) 文件。

## 🔗 相关链接

- [软科中国大学排名官网](https://www.shanghairanking.cn/)
- [Python数据分析手册](https://jakevdp.github.io/PythonDataScienceHandbook/)
- [统计学习方法](https://web.stanford.edu/~hastie/ElemStatLearn/)

## 📞 联系方式

如有问题或建议，请通过以下方式联系：

- 项目Issue: [GitHub Issues](issues)
- 邮箱: your-email@example.com

## 🙏 致谢

- 感谢软科提供的大学排名数据
- 感谢开源社区提供的优秀工具库
- 感谢所有贡献者的支持

---

## 📊 使用示例

### 基础分析示例

```python
from complete_analysis_pipeline import UniversityRankingAnalyzer

# 快速开始
analyzer = UniversityRankingAnalyzer()
results = analyzer.run_complete_analysis("data_storage/data.csv")

# 查看主要发现
for insight in results.exploratory_results['insights']:
    print(f"- {insight['title']}: {insight['description']}")
```

### 高级分析示例

```python
from complete_analysis_pipeline import AnalysisConfig, UniversityRankingAnalyzer

# 自定义配置
config = AnalysisConfig(
    data_path="data_storage/data.csv",
    output_dir="advanced_analysis",
    quality_threshold=0.9,
    significance_level=0.01,
    correlation_threshold=0.7
)

# 执行分析
analyzer = UniversityRankingAnalyzer(config)
results = analyzer.run_complete_analysis()

# 生成专业报告
analyzer.generate_report(format='pdf')
```

通过本平台，您可以快速、全面地分析大学排名数据，获得有价值的洞察和发现！

## 更新日志

### v1.0.0 (2025-10-02)
- 初始版本发布
- 完整的数据分析流程
- 多模块化架构设计
- 丰富的可视化功能
- 自动化报告生成