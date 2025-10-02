#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2023软科大学排名数据分析 - 主执行脚本
====================================

这是项目的主执行入口，提供命令行界面和图形界面两种使用方式。

主要功能:
- 一键执行完整分析流程
- 支持命令行参数配置
- 提供简单的图形界面
- 自动检查依赖和环境
- 生成详细的分析报告

作者: Claude Data Analysis Assistant
创建时间: 2025-10-02
版本: 1.0.0

使用方法:
    python run_analysis.py --data data_storage/data.csv
    python run_analysis.py --config configs/config.yaml
    python run_analysis.py --gui  # 启动图形界面
"""

import sys
import os
import argparse
import warnings
from pathlib import Path
from datetime import datetime
import traceback

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# 抑制警告
warnings.filterwarnings('ignore')

try:
    from core.complete_analysis_pipeline import UniversityRankingAnalyzer, AnalysisConfig
    from utils.utils import AnalysisLogger, ConfigManager
    from utils.exceptions import DataAnalysisError
except ImportError as e:
    print(f"❌ 导入模块失败: {e}")
    print("请确保所有依赖包已正确安装")
    print("运行: pip install -r requirements.txt")
    sys.exit(1)


def check_dependencies():
    """检查依赖包是否安装"""
    required_packages = [
        'pandas', 'numpy', 'matplotlib', 'seaborn', 'plotly',
        'scikit-learn', 'scipy', 'statsmodels', 'jinja2'
    ]

    missing_packages = []

    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)

    if missing_packages:
        print("❌ 缺少以下依赖包:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\n请运行以下命令安装:")
        print("pip install " + " ".join(missing_packages))
        return False

    return True


def check_data_file(data_path):
    """检查数据文件是否存在"""
    data_path = Path(data_path)

    if not data_path.exists():
        print(f"❌ 数据文件不存在: {data_path}")

        # 提供帮助信息
        possible_paths = [
            project_root / "data_storage" / "data.csv",
            project_root.parent / "data_storage" / "data.csv",
            Path("data_storage/data.csv"),
            Path("../data_storage/data.csv")
        ]

        print("\n💡 请检查以下可能的数据文件位置:")
        for path in possible_paths:
            if path.exists():
                print(f"   ✅ {path}")
                return str(path)
            else:
                print(f"   ❌ {path}")

        print("\n请确保数据文件位于正确位置，或使用 --data 参数指定文件路径")
        return None

    return str(data_path)


def create_default_config():
    """创建默认配置"""
    return AnalysisConfig(
        output_dir="analysis_results",
        quality_threshold=0.8,
        significance_level=0.05,
        correlation_threshold=0.5,
        outlier_method="iqr",
        figure_size=(12, 8),
        dpi=300,
        color_palette="husl",
        chinese_font="SimHei",
        report_format=["html", "markdown"],
        include_interactive=True,
        enable_parallel=True,
        cache_results=True,
        verbose_logging=True
    )


def run_analysis_cli(args):
    """命令行模式运行分析"""
    print("🎓 2023软科大学排名数据分析平台")
    print("=" * 50)
    print(f"作者: Claude Data Analysis Assistant")
    print(f"版本: 1.0.0")
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 50)

    try:
        # 1. 检查依赖
        print("\n🔍 检查依赖包...")
        if not check_dependencies():
            return 1

        print("✅ 所有依赖包已安装")

        # 2. 检查数据文件
        print("\n📁 检查数据文件...")
        if args.data:
            data_path = check_data_file(args.data)
        else:
            # 尝试默认位置
            default_paths = [
                "data_storage/data.csv",
                "../data_storage/data.csv"
            ]
            data_path = None
            for path in default_paths:
                if Path(path).exists():
                    data_path = path
                    break

            if not data_path:
                print("❌ 未找到数据文件，请使用 --data 参数指定")
                return 1

        if not data_path:
            return 1

        print(f"✅ 数据文件: {data_path}")

        # 3. 创建配置
        print("\n⚙️ 加载配置...")
        if args.config:
            print(f"📄 使用配置文件: {args.config}")
            if not Path(args.config).exists():
                print(f"❌ 配置文件不存在: {args.config}")
                return 1

            analyzer = UniversityRankingAnalyzer(config_path=args.config)
        else:
            print("📝 使用默认配置")
            config = create_default_config()

            # 应用命令行参数
            if args.output:
                config.output_dir = args.output
            if args.quality_threshold:
                config.quality_threshold = args.quality_threshold
            if args.significance_level:
                config.significance_level = args.significance_level
            if args.no_interactive:
                config.include_interactive = False
            if args.no_parallel:
                config.enable_parallel = False
            if args.quiet:
                config.verbose_logging = False

            analyzer = UniversityRankingAnalyzer(config=config)

        print(f"✅ 配置加载完成")
        print(f"   输出目录: {analyzer.config.output_dir}")
        print(f"   质量阈值: {analyzer.config.quality_threshold}")
        print(f"   显著性水平: {analyzer.config.significance_level}")

        # 4. 执行分析
        print("\n🚀 开始执行分析...")
        print("-" * 50)

        start_time = datetime.now()
        results = analyzer.run_complete_analysis(data_path)
        end_time = datetime.now()

        execution_time = (end_time - start_time).total_seconds()

        # 5. 显示结果
        print("-" * 50)
        print("🎉 分析完成!")
        print(f"⏱️ 总耗时: {execution_time:.2f} 秒")

        summary = analyzer.get_summary()
        print("\n📊 分析结果摘要:")
        for key, value in summary.items():
            print(f"   {key}: {value}")

        print(f"\n📁 结果保存位置: {analyzer.output_dir}")
        print("\n💡 建议:")
        print("   1. 查看生成的HTML报告获取详细分析结果")
        print("   2. 检查可视化图表了解数据特征")
        print("   3. 根据质量报告优化数据处理流程")

        return 0

    except KeyboardInterrupt:
        print("\n⚠️ 用户中断执行")
        return 1

    except DataAnalysisError as e:
        print(f"\n❌ 数据分析错误: {e}")
        if args.debug:
            traceback.print_exc()
        return 1

    except Exception as e:
        print(f"\n❌ 未知错误: {e}")
        if args.debug:
            traceback.print_exc()
        else:
            print("使用 --debug 参数查看详细错误信息")
        return 1


def run_gui():
    """图形界面模式"""
    try:
        import tkinter as tk
        from tkinter import ttk, filedialog, messagebox, scrolledtext
        import threading
    except ImportError:
        print("❌ 无法导入tkinter，图形界面不可用")
        print("请安装tkinter: apt-get install python3-tk (Ubuntu/Debian)")
        return 1

    class AnalysisGUI:
        def __init__(self, root):
            self.root = root
            self.root.title("2023软科大学排名数据分析平台")
            self.root.geometry("800x600")

            # 创建界面
            self.create_widgets()

            # 配置
            self.config = create_default_config()
            self.analyzer = None

        def create_widgets(self):
            # 主标题
            title_label = ttk.Label(
                self.root,
                text="2023软科大学排名数据分析平台",
                font=("Arial", 16, "bold")
            )
            title_label.pack(pady=10)

            # 文件选择框架
            file_frame = ttk.LabelFrame(self.root, text="数据文件选择", padding=10)
            file_frame.pack(fill="x", padx=10, pady=5)

            self.file_path = tk.StringVar()
            ttk.Label(file_frame, text="数据文件:").pack(anchor="w")

            file_entry_frame = ttk.Frame(file_frame)
            file_entry_frame.pack(fill="x", pady=5)

            ttk.Entry(file_entry_frame, textvariable=self.file_path, width=60).pack(side="left", fill="x", expand=True)
            ttk.Button(file_entry_frame, text="浏览", command=self.browse_file).pack(side="right", padx=(5, 0))

            # 配置框架
            config_frame = ttk.LabelFrame(self.root, text="分析配置", padding=10)
            config_frame.pack(fill="x", padx=10, pady=5)

            # 输出目录
            ttk.Label(config_frame, text="输出目录:").grid(row=0, column=0, sticky="w", padx=(0, 5))
            self.output_dir = tk.StringVar(value="analysis_results")
            ttk.Entry(config_frame, textvariable=self.output_dir, width=30).grid(row=0, column=1, sticky="w")

            # 质量阈值
            ttk.Label(config_frame, text="质量阈值:").grid(row=1, column=0, sticky="w", padx=(0, 5), pady=(5, 0))
            self.quality_threshold = tk.DoubleVar(value=0.8)
            ttk.Scale(config_frame, from_=0.5, to=1.0, variable=self.quality_threshold,
                     orient="horizontal", length=200).grid(row=1, column=1, sticky="w", pady=(5, 0))

            # 显著性水平
            ttk.Label(config_frame, text="显著性水平:").grid(row=2, column=0, sticky="w", padx=(0, 5), pady=(5, 0))
            self.significance_level = tk.DoubleVar(value=0.05)
            significance_combo = ttk.Combobox(config_frame, values=[0.01, 0.05, 0.10], width=10)
            significance_combo.set(0.05)
            significance_combo.grid(row=2, column=1, sticky="w", pady=(5, 0))

            # 选项复选框
            self.include_interactive = tk.BooleanVar(value=True)
            ttk.Checkbutton(config_frame, text="包含交互式图表",
                           variable=self.include_interactive).grid(row=3, column=0, columnspan=2, sticky="w", pady=(5, 0))

            self.enable_parallel = tk.BooleanVar(value=True)
            ttk.Checkbutton(config_frame, text="启用并行处理",
                           variable=self.enable_parallel).grid(row=4, column=0, columnspan=2, sticky="w")

            # 控制按钮
            button_frame = ttk.Frame(self.root)
            button_frame.pack(fill="x", padx=10, pady=10)

            self.start_button = ttk.Button(button_frame, text="开始分析", command=self.start_analysis)
            self.start_button.pack(side="left", padx=(0, 5))

            ttk.Button(button_frame, text="重置", command=self.reset_form).pack(side="left", padx=5)
            ttk.Button(button_frame, text="退出", command=self.root.quit).pack(side="right")

            # 进度条
            self.progress = ttk.Progressbar(self.root, mode='indeterminate')
            self.progress.pack(fill="x", padx=10, pady=5)

            # 日志输出
            log_frame = ttk.LabelFrame(self.root, text="分析日志", padding=5)
            log_frame.pack(fill="both", expand=True, padx=10, pady=5)

            self.log_text = scrolledtext.ScrolledText(log_frame, height=10, width=80)
            self.log_text.pack(fill="both", expand=True)

        def browse_file(self):
            filename = filedialog.askopenfilename(
                title="选择数据文件",
                filetypes=[
                    ("CSV files", "*.csv"),
                    ("Excel files", "*.xlsx *.xls"),
                    ("All files", "*.*")
                ]
            )
            if filename:
                self.file_path.set(filename)

        def log_message(self, message):
            """在日志区域显示消息"""
            self.log_text.insert(tk.END, f"{datetime.now().strftime('%H:%M:%S')} - {message}\n")
            self.log_text.see(tk.END)
            self.root.update_idletasks()

        def reset_form(self):
            """重置表单"""
            self.file_path.set("")
            self.output_dir.set("analysis_results")
            self.quality_threshold.set(0.8)
            self.significance_level.set(0.05)
            self.include_interactive.set(True)
            self.enable_parallel.set(True)
            self.log_text.delete(1.0, tk.END)

        def update_config(self):
            """更新配置"""
            self.config.output_dir = self.output_dir.get()
            self.config.quality_threshold = self.quality_threshold.get()
            self.config.significance_level = self.significance_level.get()
            self.config.include_interactive = self.include_interactive.get()
            self.config.enable_parallel = self.enable_parallel.get()

        def start_analysis(self):
            """开始分析"""
            if not self.file_path.get():
                messagebox.showerror("错误", "请选择数据文件")
                return

            if not Path(self.file_path.get()).exists():
                messagebox.showerror("错误", "数据文件不存在")
                return

            # 在后台线程中运行分析
            self.start_button.config(state="disabled")
            self.progress.start()

            analysis_thread = threading.Thread(target=self.run_analysis_thread)
            analysis_thread.daemon = True
            analysis_thread.start()

        def run_analysis_thread(self):
            """在后台线程中运行分析"""
            try:
                self.log_message("开始数据分析...")

                # 更新配置
                self.update_config()

                # 创建分析器
                self.analyzer = UniversityRankingAnalyzer(config=self.config)

                # 执行分析
                self.log_message("正在加载和预处理数据...")
                results = self.analyzer.run_complete_analysis(self.file_path.get())

                # 显示结果
                self.log_message("分析完成!")
                summary = self.analyzer.get_summary()

                for key, value in summary.items():
                    self.log_message(f"{key}: {value}")

                self.log_message(f"结果保存在: {self.analyzer.output_dir}")

                # 显示成功消息
                self.root.after(0, lambda: messagebox.showinfo(
                    "完成",
                    f"分析完成!\n结果保存在: {self.analyzer.output_dir}"
                ))

            except Exception as e:
                error_msg = f"分析失败: {str(e)}"
                self.log_message(error_msg)
                self.root.after(0, lambda: messagebox.showerror("错误", error_msg))

            finally:
                # 重新启用按钮和停止进度条
                self.root.after(0, lambda: [
                    self.start_button.config(state="normal"),
                    self.progress.stop()
                ])

    # 创建并运行GUI
    root = tk.Tk()
    app = AnalysisGUI(root)
    root.mainloop()
    return 0


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="2023软科大学排名数据分析平台",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python run_analysis.py --data data_storage/data.csv
  python run_analysis.py --config configs/config.yaml --output results
  python run_analysis.py --gui
  python run_analysis.py --data data.csv --quality-threshold 0.9 --no-interactive

更多信息请查看README.md文件。
        """
    )

    # 数据和配置参数
    parser.add_argument(
        "--data", "-d",
        type=str,
        help="数据文件路径 (支持CSV, Excel格式)"
    )

    parser.add_argument(
        "--config", "-c",
        type=str,
        help="配置文件路径 (YAML格式)"
    )

    # 输出参数
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="analysis_results",
        help="输出目录 (默认: analysis_results)"
    )

    # 分析参数
    parser.add_argument(
        "--quality-threshold",
        type=float,
        default=0.8,
        help="数据质量阈值 (默认: 0.8)"
    )

    parser.add_argument(
        "--significance-level",
        type=float,
        default=0.05,
        help="统计显著性水平 (默认: 0.05)"
    )

    # 功能选项
    parser.add_argument(
        "--no-interactive",
        action="store_true",
        help="不生成交互式图表"
    )

    parser.add_argument(
        "--no-parallel",
        action="store_true",
        help="禁用并行处理"
    )

    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="减少输出信息"
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="显示调试信息"
    )

    # 界面模式
    parser.add_argument(
        "--gui", "-g",
        action="store_true",
        help="启动图形用户界面"
    )

    # 版本信息
    parser.add_argument(
        "--version", "-v",
        action="version",
        version="2023软科大学排名数据分析平台 v1.0.0"
    )

    args = parser.parse_args()

    # 根据参数选择运行模式
    if args.gui:
        return run_gui()
    else:
        return run_analysis_cli(args)


if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n⚠️ 程序被用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ 程序执行失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)