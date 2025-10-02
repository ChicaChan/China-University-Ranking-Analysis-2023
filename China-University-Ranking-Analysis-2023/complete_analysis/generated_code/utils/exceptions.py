#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自定义异常模块
==============

定义数据分析过程中使用的自定义异常类。

作者: Claude Data Analysis Assistant
创建时间: 2025-10-02
版本: 1.0.0
"""

from typing import Optional, Dict, Any


class DataAnalysisError(Exception):
    """
    数据分析基础异常类

    所有数据分析相关异常的基类。
    """

    def __init__(self, message: str, error_code: Optional[int] = None, details: Optional[Dict[str, Any]] = None):
        """
        初始化异常

        Args:
            message (str): 错误信息
            error_code (Optional[int]): 错误代码
            details (Optional[Dict[str, Any]]): 错误详情
        """
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.details = details or {}

    def __str__(self) -> str:
        """返回异常的字符串表示"""
        result = self.message
        if self.error_code:
            result = f"[{self.error_code}] {result}"
        if self.details:
            result += f" | 详情: {self.details}"
        return result

    def to_dict(self) -> Dict[str, Any]:
        """将异常转换为字典"""
        return {
            'message': self.message,
            'error_code': self.error_code,
            'details': self.details,
            'exception_type': self.__class__.__name__
        }


class DataLoadingError(DataAnalysisError):
    """
    数据加载异常

    数据文件读取、解析等操作失败时抛出。
    """

    def __init__(self, message: str, file_path: Optional[str] = None, **kwargs):
        """
        初始化数据加载异常

        Args:
            message (str): 错误信息
            file_path (Optional[str]): 文件路径
            **kwargs: 其他参数
        """
        details = kwargs.get('details', {})
        if file_path:
            details['file_path'] = file_path

        super().__init__(
            message=message,
            error_code=kwargs.get('error_code', 1001),
            details=details
        )
        self.file_path = file_path


class DataQualityError(DataAnalysisError):
    """
    数据质量异常

    数据质量检查失败时抛出。
    """

    def __init__(self, message: str, quality_issues: Optional[Dict[str, Any]] = None, **kwargs):
        """
        初始化数据质量异常

        Args:
            message (str): 错误信息
            quality_issues (Optional[Dict[str, Any]]): 质量问题详情
            **kwargs: 其他参数
        """
        details = kwargs.get('details', {})
        if quality_issues:
            details['quality_issues'] = quality_issues

        super().__init__(
            message=message,
            error_code=kwargs.get('error_code', 1002),
            details=details
        )
        self.quality_issues = quality_issues


class ValidationError(DataAnalysisError):
    """
    数据验证异常

    数据验证失败时抛出。
    """

    def __init__(self, message: str, validation_errors: Optional[list] = None, **kwargs):
        """
        初始化验证异常

        Args:
            message (str): 错误信息
            validation_errors (Optional[list]): 验证错误列表
            **kwargs: 其他参数
        """
        details = kwargs.get('details', {})
        if validation_errors:
            details['validation_errors'] = validation_errors

        super().__init__(
            message=message,
            error_code=kwargs.get('error_code', 1003),
            details=details
        )
        self.validation_errors = validation_errors or []


class PreprocessingError(DataAnalysisError):
    """
    数据预处理异常

    数据预处理过程中出现错误时抛出。
    """

    def __init__(self, message: str, preprocessing_step: Optional[str] = None, **kwargs):
        """
        初始化预处理异常

        Args:
            message (str): 错误信息
            preprocessing_step (Optional[str]): 预处理步骤
            **kwargs: 其他参数
        """
        details = kwargs.get('details', {})
        if preprocessing_step:
            details['preprocessing_step'] = preprocessing_step

        super().__init__(
            message=message,
            error_code=kwargs.get('error_code', 1004),
            details=details
        )
        self.preprocessing_step = preprocessing_step


class AnalysisError(DataAnalysisError):
    """
    统计分析异常

    统计分析过程中出现错误时抛出。
    """

    def __init__(self, message: str, analysis_method: Optional[str] = None, **kwargs):
        """
        初始化分析异常

        Args:
            message (str): 错误信息
            analysis_method (Optional[str]): 分析方法
            **kwargs: 其他参数
        """
        details = kwargs.get('details', {})
        if analysis_method:
            details['analysis_method'] = analysis_method

        super().__init__(
            message=message,
            error_code=kwargs.get('error_code', 1005),
            details=details
        )
        self.analysis_method = analysis_method


class VisualizationError(DataAnalysisError):
    """
    可视化异常

    图表生成过程中出现错误时抛出。
    """

    def __init__(self, message: str, chart_type: Optional[str] = None, **kwargs):
        """
        初始化可视化异常

        Args:
            message (str): 错误信息
            chart_type (Optional[str]): 图表类型
            **kwargs: 其他参数
        """
        details = kwargs.get('details', {})
        if chart_type:
            details['chart_type'] = chart_type

        super().__init__(
            message=message,
            error_code=kwargs.get('error_code', 1006),
            details=details
        )
        self.chart_type = chart_type


class ReportGenerationError(DataAnalysisError):
    """
    报告生成异常

    报告生成过程中出现错误时抛出。
    """

    def __init__(self, message: str, report_format: Optional[str] = None, **kwargs):
        """
        初始化报告生成异常

        Args:
            message (str): 错误信息
            report_format (Optional[str]): 报告格式
            **kwargs: 其他参数
        """
        details = kwargs.get('details', {})
        if report_format:
            details['report_format'] = report_format

        super().__init__(
            message=message,
            error_code=kwargs.get('error_code', 1007),
            details=details
        )
        self.report_format = report_format


class ConfigurationError(DataAnalysisError):
    """
    配置异常

    配置文件加载或参数设置错误时抛出。
    """

    def __init__(self, message: str, config_key: Optional[str] = None, **kwargs):
        """
        初始化配置异常

        Args:
            message (str): 错误信息
            config_key (Optional[str]): 配置键
            **kwargs: 其他参数
        """
        details = kwargs.get('details', {})
        if config_key:
            details['config_key'] = config_key

        super().__init__(
            message=message,
            error_code=kwargs.get('error_code', 1008),
            details=details
        )
        self.config_key = config_key


class ProcessingError(DataAnalysisError):
    """
    处理异常

    一般处理过程中出现错误时抛出。
    """

    def __init__(self, message: str, operation: Optional[str] = None, **kwargs):
        """
        初始化处理异常

        Args:
            message (str): 错误信息
            operation (Optional[str]): 操作名称
            **kwargs: 其他参数
        """
        details = kwargs.get('details', {})
        if operation:
            details['operation'] = operation

        super().__init__(
            message=message,
            error_code=kwargs.get('error_code', 1009),
            details=details
        )
        self.operation = operation


class ModelingError(DataAnalysisError):
    """
    建模异常

    机器学习模型训练或预测过程中出现错误时抛出。
    """

    def __init__(self, message: str, model_type: Optional[str] = None, **kwargs):
        """
        初始化建模异常

        Args:
            message (str): 错误信息
            model_type (Optional[str]): 模型类型
            **kwargs: 其他参数
        """
        details = kwargs.get('details', {})
        if model_type:
            details['model_type'] = model_type

        super().__init__(
            message=message,
            error_code=kwargs.get('error_code', 1010),
            details=details
        )
        self.model_type = model_type


class ResourceError(DataAnalysisError):
    """
    资源异常

    系统资源不足或文件操作失败时抛出。
    """

    def __init__(self, message: str, resource_type: Optional[str] = None, **kwargs):
        """
        初始化资源异常

        Args:
            message (str): 错误信息
            resource_type (Optional[str]): 资源类型（内存、磁盘、CPU等）
            **kwargs: 其他参数
        """
        details = kwargs.get('details', {})
        if resource_type:
            details['resource_type'] = resource_type

        super().__init__(
            message=message,
            error_code=kwargs.get('error_code', 1011),
            details=details
        )
        self.resource_type = resource_type


class TimeoutError(DataAnalysisError):
    """
    超时异常

    操作执行超时时抛出。
    """

    def __init__(self, message: str, timeout_duration: Optional[float] = None, **kwargs):
        """
        初始化超时异常

        Args:
            message (str): 错误信息
            timeout_duration (Optional[float]): 超时时长（秒）
            **kwargs: 其他参数
        """
        details = kwargs.get('details', {})
        if timeout_duration:
            details['timeout_duration'] = timeout_duration

        super().__init__(
            message=message,
            error_code=kwargs.get('error_code', 1012),
            details=details
        )
        self.timeout_duration = timeout_duration


def handle_exception(exception: Exception, logger=None) -> Dict[str, Any]:
    """
    异常处理器

    统一处理异常，记录日志并返回错误信息。

    Args:
        exception (Exception): 异常对象
        logger: 日志记录器

    Returns:
        Dict[str, Any]: 错误信息字典
    """
    if isinstance(exception, DataAnalysisError):
        error_info = exception.to_dict()
    else:
        error_info = {
            'message': str(exception),
            'error_code': None,
            'details': {},
            'exception_type': exception.__class__.__name__
        }

    # 记录日志
    if logger:
        if isinstance(exception, DataAnalysisError):
            logger.error(f"数据分析异常: {exception}")
        else:
            logger.error(f"未知异常: {exception}")

    return error_info


def validate_input(condition: bool, message: str, exception_class: type = ValidationError, **kwargs):
    """
    输入验证装饰器

    Args:
        condition (bool): 验证条件
        message (str): 错误信息
        exception_class (type): 异常类型
        **kwargs: 其他参数
    """
    if not condition:
        raise exception_class(message, **kwargs)


def safe_execute(func, *args, **kwargs):
    """
    安全执行函数

    捕获异常并返回结果或错误信息。

    Args:
        func: 要执行的函数
        *args: 位置参数
        **kwargs: 关键字参数

    Returns:
        Tuple[bool, Any]: (是否成功, 结果或错误信息)
    """
    try:
        result = func(*args, **kwargs)
        return True, result
    except Exception as e:
        return False, handle_exception(e)


class ExceptionContext:
    """
    异常上下文管理器

    用于捕获和处理特定代码块中的异常。
    """

    def __init__(self, operation_name: str, logger=None, raise_on_error: bool = True):
        """
        初始化异常上下文

        Args:
            operation_name (str): 操作名称
            logger: 日志记录器
            raise_on_error (bool): 是否在错误时抛出异常
        """
        self.operation_name = operation_name
        self.logger = logger
        self.raise_on_error = raise_on_error
        self.error_info = None

    def __enter__(self):
        """进入上下文"""
        if self.logger:
            self.logger.info(f"开始执行: {self.operation_name}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """退出上下文"""
        if exc_type is not None:
            # 发生异常
            self.error_info = handle_exception(exc_val, self.logger)

            if self.logger:
                self.logger.error(f"执行失败: {self.operation_name} - {exc_val}")

            if not self.raise_on_error:
                return True  # 抑制异常

        else:
            # 正常执行完成
            if self.logger:
                self.logger.info(f"执行完成: {self.operation_name}")

        return False  # 不抑制异常

    def has_error(self) -> bool:
        """检查是否有错误"""
        return self.error_info is not None

    def get_error_info(self) -> Optional[Dict[str, Any]]:
        """获取错误信息"""
        return self.error_info


# 异常装饰器
def exception_handler(exception_class: type = DataAnalysisError, logger=None):
    """
    异常处理装饰器

    Args:
        exception_class (type): 异常类型
        logger: 日志记录器
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                if logger:
                    logger.error(f"函数 {func.__name__} 执行失败: {e}")

                if isinstance(e, DataAnalysisError):
                    raise
                else:
                    raise exception_class(
                        f"函数 {func.__name__} 执行失败: {str(e)}",
                        details={'original_exception': str(e)}
                    )

        return wrapper
    return decorator


# 重试装饰器
def retry_on_exception(max_retries: int = 3, delay: float = 1.0,
                      exceptions: tuple = (Exception,), logger=None):
    """
    异常重试装饰器

    Args:
        max_retries (int): 最大重试次数
        delay (float): 重试间隔（秒）
        exceptions (tuple): 需要重试的异常类型
        logger: 日志记录器
    """
    import time

    def decorator(func):
        def wrapper(*args, **kwargs):
            last_exception = None

            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e

                    if attempt < max_retries:
                        if logger:
                            logger.warning(f"函数 {func.__name__} 第 {attempt + 1} 次尝试失败: {e}")
                            logger.info(f"将在 {delay} 秒后重试...")

                        time.sleep(delay)
                    else:
                        if logger:
                            logger.error(f"函数 {func.__name__} 达到最大重试次数，最终失败")

            # 抛出最后的异常
            raise last_exception

        return wrapper
    return decorator