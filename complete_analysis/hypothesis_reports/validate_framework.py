#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
研究假设框架验证脚本

此脚本验证假设框架的完整性和一致性，确保所有假设都有对应的验证方法。
"""

import json
import pandas as pd
from pathlib import Path
from datetime import datetime

def load_hypothesis_framework(file_path):
    """加载假设框架JSON文件"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            framework = json.load(f)
        return framework
    except Exception as e:
        print(f"加载框架文件失败: {e}")
        return None

def validate_framework_structure(framework):
    """验证框架结构完整性"""
    validation_results = {
        'structure_complete': True,
        'missing_components': [],
        'warnings': [],
        'errors': []
    }

    # 检查必需的顶级组件
    required_components = [
        'research_framework',
        'main_hypotheses',
        'validation_framework',
        'data_requirements',
        'expected_outcomes',
        'timeline',
        'resources'
    ]

    for component in required_components:
        if component not in framework:
            validation_results['missing_components'].append(component)
            validation_results['structure_complete'] = False

    # 检查主假设完整性
    if 'main_hypotheses' in framework:
        for h_id, hypothesis in framework['main_hypotheses'].items():
            # 检查必需字段
            required_fields = ['title', 'type', 'priority', 'theoretical_foundation']
            for field in required_fields:
                if field not in hypothesis:
                    validation_results['errors'].append(
                        f"假设 {h_id} 缺少必需字段: {field}"
                    )

            # 检查子假设
            if 'sub_hypotheses' in hypothesis:
                for sub_id, sub_hypothesis in hypothesis['sub_hypotheses'].items():
                    # 验证子假设结构
                    sub_required = ['title', 'statement', 'variables', 'validation_methods']
                    for field in sub_required:
                        if field not in sub_hypothesis:
                            validation_results['errors'].append(
                                f"子假设 {sub_id} 缺少必需字段: {field}"
                            )

    return validation_results

def check_hypothesis_coverage(framework):
    """检查假设覆盖度"""
    coverage_report = {
        'total_hypotheses': 0,
        'hypotheses_with_methods': 0,
        'methods_distribution': {},
        'uncovered_hypotheses': []
    }

    if 'main_hypotheses' in framework:
        for h_id, hypothesis in framework['main_hypotheses'].items():
            if 'sub_hypotheses' in hypothesis:
                for sub_id, sub_hypothesis in hypothesis['sub_hypotheses'].items():
                    coverage_report['total_hypotheses'] += 1

                    if 'validation_methods' in sub_hypothesis:
                        coverage_report['hypotheses_with_methods'] += 1

                        # 统计方法分布
                        for method in sub_hypothesis['validation_methods']:
                            if method not in coverage_report['methods_distribution']:
                                coverage_report['methods_distribution'][method] = 0
                            coverage_report['methods_distribution'][method] += 1
                    else:
                        coverage_report['uncovered_hypotheses'].append(f"{h_id}.{sub_id}")

    coverage_report['coverage_rate'] = (
        coverage_report['hypotheses_with_methods'] /
        max(coverage_report['total_hypotheses'], 1)
    )

    return coverage_report

def validate_statistical_requirements(framework):
    """验证统计要求的合理性"""
    stat_validation = {
        'power_analysis': True,
        'sample_size_adequate': True,
        'effect_sizes_reasonable': True,
        'alpha_levels_appropriate': True,
        'issues': []
    }

    if 'validation_framework' in framework:
        val_frame = framework['validation_framework']

        # 检查统计功效
        if 'statistical_power' in val_frame:
            power_settings = val_frame['statistical_power']

            # 验证Alpha水平
            if 'alpha_level' in power_settings:
                alpha = power_settings['alpha_level']
                if alpha > 0.05:
                    stat_validation['issues'].append(
                        f"Alpha水平过高: {alpha}, 建议 ≤ 0.05"
                    )

            # 验证统计功效
            if 'power' in power_settings:
                power = power_settings['power']
                if power < 0.8:
                    stat_validation['issues'].append(
                        f"统计功效过低: {power}, 建议 ≥ 0.8"
                    )
                    stat_validation['power_analysis'] = False

    # 检查样本量
    if 'data_requirements' in framework:
        data_req = framework['data_requirements']
        if 'primary_data' in data_req:
            sample_size = data_req['primary_data'].get('observations', 0)
            if sample_size < 100:
                stat_validation['issues'].append(
                    f"样本量可能不足: {sample_size}, 建议 ≥ 100"
                )
                stat_validation['sample_size_adequate'] = False

    return stat_validation

def generate_method_compatibility_matrix(framework):
    """生成方法兼容性矩阵"""
    methods = set()
    hypothesis_methods = {}

    # 收集所有验证方法
    if 'main_hypotheses' in framework:
        for h_id, hypothesis in framework['main_hypotheses'].items():
            if 'sub_hypotheses' in hypothesis:
                for sub_id, sub_hypothesis in hypothesis['sub_hypotheses'].items():
                    if 'validation_methods' in sub_hypothesis:
                        hypothesis_key = f"{h_id}.{sub_id}"
                        hypothesis_methods[hypothesis_key] = sub_hypothesis['validation_methods']
                        methods.update(sub_hypothesis['validation_methods'])

    # 创建兼容性矩阵
    methods_list = sorted(list(methods))
    compatibility_matrix = pd.DataFrame(
        index=hypothesis_methods.keys(),
        columns=methods_list,
        dtype=bool
    )

    for hyp, method_list in hypothesis_methods.items():
        for method in methods_list:
            compatibility_matrix.loc[hyp, method] = method in method_list

    return compatibility_matrix

def assess_resource_adequacy(framework):
    """评估资源充足性"""
    resource_assessment = {
        'adequate': True,
        'recommendations': [],
        'risk_factors': []
    }

    if 'resources' in framework:
        resources = framework['resources']

        # 检查人力资源
        if 'human_resources' in resources:
            hr = resources['human_resources']
            total_analysts = hr.get('data_analysts', 0) + hr.get('research_assistants', 0)

            if total_analysts < 2:
                resource_assessment['risk_factors'].append(
                    "分析人员数量可能不足，建议至少2名"
                )

        # 检查技术资源
        if 'technical_resources' in resources:
            tech = resources['technical_resources']

            if 'computing_power' in tech:
                comp_power = tech['computing_power']
                if '8GB' in comp_power or '4GB' in comp_power:
                    resource_assessment['recommendations'].append(
                        "建议增加内存至16GB以上，以处理大规模数据分析"
                    )

    if 'timeline' in framework:
        total_weeks = sum(
            int(phase.get('duration', '0周').replace('周', ''))
            for phase in framework['timeline'].values()
        )

        if total_weeks > 12:
            resource_assessment['risk_factors'].append(
                f"项目周期较长 ({total_weeks}周)，需要考虑人员持续投入"
            )

    return resource_assessment

def create_validation_report(framework):
    """创建完整的验证报告"""
    report = {
        'validation_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'framework_info': framework.get('research_framework', {}),
        'structure_validation': validate_framework_structure(framework),
        'coverage_analysis': check_hypothesis_coverage(framework),
        'statistical_validation': validate_statistical_requirements(framework),
        'resource_assessment': assess_resource_adequacy(framework)
    }

    # 生成方法兼容性矩阵
    try:
        compatibility_matrix = generate_method_compatibility_matrix(framework)
        report['method_compatibility'] = compatibility_matrix.to_dict()
    except Exception as e:
        report['method_compatibility_error'] = str(e)

    return report

def print_validation_summary(report):
    """打印验证摘要"""
    print("=" * 60)
    print("研究假设框架验证报告")
    print("=" * 60)
    print(f"验证时间: {report['validation_time']}")

    # 框架信息
    framework_info = report['framework_info']
    print(f"\n框架版本: {framework_info.get('version', 'N/A')}")
    print(f"总假设数: {framework_info.get('total_hypotheses', 'N/A')}")
    print(f"子假设数: {framework_info.get('sub_hypotheses', 'N/A')}")
    print(f"样本规模: {framework_info.get('sample_size', 'N/A')}")

    # 结构验证
    struct_val = report['structure_validation']
    print(f"\n结构完整性: {'✓' if struct_val['structure_complete'] else '✗'}")
    if struct_val['missing_components']:
        print(f"缺失组件: {', '.join(struct_val['missing_components'])}")
    if struct_val['errors']:
        print("错误:")
        for error in struct_val['errors'][:3]:  # 只显示前3个
            print(f"  - {error}")

    # 覆盖度分析
    coverage = report['coverage_analysis']
    print(f"\n假设覆盖度: {coverage['coverage_rate']:.1%}")
    print(f"已覆盖假设: {coverage['hypotheses_with_methods']}/{coverage['total_hypotheses']}")

    # 方法分布
    print("\n验证方法分布:")
    methods_dist = coverage['methods_distribution']
    for method, count in sorted(methods_dist.items(), key=lambda x: x[1], reverse=True)[:5]:
        print(f"  {method}: {count}次")

    # 统计验证
    stat_val = report['statistical_validation']
    print(f"\n统计要求: {'✓' if not stat_val['issues'] else '⚠'}")
    if stat_val['issues']:
        print("统计问题:")
        for issue in stat_val['issues']:
            print(f"  - {issue}")

    # 资源评估
    resource_assess = report['resource_assessment']
    print(f"\n资源充足性: {'✓' if resource_assess['adequate'] else '⚠'}")
    if resource_assess['risk_factors']:
        print("风险因子:")
        for risk in resource_assess['risk_factors']:
            print(f"  - {risk}")

    print("\n" + "=" * 60)

def save_validation_report(report, output_path):
    """保存验证报告"""
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"验证报告已保存至: {output_path}")
    except Exception as e:
        print(f"保存报告失败: {e}")

def main():
    """主函数"""
    # 文件路径
    base_path = Path(__file__).parent
    framework_path = base_path / "hypothesis_framework.json"
    report_path = base_path / "framework_validation_report.json"

    # 加载框架
    framework = load_hypothesis_framework(framework_path)
    if not framework:
        return

    # 生成验证报告
    report = create_validation_report(framework)

    # 打印摘要
    print_validation_summary(report)

    # 保存报告
    save_validation_report(report, report_path)

    # 生成方法兼容性矩阵文件
    try:
        compatibility_matrix = generate_method_compatibility_matrix(framework)
        matrix_path = base_path / "method_compatibility_matrix.csv"
        compatibility_matrix.to_csv(matrix_path, encoding='utf-8-sig')
        print(f"方法兼容性矩阵已保存至: {matrix_path}")
    except Exception as e:
        print(f"生成兼容性矩阵失败: {e}")

if __name__ == "__main__":
    main()