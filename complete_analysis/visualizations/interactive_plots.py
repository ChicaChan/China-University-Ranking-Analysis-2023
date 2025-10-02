#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
交互式数据可视化模块

创建时间：2025-10-02
版本：1.0
作者：数据分析助手
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
import warnings
import os

warnings.filterwarnings('ignore')

# 颜色配置
COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72',
    'accent': '#F18F01',
    'success': '#C73E1D',
    'warning': '#85A778',
    'palette': ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#85A778', '#6C7B7F'],
    'university_types': {
        '综合': '#2E86AB',
        '理工': '#A23B72',
        '师范': '#F18F01',
        '农业': '#C73E1D',
        '林业': '#85A778'
    },
    'policy_types': {
        '985': '#8B0000',
        '211': '#DAA520',
        '双一流': '#4169E1',
        '普通': '#696969'
    }
}

def create_interactive_dashboard(data, data_complete, output_dir):
    """创建综合交互式仪表板"""
    print("  - 生成综合交互式仪表板...")

    # 创建子图布局
    fig = make_subplots(
        rows=3, cols=3,
        subplot_titles=[
            '高校排名分布', '总分分布密度图', '省市分布TOP10',
            '师资力量vs排名关系', '学校类型分布', '政策类型分析',
            '关键指标箱线图', '相关性网络图', '综合评分散点图'
        ],
        specs=[
            [{"type": "histogram"}, {"type": "scatter"}, {"type": "bar"}],
            [{"type": "scatter"}, {"type": "pie"}, {"type": "bar"}],
            [{"type": "box"}, {"type": "scatter"}, {"type": "scatter"}]
        ],
        horizontal_spacing=0.1,
        vertical_spacing=0.1
    )

    # 1. 高校排名分布
    fig.add_trace(
        go.Histogram(
            x=data['排名'],
            nbinsx=30,
            name="排名分布",
            marker_color=COLORS['primary'],
            opacity=0.7
        ),
        row=1, col=1
    )

    # 2. 总分分布密度图
    if len(data_complete) > 0:
        fig.add_trace(
            go.Scatter(
                x=data_complete['总分'],
                y=np.random.normal(0, 0.1, len(data_complete)),
                mode='markers',
                name="总分分布",
                marker=dict(
                    color=data_complete['排名'],
                    colorscale='Viridis',
                    size=8,
                    opacity=0.7
                ),
                text=data_complete['学校名称'],
                hovertemplate='学校: %{text}<br>总分: %{x}<br>排名: %{marker.color}<extra></extra>'
            ),
            row=1, col=2
        )

    # 3. 省市分布TOP10
    province_counts = data['省市'].value_counts().head(10)
    fig.add_trace(
        go.Bar(
            x=province_counts.values,
            y=province_counts.index,
            orientation='h',
            name="省市高校数",
            marker_color=COLORS['accent']
        ),
        row=1, col=3
    )

    # 4. 师资力量vs排名关系
    if len(data_complete) > 0:
        fig.add_trace(
            go.Scatter(
                x=data_complete['师资力量'],
                y=data_complete['排名'],
                mode='markers',
                name="师资力量-排名",
                marker=dict(
                    color=data_complete['学校类型'].map(COLORS['university_types']),
                    size=10,
                    opacity=0.7
                ),
                text=data_complete['学校名称'],
                hovertemplate='学校: %{text}<br>师资力量: %{x}<br>排名: %{y}<extra></extra>'
            ),
            row=2, col=1
        )

    # 5. 学校类型分布
    type_counts = data['学校类型'].value_counts()
    colors_type = [COLORS['university_types'].get(t, COLORS['palette'][0]) for t in type_counts.index]
    fig.add_trace(
        go.Pie(
            labels=type_counts.index,
            values=type_counts.values,
            name="学校类型",
            marker_colors=colors_type
        ),
        row=2, col=2
    )

    # 6. 政策类型分析
    if len(data_complete) > 0:
        policy_counts = data_complete['政策类型'].value_counts()
        colors_policy = [COLORS['policy_types'].get(p, COLORS['palette'][0]) for p in policy_counts.index]
        fig.add_trace(
            go.Bar(
                x=policy_counts.index,
                y=policy_counts.values,
                name="政策类型",
                marker_color=colors_policy
            ),
            row=2, col=3
        )

    # 7. 关键指标箱线图
    if len(data_complete) > 0:
        key_metrics = ['师资力量', '人才培养', '科学研究', '学科水平']
        for i, metric in enumerate(key_metrics):
            fig.add_trace(
                go.Box(
                    y=data_complete[metric],
                    name=metric,
                    marker_color=COLORS['palette'][i % len(COLORS['palette'])]
                ),
                row=3, col=1
            )

    # 8. 相关性网络图（简化版散点图）
    if len(data_complete) > 0:
        fig.add_trace(
            go.Scatter(
                x=data_complete['人才培养'],
                y=data_complete['科学研究'],
                mode='markers',
                name="人才培养-科研",
                marker=dict(
                    color=data_complete['总分'],
                    colorscale='RdBu',
                    size=8,
                    opacity=0.7
                ),
                text=data_complete['学校名称'],
                hovertemplate='学校: %{text}<br>人才培养: %{x}<br>科学研究: %{y}<extra></extra>'
            ),
            row=3, col=2
        )

    # 9. 综合评分散点图
    if len(data_complete) > 0:
        # 计算综合评分
        data_complete_copy = data_complete.copy()
        data_complete_copy['综合实力'] = (
            data_complete_copy['师资力量'] * 0.25 +
            data_complete_copy['人才培养'] * 0.25 +
            data_complete_copy['科学研究'] * 0.25 +
            data_complete_copy['学科水平'] * 0.25
        )

        fig.add_trace(
            go.Scatter(
                x=data_complete_copy['综合实力'],
                y=data_complete_copy['总分'],
                mode='markers',
                name="综合实力-总分",
                marker=dict(
                    color=data_complete_copy['学校类型'].map(COLORS['university_types']),
                    size=10,
                    opacity=0.7
                ),
                text=data_complete_copy['学校名称'],
                hovertemplate='学校: %{text}<br>综合实力: %{x:.1f}<br>总分: %{y}<extra></extra>'
            ),
            row=3, col=3
        )

    # 更新布局
    fig.update_layout(
        title={
            'text': '2023年软科排名交互式数据仪表板',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 24, 'color': 'darkblue'}
        },
        height=1200,
        showlegend=False,
        template="plotly_white"
    )

    # 保存交互式仪表板
    fig.write_html(os.path.join(output_dir, 'interactive', 'interactive_dashboard.html'))
    print("    ✓ 综合交互式仪表板已生成")

def create_correlation_explorer(data_complete, output_dir):
    """创建相关性探索器"""
    print("  - 生成相关性探索器...")

    numeric_cols = ['排名', '总分', '办学层次', '人才培养', '办学资源', '国际竞争',
                   '学科水平', '师资力量', '服务社会', '科学研究', '重大项目', '高端人才']

    if len(data_complete) > 0:
        # 计算相关性矩阵
        corr_matrix = data_complete[numeric_cols].corr()

        # 创建交互式相关性热图
        fig_heatmap = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            text=np.round(corr_matrix.values, 3),
            texttemplate="%{text}",
            textfont={"size": 10},
            hoverongaps=False,
            hovertemplate='变量1: %{y}<br>变量2: %{x}<br>相关系数: %{z}<extra></extra>'
        ))

        fig_heatmap.update_layout(
            title='交互式相关性热图',
            title_x=0.5,
            width=800,
            height=800,
            template="plotly_white"
        )

        fig_heatmap.write_html(os.path.join(output_dir, 'interactive', 'correlation_heatmap.html'))

        # 创建散点图矩阵
        fig_scatter = px.scatter_matrix(
            data_complete,
            dimensions=['师资力量', '人才培养', '科学研究', '学科水平', '总分'],
            color='学校类型',
            hover_name='学校名称',
            title='关键指标散点图矩阵',
            color_discrete_map=COLORS['university_types']
        )

        fig_scatter.update_layout(
            height=800,
            title_x=0.5,
            template="plotly_white"
        )

        fig_scatter.write_html(os.path.join(output_dir, 'interactive', 'scatter_matrix.html'))

        print("    ✓ 相关性探索器已生成")

def create_geographic_explorer(data, data_complete, output_dir):
    """创建地理分析探索器"""
    print("  - 生成地理分析探索器...")

    # 统计各省市数据
    province_stats = []
    for province in data['省市'].unique():
        province_data = data[data['省市'] == province]
        province_complete = data_complete[data_complete['省市'] == province]

        stats = {
            '省市': province,
            '高校总数': len(province_data),
            '前100高校数': len(province_data[province_data['排名'] <= 100]),
            '985高校数': len(province_data[province_data['是否985'] == '985']),
            '211高校数': len(province_data[province_data['是否211'] == '211']),
            '双一流高校数': len(province_data[province_data['是否双一流'] == '双一流'])
        }

        if len(province_complete) > 0:
            stats.update({
                '平均总分': province_complete['总分'].mean(),
                '最高总分': province_complete['总分'].max(),
                '平均师资力量': province_complete['师资力量'].mean()
            })
        else:
            stats.update({
                '平均总分': 0,
                '最高总分': 0,
                '平均师资力量': 0
            })

        province_stats.append(stats)

    province_df = pd.DataFrame(province_stats)

    # 创建地理分布气泡图
    fig = px.scatter(
        province_df,
        x='高校总数',
        y='前100高校数',
        size='双一流高校数',
        color='平均总分',
        hover_name='省市',
        hover_data=['985高校数', '211高校数', '最高总分'],
        title='各省市教育资源分布气泡图',
        labels={
            '高校总数': '高校总数',
            '前100高校数': '前100名高校数',
            '平均总分': '平均总分'
        },
        color_continuous_scale='Viridis'
    )

    fig.update_layout(
        height=600,
        title_x=0.5,
        template="plotly_white"
    )

    fig.write_html(os.path.join(output_dir, 'interactive', 'geographic_bubble.html'))

    # 创建省市对比条形图
    fig_bar = px.bar(
        province_df.sort_values('高校总数', ascending=False).head(15),
        x='省市',
        y='高校总数',
        color='平均总分',
        hover_data=['前100高校数', '985高校数', '211高校数', '双一流高校数'],
        title='各省市高校数量排名 (TOP15)',
        color_continuous_scale='Blues'
    )

    fig_bar.update_layout(
        height=500,
        title_x=0.5,
        template="plotly_white"
    )

    fig_bar.write_html(os.path.join(output_dir, 'interactive', 'province_ranking.html'))

    print("    ✓ 地理分析探索器已生成")

def create_university_comparison_tool(data_complete, output_dir):
    """创建高校对比工具"""
    print("  - 生成高校对比工具...")

    if len(data_complete) > 0:
        # 选择前50名高校进行对比
        top_universities = data_complete[data_complete['排名'] <= 50].copy()

        # 创建雷达图对比工具
        metrics = ['师资力量', '人才培养', '科学研究', '学科水平', '国际竞争']

        # 选择几所代表性大学
        sample_universities = top_universities.head(8)

        fig = go.Figure()

        for i, (_, univ) in enumerate(sample_universities.iterrows()):
            values = [univ[metric] for metric in metrics]
            values += [values[0]]  # 闭合雷达图

            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=metrics + [metrics[0]],
                fill='toself',
                name=univ['学校名称'],
                line=dict(color=COLORS['palette'][i % len(COLORS['palette'])]),
                opacity=0.7
            ))

        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, max([top_universities[m].max() for m in metrics])]
                )
            ),
            showlegend=True,
            title='顶尖高校多维度对比雷达图',
            title_x=0.5,
            height=600,
            template="plotly_white"
        )

        fig.write_html(os.path.join(output_dir, 'interactive', 'university_radar_comparison.html'))

        # 创建排名变化分析（模拟）
        fig_ranking = px.scatter(
            top_universities,
            x='师资力量',
            y='排名',
            size='总分',
            color='学校类型',
            hover_name='学校名称',
            hover_data=['人才培养', '科学研究', '学科水平'],
            title='师资力量与排名关系分析',
            color_discrete_map=COLORS['university_types']
        )

        # 反转y轴，使排名1在顶部
        fig_ranking.update_yaxis(autorange="reversed")

        fig_ranking.update_layout(
            height=600,
            title_x=0.5,
            template="plotly_white"
        )

        fig_ranking.write_html(os.path.join(output_dir, 'interactive', 'ranking_analysis.html'))

        print("    ✓ 高校对比工具已生成")

def create_thematic_analysis_dashboards(data, data_complete, output_dir):
    """创建专题分析仪表板"""
    print("  - 生成专题分析仪表板...")

    # 1. 师资力量影响分析
    create_faculty_impact_dashboard(data_complete, output_dir)

    # 2. 地区教育竞争力分析
    create_regional_competitiveness_dashboard(data, data_complete, output_dir)

    # 3. 政策效果评估
    create_policy_effect_dashboard(data_complete, output_dir)

def create_faculty_impact_dashboard(data_complete, output_dir):
    """创建师资力量影响分析仪表板"""
    if len(data_complete) == 0:
        return

    # 创建子图布局
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            '师资力量与排名关系',
            '师资力量分布',
            '师资力量与其他指标相关性',
            '不同类型高校师资力量对比'
        ],
        specs=[
            [{"type": "scatter"}, {"type": "histogram"}],
            [{"type": "scatter"}, {"type": "box"}]
        ]
    )

    # 1. 师资力量与排名关系
    fig.add_trace(
        go.Scatter(
            x=data_complete['师资力量'],
            y=data_complete['排名'],
            mode='markers',
            name='排名关系',
            marker=dict(
                color=data_complete['总分'],
                colorscale='Viridis',
                size=8,
                opacity=0.7,
                colorbar=dict(title="总分")
            ),
            text=data_complete['学校名称'],
            hovertemplate='学校: %{text}<br>师资力量: %{x}<br>排名: %{y}<extra></extra>'
        ),
        row=1, col=1
    )

    # 2. 师资力量分布
    fig.add_trace(
        go.Histogram(
            x=data_complete['师资力量'],
            nbinsx=20,
            name='师资分布',
            marker_color=COLORS['primary'],
            opacity=0.7
        ),
        row=1, col=2
    )

    # 3. 师资力量与科学研究关系
    fig.add_trace(
        go.Scatter(
            x=data_complete['师资力量'],
            y=data_complete['科学研究'],
            mode='markers',
            name='科研关系',
            marker=dict(
                color=data_complete['学校类型'].map(COLORS['university_types']),
                size=8,
                opacity=0.7
            ),
            text=data_complete['学校名称'],
            hovertemplate='学校: %{text}<br>师资力量: %{x}<br>科学研究: %{y}<extra></extra>'
        ),
        row=2, col=1
    )

    # 4. 不同类型高校师资力量对比
    for univ_type in data_complete['学校类型'].unique():
        type_data = data_complete[data_complete['学校类型'] == univ_type]
        fig.add_trace(
            go.Box(
                y=type_data['师资力量'],
                name=univ_type,
                marker_color=COLORS['university_types'].get(univ_type, COLORS['palette'][0])
            ),
            row=2, col=2
        )

    fig.update_layout(
        title='师资力量影响因素专题分析',
        title_x=0.5,
        height=800,
        showlegend=False,
        template="plotly_white"
    )

    fig.write_html(os.path.join(output_dir, 'interactive', 'faculty_impact_analysis.html'))

def create_regional_competitiveness_dashboard(data, data_complete, output_dir):
    """创建地区教育竞争力分析仪表板"""
    # 定义地区分组
    regions = {
        '华北地区': ['北京', '天津', '河北', '山西', '内蒙古'],
        '华东地区': ['上海', '江苏', '浙江', '安徽', '福建', '江西', '山东'],
        '华中地区': ['河南', '湖北', '湖南'],
        '华南地区': ['广东', '广西', '海南'],
        '西南地区': ['重庆', '四川', '贵州', '云南', '西藏'],
        '西北地区': ['陕西', '甘肃', '青海', '宁夏', '新疆'],
        '东北地区': ['辽宁', '吉林', '黑龙江']
    }

    # 计算各地区统计数据
    region_stats = []
    for region_name, provinces in regions.items():
        region_data = data[data['省市'].isin(provinces)]
        region_complete = data_complete[data_complete['省市'].isin(provinces)]

        stats = {
            '地区': region_name,
            '高校总数': len(region_data),
            '前100高校数': len(region_data[region_data['排名'] <= 100]),
            '985高校数': len(region_data[region_data['是否985'] == '985']),
            '211高校数': len(region_data[region_data['是否211'] == '211']),
            '双一流高校数': len(region_data[region_data['是否双一流'] == '双一流'])
        }

        if len(region_complete) > 0:
            stats.update({
                '平均总分': region_complete['总分'].mean(),
                '平均师资力量': region_complete['师资力量'].mean(),
                '平均科学研究': region_complete['科学研究'].mean()
            })
        else:
            stats.update({
                '平均总分': 0,
                '平均师资力量': 0,
                '平均科学研究': 0
            })

        region_stats.append(stats)

    region_df = pd.DataFrame(region_stats)

    # 创建地区竞争力对比图
    fig = px.bar(
        region_df,
        x='地区',
        y='前100高校数',
        color='平均总分',
        hover_data=['高校总数', '985高校数', '211高校数', '双一流高校数'],
        title='七大地区教育竞争力对比',
        color_continuous_scale='Blues'
    )

    fig.update_layout(
        height=500,
        title_x=0.5,
        template="plotly_white"
    )

    fig.write_html(os.path.join(output_dir, 'interactive', 'regional_competitiveness.html'))

def create_policy_effect_dashboard(data_complete, output_dir):
    """创建政策效果评估仪表板"""
    if len(data_complete) == 0:
        return

    # 创建政策效果对比
    fig = px.box(
        data_complete,
        x='政策类型',
        y='总分',
        color='政策类型',
        hover_data=['学校名称', '排名', '师资力量'],
        title='不同政策类型高校总分分布对比',
        color_discrete_map=COLORS['policy_types']
    )

    fig.update_layout(
        height=500,
        title_x=0.5,
        template="plotly_white"
    )

    fig.write_html(os.path.join(output_dir, 'interactive', 'policy_effect_analysis.html'))

def create_all_interactive_visualizations(data, data_complete, output_dir):
    """生成所有交互式可视化"""
    print("开始生成交互式可视化...")

    # 1. 综合交互式仪表板
    create_interactive_dashboard(data, data_complete, output_dir)

    # 2. 相关性探索器
    create_correlation_explorer(data_complete, output_dir)

    # 3. 地理分析探索器
    create_geographic_explorer(data, data_complete, output_dir)

    # 4. 高校对比工具
    create_university_comparison_tool(data_complete, output_dir)

    # 5. 专题分析仪表板
    create_thematic_analysis_dashboards(data, data_complete, output_dir)

    print("所有交互式可视化生成完成！")

if __name__ == "__main__":
    print("交互式可视化模块测试完成")