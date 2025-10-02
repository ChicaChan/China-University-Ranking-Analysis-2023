# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
import os

warnings.filterwarnings('ignore')

# 加载数据
data_path = "F:/项目/数分项目/2023软科排名分析/data_storage/data.csv"
output_dir = "F:/项目/数分项目/2023软科排名分析/complete_analysis/visualizations"
interactive_dir = os.path.join(output_dir, 'interactive')

data = pd.read_csv(data_path, encoding='utf-8')
data['学校名称'] = data['学校名称'].str.strip()

# 创建完整数据集
numeric_cols = ['总分', '办学层次', '人才培养', '办学资源', '国际竞争',
               '学科水平', '师资力量', '服务社会', '科学研究', '重大项目', '高端人才']
data_complete = data.dropna(subset=numeric_cols)

# 创建政策类型和颜色映射
data_complete['政策类型'] = '普通'
data_complete.loc[data_complete['是否985'] == '985', '政策类型'] = '985'
data_complete.loc[data_complete['是否211'] == '211', '政策类型'] = '211'
data_complete.loc[data_complete['是否双一流'] == '双一流', '政策类型'] = '双一流'

# 创建数值映射用于颜色
policy_color_map = {'985': 0, '211': 1, '双一流': 2, '普通': 3}
data_complete['政策类型数值'] = data_complete['政策类型'].map(policy_color_map)

type_color_map = {'综合': 0, '理工': 1, '师范': 2, '农业': 3, '林业': 4}
data_complete['学校类型数值'] = data_complete['学校类型'].map(type_color_map)

os.makedirs(interactive_dir, exist_ok=True)

print(f"加载数据: {data.shape[0]} 所高校")
print(f"完整数据: {data_complete.shape[0]} 所高校")

# 1. 综合交互式仪表板
print("生成综合交互式仪表板...")

fig = make_subplots(
    rows=2, cols=3,
    subplot_titles=[
        '高校排名分布', '师资力量vs排名', '省市分布TOP10',
        '学校类型分布', '总分vs排名关系', '关键指标对比'
    ],
    specs=[
        [{"type": "histogram"}, {"type": "scatter"}, {"type": "bar"}],
        [{"type": "pie"}, {"type": "scatter"}, {"type": "bar"}]
    ]
)

# 排名分布
fig.add_trace(
    go.Histogram(x=data['排名'], nbinsx=30, name="排名分布", marker_color='#2E86AB'),
    row=1, col=1
)

# 师资力量vs排名
fig.add_trace(
    go.Scatter(
        x=data_complete['师资力量'],
        y=data_complete['排名'],
        mode='markers',
        text=data_complete['学校名称'],
        name="师资-排名",
        marker=dict(color=data_complete['总分'], colorscale='Viridis', size=8),
        hovertemplate='学校: %{text}<br>师资力量: %{x}<br>排名: %{y}<extra></extra>'
    ),
    row=1, col=2
)

# 省市分布
province_counts = data['省市'].value_counts().head(10)
fig.add_trace(
    go.Bar(
        x=province_counts.values,
        y=province_counts.index,
        orientation='h',
        name="省市分布",
        marker_color='#F18F01'
    ),
    row=1, col=3
)

# 学校类型分布
type_counts = data['学校类型'].value_counts()
fig.add_trace(
    go.Pie(
        labels=type_counts.index,
        values=type_counts.values,
        name="学校类型"
    ),
    row=2, col=1
)

# 总分vs排名关系
fig.add_trace(
    go.Scatter(
        x=data_complete['总分'],
        y=data_complete['排名'],
        mode='markers',
        text=data_complete['学校名称'],
        name="总分-排名",
        marker=dict(color=data_complete['政策类型数值'], colorscale='Set1', size=8),
        hovertemplate='学校: %{text}<br>总分: %{x}<br>排名: %{y}<extra></extra>'
    ),
    row=2, col=2
)

# 关键指标对比
key_metrics = ['师资力量', '人才培养', '科学研究', '学科水平']
means = [data_complete[col].mean() for col in key_metrics]
fig.add_trace(
    go.Bar(
        x=key_metrics,
        y=means,
        name="平均得分",
        marker_color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
    ),
    row=2, col=3
)

fig.update_layout(
    title='2023年软科排名交互式数据仪表板',
    height=800,
    showlegend=False
)

fig.write_html(os.path.join(interactive_dir, 'interactive_dashboard.html'))

# 2. 相关性探索器
print("生成相关性探索器...")

key_cols = ['排名', '总分', '师资力量', '人才培养', '科学研究', '学科水平', '国际竞争']
corr_matrix = data_complete[key_cols].corr()

fig_corr = go.Figure(data=go.Heatmap(
    z=corr_matrix.values,
    x=corr_matrix.columns,
    y=corr_matrix.columns,
    colorscale='RdBu',
    zmid=0,
    text=np.round(corr_matrix.values, 3),
    texttemplate="%{text}",
    hovertemplate='变量1: %{y}<br>变量2: %{x}<br>相关系数: %{z}<extra></extra>'
))

fig_corr.update_layout(
    title='交互式相关性热图',
    width=700,
    height=700
)

fig_corr.write_html(os.path.join(interactive_dir, 'correlation_explorer.html'))

# 3. 师资力量与排名深度分析
print("生成师资力量专题分析...")

fig_faculty = px.scatter(
    data_complete,
    x='师资力量',
    y='排名',
    color='学校类型',
    size='总分',
    hover_name='学校名称',
    hover_data=['人才培养', '科学研究', '学科水平'],
    title='师资力量与排名关系深度分析',
    labels={'师资力量': '师资力量得分', '排名': '排名（数值越小排名越高）'}
)

# 反转y轴，使排名1在顶部
fig_faculty.update_yaxis(autorange="reversed")
fig_faculty.update_layout(height=600)

fig_faculty.write_html(os.path.join(interactive_dir, 'faculty_ranking_analysis.html'))

# 4. 地理分析器
print("生成地理分析器...")

# 计算省市统计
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
            '平均师资力量': province_complete['师资力量'].mean()
        })
    else:
        stats.update({
            '平均总分': 0,
            '平均师资力量': 0
        })

    province_stats.append(stats)

province_df = pd.DataFrame(province_stats)

# 地理气泡图
fig_geo = px.scatter(
    province_df,
    x='高校总数',
    y='前100高校数',
    size='双一流高校数',
    color='平均总分',
    hover_name='省市',
    hover_data=['985高校数', '211高校数'],
    title='各省市教育资源分布气泡图',
    labels={'高校总数': '高校总数', '前100高校数': '前100名高校数'},
    color_continuous_scale='Viridis'
)

fig_geo.update_layout(height=600)
fig_geo.write_html(os.path.join(interactive_dir, 'geographic_explorer.html'))

# 5. 高校类型对比分析
print("生成高校类型对比分析...")

fig_type = px.box(
    data_complete,
    x='学校类型',
    y='总分',
    color='学校类型',
    hover_data=['学校名称', '排名', '师资力量'],
    title='不同类型高校总分分布对比',
    labels={'总分': '总分', '学校类型': '高校类型'}
)

fig_type.update_layout(height=500)
fig_type.write_html(os.path.join(interactive_dir, 'type_comparison.html'))

# 6. 散点图矩阵
print("生成散点图矩阵...")

fig_matrix = px.scatter_matrix(
    data_complete,
    dimensions=['师资力量', '人才培养', '科学研究', '学科水平', '总分'],
    color='学校类型',
    hover_name='学校名称',
    title='关键指标散点图矩阵'
)

fig_matrix.update_layout(height=800)
fig_matrix.write_html(os.path.join(interactive_dir, 'scatter_matrix.html'))

# 7. 政策效果分析
print("生成政策效果分析...")

# 政策类型分布
policy_counts = data_complete['政策类型'].value_counts()

fig_policy = go.Figure(data=[
    go.Bar(
        x=policy_counts.index,
        y=policy_counts.values,
        marker_color=['#8B0000', '#DAA520', '#4169E1', '#696969']
    )
])

fig_policy.update_layout(
    title='不同政策类型高校数量分布',
    xaxis_title='政策类型',
    yaxis_title='高校数量',
    height=400
)

fig_policy.write_html(os.path.join(interactive_dir, 'policy_analysis.html'))

print("交互式可视化生成完成!")
print(f"输出目录: {interactive_dir}")
print("生成的文件:")
print("- interactive_dashboard.html")
print("- correlation_explorer.html")
print("- faculty_ranking_analysis.html")
print("- geographic_explorer.html")
print("- type_comparison.html")
print("- scatter_matrix.html")
print("- policy_analysis.html")