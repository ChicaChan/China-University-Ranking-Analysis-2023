# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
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

os.makedirs(interactive_dir, exist_ok=True)

print(f"加载数据: {data.shape[0]} 所高校")
print(f"完整数据: {data_complete.shape[0]} 所高校")

# 1. 师资力量与排名关系分析
print("生成师资力量与排名关系分析...")

fig1 = px.scatter(
    data_complete,
    x='师资力量',
    y='排名',
    color='学校类型',
    size='总分',
    hover_name='学校名称',
    hover_data=['人才培养', '科学研究', '学科水平'],
    title='师资力量与排名关系分析（气泡大小=总分）',
    labels={'师资力量': '师资力量得分', '排名': '排名（数值越小排名越高）'}
)

fig1.update_yaxes(autorange="reversed")
fig1.update_layout(height=600, width=1000)
fig1.write_html(os.path.join(interactive_dir, 'faculty_ranking_analysis.html'))

# 2. 相关性热图
print("生成相关性热图...")

key_cols = ['排名', '总分', '师资力量', '人才培养', '科学研究', '学科水平', '国际竞争', '办学资源']
corr_matrix = data_complete[key_cols].corr()

fig2 = px.imshow(
    corr_matrix,
    text_auto=True,
    aspect="auto",
    title='关键指标相关性热图',
    color_continuous_scale='RdBu_r',
    zmin=-1,
    zmax=1
)

fig2.update_layout(height=600, width=700)
fig2.write_html(os.path.join(interactive_dir, 'correlation_heatmap.html'))

# 3. 地理分布气泡图
print("生成地理分布分析...")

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
        stats['平均总分'] = province_complete['总分'].mean()
        stats['平均师资力量'] = province_complete['师资力量'].mean()
    else:
        stats['平均总分'] = 0
        stats['平均师资力量'] = 0

    province_stats.append(stats)

province_df = pd.DataFrame(province_stats)

fig3 = px.scatter(
    province_df,
    x='高校总数',
    y='前100高校数',
    size='双一流高校数',
    color='平均总分',
    hover_name='省市',
    hover_data=['985高校数', '211高校数'],
    title='各省市教育资源分布（气泡大小=双一流高校数，颜色=平均总分）',
    labels={'高校总数': '高校总数', '前100高校数': '前100名高校数'},
    color_continuous_scale='Viridis'
)

fig3.update_layout(height=600, width=1000)
fig3.write_html(os.path.join(interactive_dir, 'geographic_bubble.html'))

# 4. 高校类型对比箱线图
print("生成高校类型对比...")

fig4 = px.box(
    data_complete,
    x='学校类型',
    y='总分',
    color='学校类型',
    hover_data=['学校名称', '排名', '师资力量'],
    title='不同类型高校总分分布对比',
    labels={'总分': '总分', '学校类型': '高校类型'}
)

fig4.update_layout(height=500, width=800)
fig4.write_html(os.path.join(interactive_dir, 'type_comparison.html'))

# 5. 排名分布条形图
print("生成排名分布分析...")

# 创建排名区间
bins = [0, 50, 100, 200, 300, 600]
labels = ['前50名', '51-100名', '101-200名', '201-300名', '300名以后']
data['排名区间'] = pd.cut(data['排名'], bins=bins, labels=labels, include_lowest=True)

ranking_counts = data['排名区间'].value_counts().sort_index()
ranking_df = pd.DataFrame({
    '排名区间': ranking_counts.index,
    '高校数量': ranking_counts.values
})

fig5 = px.bar(
    ranking_df,
    x='排名区间',
    y='高校数量',
    color='高校数量',
    title='各排名区间高校分布',
    color_continuous_scale='Blues'
)

fig5.update_layout(height=500, width=800)
fig5.write_html(os.path.join(interactive_dir, 'ranking_distribution.html'))

# 6. 综合仪表板（简化版）
print("生成综合仪表板...")

# 创建一个综合的可视化
fig6 = go.Figure()

# 添加散点图：师资力量 vs 排名
fig6.add_trace(go.Scatter(
    x=data_complete['师资力量'],
    y=data_complete['排名'],
    mode='markers',
    text=data_complete['学校名称'],
    marker=dict(
        size=data_complete['总分']/20,  # 调整气泡大小
        color=data_complete['总分'],
        colorscale='Viridis',
        showscale=True,
        colorbar=dict(title="总分")
    ),
    hovertemplate='<b>%{text}</b><br>' +
                  '师资力量: %{x}<br>' +
                  '排名: %{y}<br>' +
                  '<extra></extra>',
    name='高校分布'
))

# 添加回归线
z = np.polyfit(data_complete['师资力量'], data_complete['排名'], 1)
p = np.poly1d(z)
fig6.add_trace(go.Scatter(
    x=data_complete['师资力量'],
    y=p(data_complete['师资力量']),
    mode='lines',
    name='趋势线',
    line=dict(color='red', dash='dash')
))

fig6.update_layout(
    title='2023年软科排名综合分析<br><sub>师资力量与排名关系（气泡大小和颜色代表总分）</sub>',
    xaxis_title='师资力量得分',
    yaxis_title='排名（数值越小排名越高）',
    height=600,
    width=1000,
    hovermode='closest'
)

fig6.update_yaxes(autorange="reversed")
fig6.write_html(os.path.join(interactive_dir, 'comprehensive_dashboard.html'))

# 7. 关键指标对比雷达图
print("生成关键指标对比...")

# 选择前10名高校制作雷达图
top10 = data_complete.head(10)
metrics = ['师资力量', '人才培养', '科学研究', '学科水平', '国际竞争']

fig7 = go.Figure()

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
          '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

for i, (_, univ) in enumerate(top10.iterrows()):
    values = [univ[metric] for metric in metrics]
    values += [values[0]]  # 闭合雷达图

    fig7.add_trace(go.Scatterpolar(
        r=values,
        theta=metrics + [metrics[0]],
        fill='toself',
        name=univ['学校名称'],
        line_color=colors[i],
        opacity=0.6
    ))

fig7.update_layout(
    polar=dict(
        radialaxis=dict(
            visible=True,
            range=[30, 60]  # 根据数据范围调整
        )
    ),
    showlegend=True,
    title='前10名高校关键指标对比雷达图',
    height=700,
    width=900
)

fig7.write_html(os.path.join(interactive_dir, 'radar_comparison.html'))

print("交互式可视化生成完成!")
print(f"输出目录: {interactive_dir}")
print("生成的文件:")
files = [
    "faculty_ranking_analysis.html - 师资力量与排名关系分析",
    "correlation_heatmap.html - 相关性热图",
    "geographic_bubble.html - 地理分布气泡图",
    "type_comparison.html - 高校类型对比",
    "ranking_distribution.html - 排名分布",
    "comprehensive_dashboard.html - 综合仪表板",
    "radar_comparison.html - 雷达图对比"
]
for file in files:
    print(f"- {file}")

print("\n主要特点:")
print(f"- 师资力量与排名相关性: {data_complete['师资力量'].corr(data_complete['排名']):.3f}")
print(f"- 江苏省高校数量最多: {len(data[data['省市']=='江苏'])} 所")
print(f"- 理工类高校占比最大: {len(data[data['学校类型']=='理工'])} 所")
print(f"- 985高校: {len(data[data['是否985']=='985'])} 所")
print(f"- 211高校: {len(data[data['是否211']=='211'])} 所")
print(f"- 双一流高校: {len(data[data['是否双一流']=='双一流'])} 所")