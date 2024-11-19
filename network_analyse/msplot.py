from bokeh.plotting import figure, output_file, show, output_notebook
from bokeh.models import ColumnDataSource, HoverTool
from bokeh.palettes import Spectral6
from bokeh.transform import linear_cmap
from bokeh.models import BasicTicker, PrintfTickFormatter

import random
import numpy as np
import pandas as pd


colors = ["#f5e0de", "#f8bfba", "#faa69e", "#ff9389", "#f0776b"]

m = 6  # 行数
n = 6  # 列数
pos_dict = {}
ranks_relation_dict = {}


def get_rank_pos(rows=10, columns=10):
    global m  # 行数
    global n  # 列数
    global pos_dict

    m = rows
    n = columns
    for i in range(m):
        for j in range(n):
            rank_id = i * n + j
            x = j
            y = i
            pos_dict[rank_id] = (x, y)

    return pos_dict


def get_ranks_relation():
    global ranks_relation_dict
    # 自定义
    for i in range(m * n - 1):
        temp = {'pp': random.sample(range(0, m * n - 1), 3) + [i], 'tp': list(range(i, i + 8)), 'dp': random.sample(range(0, m * n - 1), 2) + [i]}
        ranks_relation_dict[i] = temp
    return ranks_relation_dict


def plot(rank_id = -1, metric = "time"):
    global m  # 行数
    global n  # 列数
    global pos_dict

    infolist = []
    for i in range(len(pos_dict)):
        infolist.append(round(random.uniform(1, 5), 2))
    source = ColumnDataSource(data=dict(
        ids=list(pos_dict.keys()),
        x=[coord[0] for coord in pos_dict.values()],
        y=[coord[1] for coord in pos_dict.values()],
        width=[0.8] * len(pos_dict),  # 假设每个矩形的宽度为1
        height=[0.8] * len(pos_dict),  # 假设每个矩形的高度为1
        time=infolist
    ))

    # 创建图形
    p = figure(title="网络拓扑图", sizing_mode = "stretch_both",
               tools="pan,wheel_zoom,box_zoom,reset", )

    p.xgrid.grid_line_color = None  # 隐藏x轴的网格线
    p.ygrid.grid_line_color = None  # 隐藏y轴的网格线
    p.xaxis.axis_label_text_font_size = "0px"  # 隐藏x轴标签
    p.yaxis.axis_label_text_font_size = "0px"  # 隐藏y轴标签
    p.xaxis.visible = False  # 隐藏x轴刻度
    p.yaxis.visible = False  # 隐藏y轴刻度

    # 绘制矩形
    r = p.rect(x='x', y='y', width='width', height='height', source=source,
               fill_color=linear_cmap(metric, colors, low=1, high=5),
               line_color=None)

    p.add_layout(r.construct_color_bar(
        major_label_text_font_size="7px",
        ticker=BasicTicker(desired_num_ticks=len(colors)),
        formatter=PrintfTickFormatter(format="%d ms"),
        label_standoff=6,
        border_line_color=None,
        padding=5,
    ), 'right')

    if rank_id != -1:
        # 画连线
        rank_dict = ranks_relation_dict.get(rank_id)

        rank_grey = list(pos_dict.keys())

        for rank in rank_dict['pp']:
            if rank in rank_grey:
                rank_grey.remove(rank)
        for rank in rank_dict['tp']:
            if rank in rank_grey:
                rank_grey.remove(rank)
        for rank in rank_dict['dp']:
            if rank in rank_grey:
                rank_grey.remove(rank)
        # 置灰
        x_grey = []
        y_grey = []
        for index in rank_grey:
            x_grey.append(pos_dict.get(index)[0])
            y_grey.append(pos_dict.get(index)[1])
        infolist_grey = []
        for i in range(len(rank_grey)):
            infolist_grey.append(round(random.uniform(1, 5), 2))

        source_grey = ColumnDataSource(data=dict(
            ids=rank_grey,
            x=x_grey,
            y=y_grey,
            width=[0.8] * len(x_grey),  # 假设每个矩形的宽度为1
            height=[0.8] * len(y_grey),  # 假设每个矩形的高度为1
            time=infolist_grey
        ))

        p.rect(x='x', y='y', width='width', height='height', source=source_grey,
               fill_color="#ececec",
               line_color=None)


        pp_x = []
        pp_y = []
        for rank in rank_dict['pp']:
            if rank in rank_grey:
                rank_grey.remove(rank)
            pp_x.append(pos_dict[rank][0])
            pp_y.append(pos_dict[rank][1])
        source_pp = ColumnDataSource(data=dict(
            ids=rank_dict['pp'],
            x=pp_x,
            y=pp_y,
            width=[0.8] * len(pp_x),  # 假设每个矩形的宽度为1
            height=[0.8] * len(pp_y),  # 假设每个矩形的高度为1
        ))
        p.line(pp_x, pp_y, line_width=2, line_dash='dashed', line_color='#3f98ce', legend_label="PP")
        p.circle(pp_x, pp_y, size=12, color="#3f98ce", alpha=0.2)

        tp_x = []
        tp_y = []
        for rank in rank_dict['tp']:
            if rank in rank_grey:
                rank_grey.remove(rank)
            tp_x.append(pos_dict[rank][0])
            tp_y.append(pos_dict[rank][1])
        p.line(tp_x, tp_y, line_width=2, line_dash='dashed', line_color='#42ccab', legend_label="TP")
        p.circle(tp_x, tp_y, size=12, color="#42ccab", alpha=0.2)

        dp_x = []
        dp_y = []
        for rank in rank_dict['dp']:
            if rank in rank_grey:
                rank_grey.remove(rank)
            dp_x.append(pos_dict[rank][0])
            dp_y.append(pos_dict[rank][1])
        p.line(dp_x, dp_y, line_width=2, line_dash='dashed', line_color='#eb17cb', legend_label="DP")
        p.circle(dp_x, dp_y, size=12, color="#eb17cb", alpha=0.2)

        p.rect(x=pos_dict[rank_id][0], y=pos_dict[rank_id][1], width=[0.8], height=[0.8], line_color="black",
               fill_color=None, line_width=1)

        p.legend.location = "bottom_center"
        p.legend.orientation = "horizontal"

    p.title.align = "center"
    p.text(x='x', y='y', text='ids', text_baseline='middle', text_align='center', text_color='black',
           text_font_size="7px", source=source)
    hover = HoverTool(tooltips=[("通信耗时", f"@{metric}"), ("计算耗时", "不知道"), ("free时间", "不知道"), ("device id", "0")])
    p.add_tools(hover)

    # 显示图形
    output_file("6.html")
    show(p)


def plot_zhifang():
    ranks=[]
    values=[]
    for i in range(m * n):
        ranks.append(f"rank{i}")
        values.append(random.randint(0, 100))

    data = {
        'Category': ranks,
        'Value': values
    }

    # 将数据转换为DataFrame并按Value排序
    df = pd.DataFrame(data)
    df_sorted = df.sort_values(by='Value', ascending=False)

    # 创建一个ColumnDataSource
    source = ColumnDataSource(df_sorted)

    # 创建直方图
    p = figure(x_range=source.data['Category'], title="耗时排序", toolbar_location=None, sizing_mode = "stretch_both",
               tools="pan,wheel_zoom,box_zoom,reset")

    # 绘制直方图
    p.vbar(x='Category', top='Value', width=0.9, source=source)

    # 显示图表
    output_notebook()
    # output_file("zhifang.html")
    show(p)


def plot_xiangzi():
    cats=[]
    for i in range(m * n):
        cats.append(f"{i}")
    yy = np.random.randn(2000)
    g = np.random.choice(cats, 2000)
    for i, l in enumerate(cats):
        yy[g == l] += i // 2
    df = pd.DataFrame(dict(score=yy, group=g))

    # 计算箱线图所需的统计数据
    groups = df.groupby('group')
    q1 = groups.quantile(q=0.25)
    q2 = groups.quantile(q=0.5)
    q3 = groups.quantile(q=0.75)
    iqr = q3 - q1
    upper = q3 + 1.5 * iqr
    lower = q1 - 1.5 * iqr

    # 定义异常值
    def outliers(group):
        return group[(group.score > upper.loc[group.name]['score']) | (group.score < lower.loc[group.name]['score'])][
            'score']

    out = groups.apply(outliers).dropna()

    # 创建图表
    p = figure(background_fill_color="#efefef", title="迭代耗时统计", x_range=cats, sizing_mode = "stretch_both",
               tools="pan,wheel_zoom,box_zoom,reset",)

    # 绘制箱线图的各个部分
    qmin = groups.quantile(q=0.00)
    qmax = groups.quantile(q=1.00)
    upper.score = [min([x, y]) for (x, y) in zip(list(qmax.loc[:, 'score']), upper.score)]
    lower.score = [max([x, y]) for (x, y) in zip(list(qmin.loc[:, 'score']), lower.score)]
    p.segment(cats, upper.score, cats, q3.score, line_color="black")
    p.segment(cats, lower.score, cats, q1.score, line_color="black")
    p.vbar(cats, 0.7, q2.score, q3.score, fill_color="#E08E79", line_color="black")
    p.vbar(cats, 0.7, q1.score, q2.score, fill_color="#3B8686", line_color="black")
    p.rect(cats, lower.score, 0.2, 0.01, line_color="black")
    p.rect(cats, upper.score, 0.2, 0.01, line_color="black")

    # 如果存在异常值，则绘制异常值
    # if not out.empty:
    #     outx = []
    #     outy = []
    #     for keys in out.index:
    #         outx.append(keys[0])
    #         outy.append(out.loc[keys[0]].loc[keys[1]])
    #     p.circle(outx, outy, size=6, color="#F38630", fill_alpha=0.6)

    # 设置图表的网格线和坐标轴
    p.xgrid.grid_line_color = None
    p.ygrid.grid_line_color = "white"
    p.grid.grid_line_width = 2
    p.xaxis.major_label_text_font_size = "16px"

    # 输出文件和显示图表
    output_notebook()
    output_file("xiangzi.html")
    show(p)

def run(metric, rows, columns, rank_id = -1):
    get_rank_pos(rows, columns)
    get_ranks_relation()
    plot(rank_id, metric)