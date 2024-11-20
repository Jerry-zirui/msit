# 使用说明

graph_analyze 可以用来分析图，当前提供了如下几种功能：

* stat：查看图的结点统计信息（每种类型的结点共有多少个）
* find：根据算子类型查找结点
* detect circle：检查图上是否有环
* extract：抽取子图，根据特定的结点按照一定的规则抽取子图
* strip：去掉图上的常量，对于权值超大的图，回导致解析图的时间很长，甚至解析失败，通过此命令往往可以使图的size降低到原来的1/10或更低

规划支持功能：

* find：支持查找subgraph
* compare：比较两张图

## 安装方法

```bash
# 源码安装：先下载源码，进到源码目录
pip install ./msit
msit install graph_analyze
```

* msit历史版本提供whl包进行安装，可以参考：[历史版本安装](#历史版本安装)

## 查看图上结点的统计信息

例如dump图的文件名为`ge_onnx_00449_graph_101_Build.pbtxt`，则查看图的统计信息的命令为：

```bash
msit graph_analyze stat --input=ge_onnx_00449_graph_101_Build.pbtxt
load from ge_onnx_00449_graph_101_Build.pbtxt
graph stat:
        ge:Add = 11
        ge:AddN = 102
        ge:ApplyMomentumD = 269
        ge:ArgMaxD = 24
        ge:AssignAdd = 1
        ge:AtomicAddrClean = 1
        ge:BNTrainingReduceGrad = 97
        ge:BNTrainingUpdate = 97
        ge:BNTrainingUpdateGrad = 97
        ge:BiasAdd = 13
...

```

显式出来的内容分别为结点类型和该类型结点在图上的数量，通过此命令，可以快速拿到一幅图的概要信息。
v在确认两张图是否一致、查看融合规则是否生效等场景下，是一个较为快捷的确认方法。

## 抽取图

当pbtxt非常大时，使用Netron将其打开会十分耗时，甚至无法打开，而往往我们只需要查看图的一部分，抽取功能，可以按需抽取图的一小部分。

抽取子图的命令为`extract`，总体来说，抽取子图的方法分为两类，基于节点名的扩散抽取，以及基于起始和结束结点的区间抽取。
扩散抽取和区间抽取可以单独使用，也可以共同使用。

### 扩散抽取

#### 扩散抽取的一般方法

可以通过指定一个到多个节点名的方式，并基于结点向前或向后做扩散，做子图的抽取，
例如图的文件名为`ge_onnx_00449_graph_101_Build.pbtxt`，我想以结点`Loss/GreaterEqual`为中心，想前后各扩散3层，执行命令：

```bash
msit graph_analyze extract --input=ge_onnx_00449_graph_101_Build.pbtxt --name=Loss/GreaterEqual --layer_number=3

```

输入该命令后，工具依次做了几件事情：

1. 加载图文件`ge_onnx_00449_graph_101_Build.pbtxt`
2. 从图上查找名称为`Loss/GreaterEqual`的结点
3. 以结点`Loss/GreaterEqual`为中心，想输入方向、输出方向，循环查找所有的输入、输出结点，找3层为止，将所有找到的结点去重、保存下来
4. 将所有找到的结点dump成图
5. 查找所有找到的结点的输入输出结点，同样将其dump到图中

执行完成后，在`ge_onnx_00449_graph_101_Build.pbtxt`同级目录，会生成一个`ge_onnx_00449_graph_101_Build_sub.pbtxt`的文件，此文件即为抽取出的子图。

关于抽取规则，通过下图的举例做详细说明。下图中(抽取示意图)，指定了蓝色为需要抽取的结点：

![抽取示意图](doc/extract.PNG)

绿色部分是第3步中，向输入、输出扩散3层找到的所有结点。
蓝色、绿色可以认为是我们需要抽取的图的“骨干”，黄色部分则是这些骨干结点的叶子结点，也会被一起抽取下来。
灰色结点不属于骨干结点，也没有与骨干结点直接相连，则不会被抽取下来。

值得注意的是黄色的结点A，此节点距离蓝色结点的距离也是3，但此节点却不属于骨干上的结点。
原因是结点A是“输出方向分支上的一个输入结点“，而循环查找时，输出方向的骨干结点只会继续向输出方向查找，所以A不在骨干结点中。
但由于A直连了骨干结点（结点2），因此A仍然会出现在抽取图中。

#### 取消dump叶子结点

在[扩散抽取的一般方法](#扩散抽取的一般方法)中提到的，叶子结点会跟随其直连的骨干结点一起被dump到抽取的图中。
如果不希望此行为发生，可以通过`--without_leaves`选项来杜绝叶子结点被dump到抽取图中。
从[抽取示意图](#抽取示意图)来看，指定了该选项后，只有蓝色和绿色结点会被抽取出来。

#### 中止抽取

有时做图抽取时，希望遇到某一类结点就停下来，此类场景很多，例如
* 图上出现了汇聚结点，例如`allreduce`、`noop`等，此类结点的特点是入度、出度非常大，在部分网络上一个结点的入度/出度可能会超过几千。如果抽取时经过了此结点，即使抽取的层数很少，也会导致抽取出的图非常大
* 希望遇到某一类结点或某个特定结点后，中止抽取

此时可以通过`--stop_xxx`指定中止抽取，例如`--stop_leaves_count=50`，指的是遇到某个骨干节点的入度/出度超出50时，停止继续向后抽取。
通过`--stop_name=xxx`、`--stop_type=ge:Identity`可指定停止的结点名字或类型。
这两个选项可以多次使用，例如`--stop_type=ge:Identity --stop_type=ge:Conv2D`指定了遇到`Identity`或着`Conv2D`时，停止继续向后抽取。

#### 单向抽取

如果只希望从某个结点开始，只向前或向后做单向抽取，可以通过指定`--only_forward`或`--only-backward`指定，forward和backward的方向为：

![forward_backward](doc/fw_bw.PNG)

### 区间抽取的方法
该方法需指定一组到多组起始结点和终止结点，dump出起始到终止结点中间的所有结点。


## 参数详解

### 通用参数

|参数名| 参数作用        |
|----|-------------|
|--input| 读取的.pbtxt文件 |
|--output| 生成的.pbtxt子图 |

### find 参数

| 参数名    | 参数作用                  |
|--------|-----------------------|
| --type | 查找图中是否存在该node type并打印 |

### extract 参数

|参数名| 参数作用                         |
|----|------------------------------|
|--start_node| 区间抽取的起始节点                    |
|--end_node| 区间抽取的终止节点                    |
|--name| 基于该中心节点名做扩散抽取                |
|--layer_number| 中心节点向前/向后抽取的层数               |
|--only_forward| 只向前抽取                        |
|--only_backward| 只向后抽取                        |
|--without_leaves| 不抽取叶子节点                      |
|--stop_name| 搜索到该node name时，终止抽取          |
|--stop_type| 搜索到该node type时，终止抽取          |
|--stop_leaves_count| 遇到某个骨干节点的入度/出度超出该值时，停止继续向后抽取 |

