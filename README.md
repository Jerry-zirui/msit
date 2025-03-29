# 🚨 重要通知 

1. msit 重构中，支持的功能如下：
   - 精度工具 (probe) 模块 - dump：ONNX、TensorFlow (.pb, saved_model)、Caffe 模型。

2. 暂不支持其他功能测试。
3. 新老 **msit 精度工具**版本并行中，预计于 **2025.12.30** 下线 **msit 精度工具老版本**。

# 🧰 MindStudio Inference Tools

![Build Status](https://img.shields.io/badge/build-passing-brightgreen)
![Commit Activity](https://img.shields.io/badge/commit%20activity-high-red)
![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)

MindStudio Inference Tools (msit)，昇腾推理工具链。 【Powered by MindStudio】

## 推理精度工具

昇腾统一的推理精度工具包，为客户提供一体化开发工具，支持精度调试、性能调优。

[msit 老版本](./msit/)

[msit 新版本](./inference_tools/msit/)

## 推理量化工具

昇腾模型压缩加速工具，一个以加速为目标、压缩为技术、昇腾为根本的工具。

[msModelSlim](./msmodelslim/)

## 推理服务化

[msserverprofiler](./msserverprofiler/)
