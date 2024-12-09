# LLM 迁移分析
- [PyTorch transformers LLM 模型迁移生成 atb 浮点模型](#pytorch-transformers-llm-模型迁移生成-atb-浮点模型)
  - [限定条件](#限定条件)
  - [环境说明](#环境说明)
  - [参数说明](#参数说明)
- [ATB python 迁移示例](#atb-python-迁移示例)
  - [Transformers LLaMA 迁移到 ATB python 模型](#transformers-llama-迁移到-atb-python-模型)
  - [Transformers LLaMA 迁移到 ATB python 量化模型](#transformers-llama-迁移到-atb-python-量化模型)
- [输出大模型迁移分析报告](#输出大模型迁移分析报告)
***

## PyTorch transformers LLM 模型迁移生成 atb 浮点模型
- 由 PyTorch transformers LLM 模型迁移生成 atb 浮点模型，包括 model、layer 层代码，以及相应的 cpp 与 h 文件
- 迁移后需要基于加速库 ATB 实现，因此支持的 oprations 限定在 ATB 已有算子

### 限定条件
- **适用于 transformers 包，支持类似 LLaMA、QWEN 的典型 LLM 模型结构迁移，以及 LLaVA 等 VL 模型迁移**
- **当前 MindIE python 接口发布包基于 python 3.10/ python 3.11，迁移功能也限定 python3.10/ python 3.11；且 transformers 版本需要支持对应模型的 FX 构图，即 `transformers.utils.fx.symbolic_trace` 接口**
- **使用最新的 mindIE B032 版本需要适配transformer==4.45.2**
- **ATB Python 模型当前硬件限定 Atlas 800I A2 / 800T A2 / 900 A2 / 300I / 300I Pro / 300I Duo** 

### 环境说明
- 安装 msit
- ATB Python 模型迁移需要安装 MindIE
- 准备待迁移的 transformers 模型目录


### 参数说明
```sh
msit llm transform [-h] -s SOURCE [-atb ATB_MODEL_PATH] [--enable-sparse] [--to-python] [--to-quant]
                   [--quant-disable-names QUANT_DISABLE_NAMES] [-a] [-l {debug,info,warning,error,fatal,critical}]
```

| 参数名                 | 描述                                                                                                                                                                | 必选 |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- |
| -s, --source           | 指定待迁移的代码路径，支持指定文件夹，将迁移文件夹下所有不包含 `quant` 的文件；或指定单独的 cpp 文件，将迁移该 cpp 文件，以及同名的 h 文件                          | 是   |
| -a, --analyze          | 指定是否需要输出大模型迁移分析报告，不指定则不输出                                                                                                                  | 否   |
| -atb, --atb_model_path | 指定待调用的 cpp 代码路径。支持指定文件夹，参数指定为目录时目录下必须只存在一个cpp文件和一个h文件；或指定为文件，文件同级目录下必须存在同文件名的 cpp 文件和 h 文件 | 否   |
| --enable-sparse        | 指定迁移为稀疏量化模型，不指定则迁移为量化模型                                                                                                                      | 否   |
| --to-python, -py       | 指定在 Torch 模型迁移到 ATB 模型场景下，迁移为 ATB python 接口模型                                                                                                  | 否   |
| --to-quant, -quant     | 指定在 Torch 模型迁移到 ATB python 接口模型场景下，迁移为量化模型，**需要配合 `--to-python` 使用**                                                                      | 否   |
| --quant-disable-names  | 文件或 ',' 分割的字符串，指定在 Torch 模型迁移到 ATB python 接口量化模型场景下，量化回退层的名称；**需要配合 `--to-python` 与 `--to-quant` 使用**；默认值 None 表示回退 `lm_head` 层 | 否   |
| -l, --log-level        | 指定log level，默认为 info，可选值 debug, info, warning, error, fatal, critical                                                                                     | 否   |
| -h, --help             | 命令行参数帮助信息|  否 |
***

## ATB python 迁移示例
### Transformers LLaMA 迁移到 ATB python 模型
- 从 huggingface 获取相应 LLaMA 模型
- **迁移生成 ATB python 浮点模型**，将生成迁移完成的 ATB python 模型代码 py 文件，以及模型配置参数，并给出调用示例
- 如果迁移报错，可以使用 export ASDOPS_LOG_LEVEL=INFO，export ASDOPS_LOG_TO_STDOUT=1 打印日志查看报错信息
  ```sh
  msit llm transform -s test_llama/ -py
  # ...
  # ==============================
  # Saved to: llamaforcausallm_atb_float.py
  #
  # ==============================
  # atb_model config:
  # {'vocab_size': 32000, 'num_attention_heads': 32, 'head_dim': 32, 'max_batch_size': 1, 'max_seq_len': 1024}
  #
  # ==============================
  # Run like:
  #
  # python3 -c "
  # import torch, torch_npu
  # import llamaforcausallm_atb_float
  # from msit_llm.transform.torch_to_atb_python import ATBModel
  # 
  # atb_model = ATBModel(llamaforcausallm_atb_float.Model())
  # weights = torch.load('$WEIGHT_PATH')  # Use actual WEIGHT_PATH
  # atb_model.set_weights(weights)
  # 
  # input_len = 32
  # out = atb_model.forward(input_ids=torch.arange(input_len),position_ids=torch.arange(input_len))
  # print(out)
  # "
  #
  # ==============================
  # End-to-end inference example saved to: run.py
  # Execute by: python run.py
  ```
  参照输出的 `Run like:` 部分，导入生成的 py 文件，并调用推理
  ```py
  import torch, torch_npu
  import llamaforcausallm_atb_float
  from msit_llm.transform.torch_to_atb_python import ATBModel

  atb_model = ATBModel(llamaforcausallm_atb_float.Model())
  weights = torch.load('test_llama/state_dict.pt')  # Use actual WEIGHT_PATH
  atb_model.set_weights(weights)

  input_len = 32
  out = atb_model.forward(input_ids=torch.arange(input_len),position_ids=torch.arange(input_len))
  print({kk: vv.shape for kk, vv in out.items()})
  # {'output': torch.Size([32, 32000])}
  ```
  也可直接运行 python run.py 调用推理
  ```sh
  python run.py

  # ==============================
  # Input: 好雨知时节，当春
  # Output: 好雨知时节，当春乃发生。
  ```
    | 参数名          | 描述                                                                                                                                                                | 必选 |
  |--------------| ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |----|
  | -i, --inputs | 多模态模型推理中需要的对于输入图片的文字描述，默认值为"Who's there?"                            | 否  |
  | -w, --weight | 多模态模型的权重路径，默认使用输入的模型路径中的浮点权重| 否  |
  | -h, --help   | 命令行参数帮助信息| 否  |
### Transformers LLaMA 迁移到 ATB python 量化模型
- 从 huggingface 获取相应 LLaMA 模型
- **需要相应量化权重**
- **迁移生成 ATB python 量化模型**，将生成迁移完成的 ATB python 量化模型代码 py 文件，以及模型配置参数，并给出调用示例
  ```sh
  msit llm transform -s test_llama/ -py -quant
  # ...
  # calling convert_to_quant, quant_disable_names = ['lm_head']
  # ==============================
  # Saved to: llamaforcausallm_atb_quant.py
  #
  # ==============================
  # atb_model config:
  # {'vocab_size': 32000, 'num_attention_heads': 32, 'head_dim': 32, 'max_batch_size': 1, 'max_seq_len': 1024}
  #
  # ==============================
  # Run like:
  #
  # python3 -c "
  # import torch, torch_npu
  # import llamaforcausallm_atb_quant
  # from msit_llm.transform.torch_to_atb_python import ATBModel
  # 
  # atb_model = ATBModel(llamaforcausallm_atb_quant.Model())
  # weights = torch.load('$WEIGHT_PATH')  # Use actual WEIGHT_PATH
  # atb_model.set_weights(weights)
  # 
  # input_len = 32
  # out = atb_model.forward(input_ids=torch.arange(input_len),position_ids=torch.arange(input_len))
  # print(out)
  # "
  ```
  参照输出的 `Run like:` 部分，导入生成的 py 文件，并调用推理
  ```py
  import torch, torch_npu
  import llamaforcausallm_atb_quant
  from msit_llm.transform.torch_to_atb_python import ATBModel

  atb_model = ATBModel(llamaforcausallm_atb_quant.Model())
  weights = torch.load('test_llama/quant_state_dict.pt')  # Use actual WEIGHT_PATH
  atb_model.set_weights(weights)

  input_len = 32
  out = atb_model.forward(input_ids=torch.arange(input_len),position_ids=torch.arange(input_len))
  print({kk: vv.shape for kk, vv in out.items()})
  # {'output': torch.Size([32, 32000])}
  ```

### Transformers LLava 迁移到 ATB python 模型
- 从 huggingface 获取相应 LLava 模型  
（注：transformers==4.44.2）
- **迁移生成 ATB python 浮点模型**，将生成迁移完成的 ATB python 模型代码 py 文件，以及模型配置参数，并给出调用示例
  ```sh
  msit llm transform -s test_llava/ -py
  # ...
  # ==============================
  # Saved to: llamaforcausallm_atb_float.py
  #
  # ==============================
  # atb_model config:
  # {'vocab_size': 32000, 'num_attention_heads': 32, 'head_dim': 32, 'max_batch_size': 1, 'max_seq_len': 1024}
  #
  # ==============================
  # Run like:
  #
  # python3 -c "
  # import torch, torch_npu
  # import llamaforcausallm_atb_float
  # from msit_llm.transform.torch_to_atb_python import ATBModel
  # 
  # atb_model = ATBModel(llamaforcausallm_atb_float.Model())
  # weights = torch.load('$WEIGHT_PATH')  # Use actual WEIGHT_PATH
  # atb_model.set_weights(weights)
  # 
  # input_len = 32
  # out = atb_model.forward(input_ids=torch.arange(input_len),position_ids=torch.arange(input_len))
  # print(out)
  # "
  #
  # ==============================
  # End-to-end inference example saved to: run_vl.py
  # Execute by: python run_vl.py
  ```
  可直接运行 python run_vl.py 调用推理
  ```sh
  python run_vl.py -i {image_path} -t "text"
  ```
  
  | 参数名                 | 描述                                                                                                                                                                | 必选 |
  | ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- |
  | -i, --image           | 多模态模型推理中需要的图片路径                          | 是   |
  | -t, --text          | 多模态模型推理中需要的对于输入图片的文字描述，默认值为"Describe the image."                                                                                                           | 否   |
  | -w, --weight             | 多模态模型的权重路径，默认使用输入的模型路径中的浮点权重，可更改为量化后权重路径|  否 |
  | -h, --help             | 命令行参数帮助信息|  否 |
***


## 输出大模型迁移分析报告
- 在大模型迁移时，工具支持输出大模型使用DAG获取的更加细粒度的模型结构json文件，及DAG模型算子是否能获取对应的加速库算子以支持大模型迁移的算子支持度csv文件。
- 执行示例
  ```shell
  msit llm transform -s {SOURCE} -a
  ```
