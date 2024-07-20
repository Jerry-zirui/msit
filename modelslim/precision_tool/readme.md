# Precision Tool 使用方法说明
### 简单的例子
```python
from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM
from precision_tool import PrecisionTest
import torch

if __name__ == '__main__':
    model_path = "meta-llama/Llama-2-7b-chat-hf"
    model = AutoModelForCausalLM.from_pretrained(model_path, use_safetensors=True)
    tokenizer_params = {
        'revision': None,
        'use_fast': True,
        'padding_side': 'left',
        'truncation_side': 'left',
        'trust_remote_code': True
    }
    tokenizer = AutoTokenizer.from_pretrained(model_path, **tokenizer_params)
    precision_test = PrecisionTest(model, tokenizer, "boolq", 1, "npu", shot=5)
    precision_test.test()

```
### 接口介绍
#### 实例创建接口
```python
def __init__(self, model, tokenizer, dataset, batch_size, hardware_type,
             tokenizer_return_type_id=False):
    """
    @param model:
        llm to run the test, should be an instance of transformers.PreTrainedModel
    @param dataset:
        dataset to test precision
    @param batch_size:
        batch_size to run inference
    @param hardware_type:
        currently only npu is supported
    @param tokenizer_return_type_id:
        tokenizer return token type id
    @param shot
        shot to test precision
    """
```
其中
  + model: 待测试模型，当前需要为可采用 Transformers 库加载的模型
  + tokenizer: 与 model 配套的 tokenizer
  + dataset: 待测试数据集，当前支持 ceval_0_shot/ceval_5_shot/boolq/humaneval/mmlu/truthfulqa
  + hardware_type: 当前**仅**支持传入"npu"
  + tokenizer_return_type_id: 当输入 Bert 类型接口时需要传入 True，具体可以根据接口运行的反馈来确定
  + shot: 精度测试时使用的shot值，当前只对mmlu数据集生效
#### 测试结果接口
```python
def test(self):
```