# 多模态生成模型量化

## 模型介绍

[SD3](https://stability.ai/news/stable-diffusion-3) Stable Diffusion 3, 由stability.ai发布的强大的文本到图像模型，在多主题提示、图像质量和拼写功能方面的性能得到了大幅提升。

[Open-Sora-Plan v1.2](https://github.com/PKU-YuanGroup/Open-Sora-Plan) 是一个开源的多模态视频生成模型，由北大-兔展AIGC联合实验室共同发起，专注于高效视频生成任务。

[Flux.1](https://blackforestlabs.io/flux-1/)是由 Black Forest Labs 开发的一款开源的 120 亿参数的图像生成模型，它能够根据文本描述生成高质量的图像。

[HunyuanVideo](https://github.com/Tencent-Hunyuan/HunyuanVideo) 是腾讯发布的一种新颖的开源视频基础模型，它在视频生成方面的性能可与领先的闭源模型相媲美，甚至优于领先的闭源模型。

## 已验证量化模型
表中模型链接为对应权重地址。
| 模型 | 支持量化 |
|-----------|-----------|
| [SD3-Medium](https://huggingface.co/stabilityai/stable-diffusion-3-medium) | W8A8静态量化 |
| [Open-Sora-Plan v1.2](https://huggingface.co/LanguageBind/Open-Sora-Plan-v1.2.0) | W8A8静态量化 |
| [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev/tree/main) | W8A8静态量化，W8A8分时间步量化，FA3+W8A8动态量化 |
| [HunyuanVideo](https://huggingface.co/tencent/HunyuanVideo) | W8A8静态量化，W8A8分时间步量化，FA3+W8A8动态量化 |

## 环境配置
- 具体环境配置请参考[使用说明](../../README.md)
- 当前多模态生成模型统一接口依赖于pydantic库
  - pip install pydantic
- SD3-Medium依赖于diffusers库，可通过
  - pip install -U diffusers安装
- Open-Sora-Plan v1.2相关环境配置参考[MindIE/open_sora_planv1_2](https://modelers.cn/models/MindIE/open_sora_planv1_2)
  - pip install -r requirements.txt
  - pip install huggingface_hub==0.25.2
- Flux.1-dev相关环境配置参考[MindIE/FLUX.1-dev](https://modelers.cn/models/MindIE/FLUX.1-dev)
  - pip install -r requirements.txt
- HunyuanVideo相关环境配置参考[MindIE/hunyuan_video](https://modelers.cn/models/MindIE/hunyuan_video)
- - pip install -r requirements.txt

## 使用案例
使用量化前，需要加载模型和校准数据，其中加载模型依赖于diffusers库（如SD3）或多模态生成模型[魔乐社区](https://modelers.cn/models/)推理工程仓（如Open-Sora-Plan v1.2、Flux.1-dev、HunyuanVideo）
- Open-Sora-Plan v1.2推理工程仓：[MindIE/open_sora_planv1_2](https://modelers.cn/models/MindIE/open_sora_planv1_2)
- Flux.1-dev推理工程仓：[MindIE/FLUX.1-dev](https://modelers.cn/models/MindIE/FLUX.1-dev)
- HunyuanVideo推理工程仓[MindIE/hunyuan_video](https://modelers.cn/models/MindIE/hunyuan_video)

### W8A8静态量化
当前仅支持对多模态生成模型pipeline的transformer部分进行W8A8静态量化
#### SD3-Medium
校准数据的dump生成可参考[SD3校准数据获取方式](../../msmodelslim/pytorch/quant/ptq_tools/readme.md#%E6%A0%A1%E5%87%86%E6%95%B0%E6%8D%AE%E8%8E%B7%E5%8F%96%E6%96%B9%E5%BC%8F)
```python
# 导入模型库
from diffusers import StableDiffusion3Pipeline
import torch
from tqdm import tqdm as tqdm
from msmodelslim.quant.session.session import quant_model, SessionConfig
from msmodelslim.quant.session.session import M4ProcessorConfig, W8A8ProcessorConfig, W8A8QuantConfig, SaveProcessorConfig


# 加载完整pipeline
pipeline = StableDiffusion3Pipeline.from_pretrained("/path/to/stable-diffusion-3-medium-diffusers", torch_dtype=torch.float16).to('npu')

# 取量化transformer部分
model = pipeline.transformer

# 加载校准数据
calib_dataset = torch.load("/path/to/calib_data.pth", map_location='npu')

# 量化配置
session_cfg = SessionConfig(
    processor_cfg_map={
        "m4": M4ProcessorConfig(),
        "w8a8": W8A8ProcessorConfig(
            cfg = W8A8QuantConfig(
                act_method='minmax'
            ),
            disable_names=[]
        ),
        "save": SaveProcessorConfig(
            output_path='/path/to/save',
            safetensors_name=None,
            json_name=None,
            save_type=['safe_tensor'],
            part_file_size=None
        )
    },
    calib_data=calib_dataset,
    device='npu'
)

# python pydantic库自带的数据类型校验
session_cfg.model_validate(session_cfg)

# 量化模型
quant_model(model, session_cfg)
```

#### Open-Sora-Plan v1.2
Open-Sora-Plan v1.2的推理量化依赖于推理工程仓：[MindIE/open_sora_planv1_2](https://modelers.cn/models/MindIE/open_sora_planv1_2)，根据该工程仓完成配置后，在[inference.py](https://modelers.cn/models/MindIE/open_sora_planv1_2/blob/main/inference.py)中指定代码中间添加以下内容即可完成量化和推理，其中校准数据需要提前dump生成。
```python
# 开头添加import
from msmodelslim.quant.session.session import quant_model, SessionConfig
from msmodelslim.quant.session.session import M4ProcessorConfig, W8A8ProcessorConfig, W8A8QuantConfig, SaveProcessorConfig
from msmodelslim.tools.example_utils import get_disable_layer_names

############################ 源代码195行 logger.info('load model')
model = pipeline.transformer

# 加载校准数据，校准数据需要提前dump生成
calib_dataset = torch.load('/path/to/calib_data_93_720.pt', map_location=f'npu:{os.getenv('RANK', 0)}')

# 量化配置
session_cfg = SessionConfig(
    processor_cfg_map={
        "w8a8": W8A8ProcessorConfig(
            cfg = W8A8QuantConfig(
                act_method='minmax'
            ),
            disable_names=get_disable_layer_names(model, layer_include=None, layer_exclude=('*net.2*', '*adaln_single*'))
        ),
        "save": SaveProcessorConfig(
            output_path='/path/to/save',
            safetensors_name=None,
            json_name=None,
            save_type=['safe_tensor'],
            part_file_size=None
        )
    },
    calib_data=calib_dataset,
    device='npu'
)

# pydantic库自带的数据类型校验
session_cfg.model_validate(session_cfg)

# 量化模型
quant_model(model, session_cfg)
############################ 源代码196行 run_model_and_save_images(pipeline)
```
