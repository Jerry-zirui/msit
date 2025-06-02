from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
import os
import torch
try:
    import torch_npu
    from torch_npu.contrib import transfer_to_npu
    npu_available = True
except:
    npu_available = False
import functools
from safetensors.torch import save_model, load_model
from tqdm import tqdm
from accelerate import dispatch_model
from contextlib import nullcontext
import gc
import logging
import re
from typing import List, Any

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.processors.flat_quant import FlatQuantQuantizerConfig
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.models import get_model_bridge
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.processors.flat_quant import quantize_model

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.utils.utils import seed_everything, to_device

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.processors.flat_quant import get_trainable_parameters

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.llm_ptq_utils import QuantType

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.models.model_bridge_registry import get_model_bridge
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.models.model_utils import (get_module_by_name, 
                                                                                      RunnerStopExecution)

def empty_cache():
    if npu_available:
        torch.npu.empty_cache()
    else:
        torch.cuda.empty_cache()


def mse_loss(x, y):
    return torch.mean((x - y) ** 2)


def get_device_str(device):
    if isinstance(device, int):
        device = str(device)
    if npu_available:
        if not device.startswith("npu"):
            return "npu:" + device
        else:
            return device
    else:
        if not device.startswith("cuda"):
            return "cuda:" + device
        else:
            return device

def print_param_state(params, logger):
    for name, param_list in params.items():
        for i, param in enumerate(param_list) :
            logger_str = f"{name} {i} sum:{param.float().sum().item():.5f}"
            # logger_str += f" max:{param.abs().float().max().item():.5f}"
            logger_str += f" min:{param.abs().float().min().item():.5f}"
            logger_str += f" shape:{param.shape}"
            logger_str += f" dtype:{param.dtype}"
            logger.debug(logger_str)


class TrainingConfig:
    """训练配置类，封装所有训练相关的配置"""
    def __init__(self, args):
        self.seed = args.seed
        self.epochs = args.epochs
        self.flat_lr = args.flat_lr
        self.warmup = args.warmup
        self.deactive_amp = args.deactive_amp
        self.amp_dtype = args.amp_dtype
        self.quant_by_quant = args.quant_by_quant
        
        # 设置训练数据类型和上下文
        if self.deactive_amp:
            self.dtype = torch.float32
            self.traincast = nullcontext
        else:
            if self.amp_dtype == "bfloat16":
                self.dtype = torch.bfloat16
            elif self.amp_dtype == "float16":
                self.dtype = torch.float16
            else:
                raise ValueError(f"Invalid AMP dtype: {self.amp_dtype}")
            
            if npu_available:
                self.traincast = functools.partial(torch.amp.autocast, device_type="npu", dtype=self.dtype)
            else:
                self.traincast = functools.partial(torch.amp.autocast, device_type="cuda", dtype=self.dtype)


class ModelAdapter:
    """模型适配器，处理不同模型的差异化操作，包含原LayerRuner的功能"""
    def __init__(self, model, args):
        self.model = model
        self.args = args
        self.default_device = model.device
        self.hf_device_map = getattr(model, "hf_device_map", None)
        self._prepare_model()
        self.model_bridge = self._create_bridge()
        # 合并LayerRuner的功能
        self._init_layers()

    def _prepare_model(self):
        """准备模型：设置eval模式，禁用梯度"""
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
            
    def _create_bridge(self):
        """创建模型桥接器"""
        model_bridge = get_model_bridge(self.model)
        model_bridge.analyze_structure()
        return model_bridge
    
    def _init_layers(self):
        """初始化层相关属性，原LayerRuner的功能"""
        layers_name = self.model_bridge.get_layers()
        self.layers = get_module_by_name(self.model, layers_name)
        self.num_layers = len(self.layers)

    def get_model_bridge(self):
        """获取模型桥接器"""
        return self.model_bridge

    def prepare_first_layer_input(self, data_list):
        """准备第一层输入，捕获任意参数，原LayerRuner的功能"""
        first_layer_data = {'inputs': [], 'kwargs_list': []}
        
        def hook_fn(module, args, kwargs):
            # 捕获位置参数和关键字参数
            first_layer_data['inputs'].append(args)
            first_layer_data['kwargs_list'].append(kwargs)
            raise RunnerStopExecution
        
        hook_handle = self.layers[0].register_forward_pre_hook(hook_fn, with_kwargs=True)
        
        try:
            for data in data_list:
                try:
                    self._run_calibration(data)
                except RunnerStopExecution:
                    pass
        finally:
            hook_handle.remove()
        self.model.cpu()
        return first_layer_data

    def _run_calibration(self, input_data):
        """运行校准前向传播"""
        if isinstance(input_data, tuple) or isinstance(input_data, list):
            with torch.no_grad():
                self.model(*input_data)
        elif isinstance(input_data, dict):
            with torch.no_grad():
                self.model(**input_data)

    def get_layer_by_index(self, index):
        """获取指定层的名称"""
        return self.model_bridge.get_layer_by_index(index)

    def create_quantizer(self, model_bridge, layer_map):
        """创建量化器"""
        config = FlatQuantQuantizerConfig(
            w_bits=self.args.w_bits, 
            a_bits=self.args.a_bits, 
            w_asym=self.args.w_asym, 
            a_asym=self.args.a_asym, 
            lwc=self.args.lwc, 
            lac=self.args.lac, 
            a_groupsize=self.args.a_groupsize,
            w_autoround=self.args.w_autoround,
            add_diag=self.args.add_diag,
            diag_alpha=self.args.diag_alpha,
            diag_relu=self.args.diag_relu,
            tran_type="inv" if self.args.direct_inv else "svd"
        )
        
        quantizer = quantize_model(model_bridge, layer_map, config)
            
        return quantizer
        
    def get_layer_device(self, layer_idx):
        """获取指定层的设备"""
        if self.hf_device_map is not None:
            # 多设备情况，从device_map获取
            layer_name = f"model.layers.{layer_idx}"
            if layer_name in self.hf_device_map:
                return self.hf_device_map[layer_name]
        return self.default_device

    def finalize_model(self, quantizer):
        """完成模型设置：绑定权重，设置评估模式，分发模型"""
        self.model.tie_weights()
        
        if hasattr(self.model, "hf_device_map"):
            dispatch_model(self.model, self.model.hf_device_map)
        quantizer.to_eval_mode()

class DataPreparer:
    """数据准备器，负责处理校准数据"""
    def __init__(self, model_adapter, training_config):
        self.model_adapter = model_adapter
        self.training_config = training_config
        
    def prepare_calibration_data(self, calib_data, model_adapter):
        """准备校准数据"""
        # 获取第一层输入
        first_layer_data = model_adapter.prepare_first_layer_input(calib_data)
        
        layer_inputs = first_layer_data['inputs']
        layer_kwargs_list = first_layer_data['kwargs_list']
        nsamples = len(layer_inputs)
        
        # 数据信息
        data_info = {
            'layer_inputs': layer_inputs,
            'layer_kwargs_list': layer_kwargs_list,
            'nsamples': nsamples
        }

        return data_info


class LayerTrainer:
    """单层训练器，负责单个层的量化训练"""
    def __init__(self, training_config):
        self.config = training_config
        self.loss_fn = torch.nn.MSELoss()
        
    def extract_fp_outputs(self, layer, layer_inputs, data_info, device):
        """提取FP模型输出"""
        fp_outs = []
        with torch.no_grad():
            layer.float()
            for j in range(data_info['nsamples']):
                # 移动位置参数到设备
                device_args = []
                for arg in layer_inputs[j]:
                    if isinstance(arg, torch.Tensor):
                        device_args.append(arg.to(device))
                    else:
                        device_args.append(arg)
                
                # 移动关键字参数到设备
                device_kwargs = {}
                for key, value in data_info['layer_kwargs_list'][j].items():
                    if isinstance(value, torch.Tensor):
                        device_kwargs[key] = value.to(device)
                    else:
                        device_kwargs[key] = value
                
                fp_out = layer(*device_args, **device_kwargs)[0].cpu()
                fp_outs.append(fp_out)
        return fp_outs
        
    def setup_optimizer(self, trainable_params, data_info):
        """设置优化器和学习率调度器"""
        optimizer = torch.optim.AdamW(trainable_params)
        scheduler_main = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=self.config.epochs * data_info['nsamples'], 
            eta_min=self.config.flat_lr * 1e-3
        )
        
        if self.config.warmup:
            scheduler_warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.01, total_iters=16
            )
            scheduler = torch.optim.lr_scheduler.ChainedScheduler([scheduler_warmup, scheduler_main])
        else:
            scheduler = scheduler_main
            
        return optimizer, scheduler
        
    def train_layer(self, layer, layer_inputs, fp_outs, data_info, device, quantizer, layer_idx, logger):
        """训练单个层"""
        params, trainable_params, need_train = get_trainable_parameters(layer, self.config.flat_lr)
        
        if not need_train:
            return self._convert_outputs_to_inputs(fp_outs)
            
        optimizer, scheduler = self.setup_optimizer(trainable_params, data_info)
        quant_outputs = []
        
        for epoch in range(self.config.epochs):
            mse = 0
            epoch_outputs = []
            
            for j in range(data_info['nsamples']):
                # 移动位置参数到设备
                device_args = []
                for arg in layer_inputs[j]:
                    if isinstance(arg, torch.Tensor):
                        device_args.append(arg.to(device))
                    else:
                        device_args.append(arg)
                
                # 移动关键字参数到设备
                device_kwargs = {}
                for key, value in data_info['layer_kwargs_list'][j].items():
                    if isinstance(value, torch.Tensor):
                        device_kwargs[key] = value.to(device)
                    else:
                        device_kwargs[key] = value
                
                with self.config.traincast():
                    quant_output = layer(*device_args, **device_kwargs)[0]
                    loss = self.loss_fn(quant_output, fp_outs[j].to(quant_output.device))
                    mse += loss.detach().cpu().item()
                    
                    logger.debug(f"layer {layer_idx} iter {epoch}, mse: {mse:.8f}, loss: {loss:.8f}")
                    
                    loss = loss / loss.clone().detach()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    scheduler.step()
                    epoch_outputs.append(quant_output.detach().cpu())
                    
            cur_lr = optimizer.state_dict()['param_groups'][0]['lr']
            logger.info(f"layer {layer_idx} iter {epoch}, lr {cur_lr:.8f}, mse: {mse:.8f}")
            quant_outputs = epoch_outputs
            
        if self.config.quant_by_quant:
            return self._convert_outputs_to_inputs(quant_outputs)
        else:
            return self._convert_outputs_to_inputs(fp_outs)
    
    def _convert_outputs_to_inputs(self, outputs):
        """将层输出转换为下一层的输入格式"""
        # 将输出转换为下一层输入的格式 (args, kwargs)
        converted_inputs = []
        for output in outputs:
            # 通常第一个位置参数是主要的hidden_states
            converted_inputs.append([output])
        return converted_inputs


class FlatQuantTrainer:
    """FlatQuant训练器主类"""
    def __init__(self, model, args, logger):
        self.model_adapter = ModelAdapter(model, args)
        self.training_config = TrainingConfig(args)
        self.layer_trainer = LayerTrainer(self.training_config)
        self.data_preparer = DataPreparer(self.model_adapter, self.training_config)
        self.logger = logger
        self.args = args
        
    def train(self, calib_data, layer_map):
        """主训练流程"""
        seed_everything(self.training_config.seed)
        
        # 准备模型
        model_bridge = self.model_adapter.get_model_bridge()
        
        # 准备数据
        data_info = self.data_preparer.prepare_calibration_data(calib_data, self.model_adapter)
        
        # 创建量化器
        quantizer = self.model_adapter.create_quantizer(model_bridge, layer_map)
        
        # 准备训练数据
        empty_cache()
        
        # 转换输入数据类型
        float_layer_inputs = []
        quant_layer_inputs = []
        
        for args in data_info['layer_inputs']:
            float_args = []
            quant_args = []
            for arg in args:
                if isinstance(arg, torch.Tensor):
                    float_args.append(arg.to(self.training_config.dtype))
                    quant_args.append(arg.to(self.training_config.dtype))
                else:
                    float_args.append(arg)
                    quant_args.append(arg)
            float_layer_inputs.append(float_args)
            quant_layer_inputs.append(quant_args)
        
        self.logger.info(self.model_adapter.model)
        
        # 逐层训练
        for i in tqdm(range(self.model_adapter.num_layers)):
            device = self.model_adapter.get_layer_device(i)
            layer = self.model_adapter.layers[i].to(device)
            
            # 保存原始数据类型
            dtype_dict = {name: param.dtype for name, param in layer.named_parameters()}
            dtype_dict.update({name: buf.dtype for name, buf in layer.named_buffers()})
            # 提取FP输出
            quantizer.to_org_mode()
            fp_outs = self.layer_trainer.extract_fp_outputs(layer, float_layer_inputs, data_info, device)
            empty_cache()
            
            # 训练量化模型
            quantizer.to_calib_mode(prefix=self.model_adapter.get_layer_by_index(i))
            output_data = self.layer_trainer.train_layer(
                layer, quant_layer_inputs, fp_outs, data_info, device, quantizer, i, self.logger
            )
            
            # 更新输入数据
            if self.training_config.quant_by_quant and output_data != fp_outs:
                quant_layer_inputs = output_data
                float_layer_inputs = output_data
            else:
                # 如果没有训练或不使用quant_by_quant，使用FP输出作为下一层输入
                fp_inputs = self.layer_trainer._convert_outputs_to_inputs(fp_outs)
                if output_data != fp_outs:
                    quant_layer_inputs = fp_inputs
                float_layer_inputs = fp_inputs
                
            # 恢复层状态
            layer.cpu()
            for name, param in layer.named_parameters():
                param.requires_grad = False
                if name in dtype_dict:
                    param.data = param.to(dtype_dict[name])
            for name, buf in layer.named_buffers():
                if name in dtype_dict:
                    buf.data = buf.to(dtype_dict[name])
            empty_cache()
            
        self.model_adapter.finalize_model(quantizer)
        empty_cache()


def train_flatquant(model, calib_data, layer_map, args, logger):
    """重构后的训练函数，现在只是FlatQuantTrainer的包装器"""
    trainer = FlatQuantTrainer(model, args, logger)
    trainer.train(calib_data, layer_map)
