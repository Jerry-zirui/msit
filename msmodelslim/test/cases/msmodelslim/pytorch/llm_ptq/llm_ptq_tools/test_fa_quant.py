import pytest
import torch
import logging
from unittest.mock import MagicMock, patch
from transformers import PretrainedConfig  # 新增导入
from unittest.mock import Mock

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.fa_quant import (
    TensorType,
    QKVQuantizer,
    FAQuantizer,
    configure_fa,
    enable_fa_calibration,
    disable_fa_calibration,
    enable_fa_quantizer_record,
    collect_fa_quantizer_record,
    export_fa_quant_params,
    is_attn_module_and_then_check_quantizer,
    ForwardFactory,
    install_fa_quantizer,
    AttentionType
)

@pytest.fixture
def mock_config():
    # 使用spec参数确保mock对象通过类型检查
    config = MagicMock(spec=PretrainedConfig)
    config.model_type = "test_model"
    config.num_attention_heads = 8
    config.hidden_size = 64
    config.num_key_value_heads = 8
    return config

@pytest.fixture
def mock_logger():
    return logging.getLogger("test")

@pytest.fixture
def qkv_quantizer():
    return QKVQuantizer()

@pytest.fixture
def fa_quantizer(mock_config, mock_logger):
    return FAQuantizer(mock_config, mock_logger)

def test_qkv_quantizer_update_given_samples_when_support_recall_window_then_updates_min_max(qkv_quantizer):
    qkv_quantizer.configure(bit=8, sym=True, num_head=8, ratio=0.9999)
    samples = torch.randn(2, 8, 10, 8)  # batch, head, seq, dim
    
    with patch('msmodelslim.pytorch.llm_ptq.llm_ptq_tools.fa_quant._SUPPORT_RECALL_WINDOW', True):
        with patch('msmodelslim.pytorch.llm_ptq.llm_ptq_tools.fa_quant.recall_window') as mock_recall:
            mock_recall.return_value = (torch.zeros(16, 1), torch.ones(16, 1))
            qkv_quantizer.update(samples, tp_size=2)
            assert qkv_quantizer._min_values is not None
            assert qkv_quantizer._max_values is not None

def test_qkv_quantizer_update_given_samples_when_no_support_recall_window_then_updates_min_max(qkv_quantizer):
    qkv_quantizer.configure(bit=8, sym=True, num_head=8, ratio=0.9999)
    samples = torch.randn(2, 8, 10, 8)  # batch, head, seq, dim
    
    with patch('msmodelslim.pytorch.llm_ptq.llm_ptq_tools.fa_quant._SUPPORT_RECALL_WINDOW', False):
        qkv_quantizer.update(samples, tp_size=2)
        assert qkv_quantizer._min_values is not None
        assert qkv_quantizer._max_values is not None

def test_qkv_quantizer_is_calibrated_given_no_calibration_when_called_then_returns_false(qkv_quantizer):
    assert not qkv_quantizer.is_calibrated()

def test_qkv_quantizer_is_calibrated_given_calibrated_when_called_then_returns_true(qkv_quantizer):
    qkv_quantizer.scale = torch.tensor([1.0])
    qkv_quantizer.offset = torch.tensor([0.0])
    assert qkv_quantizer.is_calibrated()

# 针对 FAQuantizer.__init__ 的测试
from typing import Type
from pytest import raises

def test_fa_quantizer_configure_given_valid_params_when_called_then_configures_observers(fa_quantizer):
    fa_quantizer.configure(bit=8, sym=True, tp_size=2)
    assert fa_quantizer.q_observer.bit == 8
    assert fa_quantizer.k_observer.bit == 8
    assert fa_quantizer.v_observer.bit == 8

# 针对 install_fa_quantizer 的测试
def test_install_fa_quantizer_given_model_when_called_then_installs_quantizers(mock_config, mock_logger):
    model = MagicMock()
    attn_module = MagicMock()
    attn_module.__class__.__name__ = "Attention"
    model.named_modules.return_value = [("attn", attn_module)]
    
    with patch('msmodelslim.pytorch.llm_ptq.llm_ptq_tools.fa_quant.ForwardFactory.get_forward_adapter') as mock_adapter:
        mock_adapter.return_value = lambda x: x
        install_fa_quantizer(model, mock_config, mock_logger)
        assert hasattr(attn_module, 'fa_quantizer')


def test_install_fa_quantizer_should_warn_when_already_installed(mock_config, mock_logger):
    model = MagicMock()
    attn_module = MagicMock()
    attn_module.fa_quantizer = MagicMock()  # 模拟已安装情况
    attn_module.__class__.__name__ = "Attention"
    model.named_modules.return_value = [("attn", attn_module)]
    
    with patch.object(mock_logger, "warning") as mock_log:
        install_fa_quantizer(model, mock_config, mock_logger)
        mock_log.assert_called_with("Module attn already has FAQuantizer installed.")

@pytest.mark.parametrize("class_name", [
    "MMSingleStreamBlock",
    "MMDoubleStreamBlock",
    "CustomAttention"
])

def test_install_fa_quantizer_should_match_different_module_types(class_name, mock_config, mock_logger):
    model = MagicMock()
    attn_module = MagicMock()
    attn_module.__class__.__name__ = class_name
    model.named_modules.return_value = [("attn", attn_module)]
    
    install_fa_quantizer(model, mock_config, mock_logger)
    assert hasattr(attn_module, "fa_quantizer")

def test_forward_factory_register_given_decorator_when_called_then_registers_adapter():
    @ForwardFactory.register("test_model", "test_attn")
    def test_adapter():
        pass
    
    assert ("test_model", "test_attn") in ForwardFactory._forward_adapters

def test_forward_factory_get_forward_adapter_given_registered_adapter_when_called_then_returns_adapter():
    def test_adapter():
        pass
    
    ForwardFactory._forward_adapters[("test_model", "test_attn")] = test_adapter
    assert ForwardFactory.get_forward_adapter("test_model", "test_attn") == test_adapter

def test_attention_type_enum_values_when_accessed_then_returns_correct_values():
    assert AttentionType.MHA.value == "mha"
    assert AttentionType.MQA.value == "mqa"
    assert AttentionType.GQA.value == "gqa"
    assert AttentionType.MLA.value == "mla"

def test_tensor_type_enum_values_when_accessed_then_returns_correct_values():
    assert TensorType.Q.value == "q"
    assert TensorType.K.value == "k"
    assert TensorType.V.value == "v"
    assert set(TensorType.get_values()) == {"q", "k", "v"}


# 针对 is_attn_module_and_then_check_quantizer 的专项测试
@pytest.mark.parametrize("class_name, add_quantizer, expected", [
    ("Attention", True, True),
    ("Attention", False, False),
    ("MMSingleStreamBlock", True, True),
    ("MMSingleStreamBlock", False, False),
    ("MMDoubleStreamBlock", True, True),
    ("MMDoubleStreamBlock", False, False),
    ("Linear", False, False),
    ("CustomAttentionLayer", False, False),
])
def test_is_attn_module_check_module_class_name(class_name, add_quantizer, expected, mock_config, mock_logger):
    # 使用规范化的Mock创建模块
    module = Mock(spec=torch.nn.Module)
    module.__class__.__name__ = class_name
    
    # 根据测试条件添加量化器
    if add_quantizer:
        # 使用符合类型要求的config
        valid_config = MagicMock(spec=PretrainedConfig)
        valid_config.model_type = "flux"  # 跳过类型检查的模型类型
        valid_config.num_attention_heads = 8
        valid_config.hidden_size = 64
        module.fa_quantizer = FAQuantizer(valid_config, mock_logger)

    # 执行断言
    assert is_attn_module_and_then_check_quantizer(module, "test_module") == expected

def test_is_attn_module_with_invalid_quantizer_type_should_raise_error():
    # 创建符合类名条件的模块
    module = Mock(spec=torch.nn.Module)
    module.__class__.__name__ = "Attention"
    
    # 设置非法类型的量化器
    module.fa_quantizer = "invalid_type"
    
    with pytest.raises(AttributeError) as excinfo:
        is_attn_module_and_then_check_quantizer(module, "test_module")
    
    # 验证错误消息包含关键内容
    assert "`FAQuantizer` is not detected" in str(excinfo.value)
    assert "check the modeling file" in str(excinfo.value)

def test_is_attn_module_with_valid_quantizer_should_return_true(mock_config, mock_logger):
    # 创建符合要求的量化器配置
    valid_config = MagicMock(spec=PretrainedConfig)
    valid_config.model_type = "flux"  # 特殊模型类型跳过类型检查
    valid_config.num_attention_heads = 8
    valid_config.hidden_size = 64
    
    # 创建测试模块
    module = Mock(spec=torch.nn.Module)
    module.__class__.__name__ = "Attention"
    module.fa_quantizer = FAQuantizer(valid_config, mock_logger)
    
    # 验证返回结果
    assert is_attn_module_and_then_check_quantizer(module, "test_module")