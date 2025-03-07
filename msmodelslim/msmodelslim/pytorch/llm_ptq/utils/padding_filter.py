import functools
from contextlib import contextmanager
from typing import Type, Callable, Set

import torch

from .attention_mask_manager import get_current_attention_mask

# 全局变量，用于存储所有注册的类
_registered_classes: Set[Type] = set()
# 用于存储类的原始__call__函数
_original_calls = {}


def create_padding_filter(original_call: Callable) -> Callable:
    """创建处理padding的包装函数"""

    @functools.wraps(original_call)
    def wrapped_call(self, *args, **kwargs):
        # 获取输入参数
        hidden_states = kwargs.get('hidden_states', args[0] if args else None)
        if hidden_states is None:
            return original_call(self, *args, **kwargs)

        # 从manager获取attention_mask
        attention_mask = get_current_attention_mask()
        if attention_mask is None:
            return original_call(self, *args, **kwargs)

        # 保存原始形状
        original_shape = hidden_states.shape

        # 展开batch维度并过滤padding
        expanded_input = filter_padding_tokens_flatten(hidden_state=hidden_states, attention_mask=attention_mask)

        # 替换输入参数
        if 'hidden_states' in kwargs:
            kwargs['hidden_states'] = expanded_input
        else:
            args = (expanded_input,) + args[1:]

        # 执行原始调用
        output = original_call(self, *args, **kwargs)

        # 恢复原始形状
        restored_output = unflatten_and_restore_padding(filtered_hidden_state=output, attention_mask=attention_mask)

        return restored_output

    return wrapped_call


def register_padding_filter(cls: Type) -> Type:
    """
    注册需要在padding_filter_context中应用padding filter的类。
    这个装饰器只是将类添加到注册表中，不会立即修改类的行为。
    只有在padding_filter_context中，注册的类才会使用padding filter。
    """
    _registered_classes.add(cls)
    return cls


@contextmanager
def padding_filter_context():
    """
    上下文管理器，用于临时应用padding filter。
    在此上下文中，所有通过register_padding_filter注册的类的__call__函数
    都会被替换为包装后的函数。退出上下文后恢复原始函数。
    """
    try:
        # 保存所有注册类的原始__call__函数并应用padding filter
        for cls in _registered_classes:
            if cls not in _original_calls:  # 避免嵌套上下文重复保存
                _original_calls[cls] = cls.__call__
                cls.__call__ = create_padding_filter(_original_calls[cls])
        yield
    finally:
        # 恢复所有保存的原始__call__函数
        for cls in _registered_classes:
            if cls in _original_calls:
                cls.__call__ = _original_calls[cls]
        _original_calls.clear()


def filter_padding_tokens_flatten(hidden_state, attention_mask):
    """
    基于 attention_mask 过滤 hidden_state 中的 padding token。
    假设 hidden_state 的前两维是 [batch_size, sequence_length]，其余维度可以是任意的。

    参数:
        hidden_state (torch.Tensor): 形状为 (batch_size, sequence_length, ...)。
        attention_mask (torch.Tensor): 形状为 (batch_size, sequence_length)。

    返回:
        filtered_hidden_state (torch.Tensor): 过滤后的 hidden_state，形状为 (num_real_tokens, ...)。
    """
    # 获取 hidden_state 的形状
    batch_size, sequence_length = hidden_state.shape[:2]
    extra_dims = hidden_state.shape[2:]  # 其余维度

    # 展开 hidden_state 和 attention_mask
    hidden_state_flatten = hidden_state.view(batch_size * sequence_length,
                                             *extra_dims)  # 形状: (batch_size * sequence_length, ...)
    attention_mask_flatten = attention_mask.view(-1)  # 形状: (batch_size * sequence_length,)

    # 过滤 padding token
    filtered_hidden_state = hidden_state_flatten[attention_mask_flatten.bool()]

    return filtered_hidden_state


def unflatten_and_restore_padding(filtered_hidden_state, attention_mask):
    """
    将过滤后的展平 Tensor 恢复回原始形状，并根据 attention_mask 填充回对应位置。

    参数:
        filtered_hidden_state (torch.Tensor): 形状为 (num_real_tokens, ...)。
        attention_mask (torch.Tensor): 形状为 (batch_size, sequence_length) 的掩码。

    返回:
        restored_hidden_state (torch.Tensor): 形状为 (batch_size, sequence_length, ...)。
    """
    # 1. 从 attention_mask 获取原始形状
    batch_size, sequence_length = attention_mask.shape
    # 获取过滤后的 Tensor 的特征维度（例如 hidden_dim）
    extra_dims = filtered_hidden_state.shape[1:]  # 排除第一维（num_real_tokens）

    # 2. 初始化全零的恢复矩阵
    restored_shape = (batch_size, sequence_length) + extra_dims
    restored_hidden_state = torch.zeros(restored_shape,
                                        dtype=filtered_hidden_state.dtype,
                                        device=filtered_hidden_state.device)

    # 3. 获取有效位置的布尔掩码（展平为一维）
    mask_flatten = attention_mask.view(-1).bool()  # 形状: [batch_size * sequence_length]

    # 4. 将恢复矩阵展平，并将有效数据填充到正确位置
    restored_flatten = restored_hidden_state.view(-1, *extra_dims)  # 形状: [batch_size*seq_len, ...]
    restored_flatten[mask_flatten] = filtered_hidden_state  # 关键操作：按掩码填充

    # 5. 恢复原始形状并返回
    return restored_hidden_state
