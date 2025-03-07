import torch
import torch.nn as nn

from msmodelslim.pytorch.llm_ptq.utils.attention_mask_manager import attention_mask_context
from msmodelslim.pytorch.llm_ptq.utils.padding_filter import (
    register_padding_filter,
    padding_filter_context, filter_padding_tokens_flatten, unflatten_and_restore_padding
)


class DummyLayer(nn.Module):
    """用于测试的简单层"""

    def __init__(self):
        super().__init__()

    def forward(self, hidden_states):
        # 简单地将输入乘以2
        return hidden_states * 2


def test_padding_filter_context():
    """测试padding filter上下文管理器"""

    @register_padding_filter
    class TestLayer(nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, hidden_states):
            return hidden_states * 2

    # 创建测试数据
    hidden_states = torch.tensor([
        [[1, 10], [2, 20], [3, 30]],
        [[4, 40], [5, 50], [6, 60]]
    ])

    attention_mask = torch.tensor([
        [1, 1, 0],
        [1, 0, 0]
    ])

    layer = TestLayer()

    # 在上下文外部，应该使用原始函数
    output_outside = layer(hidden_states)
    expected_outside = hidden_states * 2
    assert torch.equal(output_outside, expected_outside)

    # 在上下文内部，应该使用包装后的函数
    with attention_mask_context(attention_mask), padding_filter_context():
        output_inside = layer(hidden_states)
        expected_inside = torch.tensor([
            [[2, 20], [4, 40], [0, 0]],
            [[8, 80], [0, 0], [0, 0]]
        ])
        assert torch.equal(output_inside, expected_inside)

    # 退出上下文后，应该恢复原始函数
    output_after = layer(hidden_states)
    expected_after = hidden_states * 2
    assert torch.equal(output_after, expected_after)


def test_multiple_layers_in_context():
    """测试在上下文中使用多个层"""

    @register_padding_filter
    class Layer1(nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, hidden_states):
            return hidden_states * 2

    @register_padding_filter
    class Layer2(nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, hidden_states):
            return hidden_states + 1

    # 创建测试数据
    hidden_states = torch.tensor([
        [[1, 10], [2, 20], [3, 30]],
        [[4, 40], [5, 50], [6, 60]]
    ])

    attention_mask = torch.tensor([
        [1, 1, 0],
        [1, 0, 0]
    ])

    layer1 = Layer1()
    layer2 = Layer2()

    # 在上下文中测试多个层的组合
    with attention_mask_context(attention_mask), padding_filter_context():
        # 第一层：乘2
        output1 = layer1(hidden_states)
        expected1 = torch.tensor([
            [[2, 20], [4, 40], [0, 0]],
            [[8, 80], [0, 0], [0, 0]]
        ])
        assert torch.equal(output1, expected1)

        # 第二层：加1
        output2 = layer2(output1)
        expected2 = torch.tensor([
            [[3, 21], [5, 41], [0, 0]],
            [[9, 81], [0, 0], [0, 0]]
        ])
        assert torch.equal(output2, expected2)


def test_nested_context():
    """测试嵌套的padding filter上下文"""

    @register_padding_filter
    class TestLayer(nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, hidden_states):
            return hidden_states * 2

    layer = TestLayer()
    hidden_states = torch.tensor([[[1, 10]]])
    attention_mask = torch.tensor([[1]])

    with attention_mask_context(attention_mask), padding_filter_context():
        # 第一层上下文
        with padding_filter_context():
            # 嵌套上下文，应该正常工作
            output = layer(hidden_states)
            expected = torch.tensor([[[2, 20]]])
            assert torch.equal(output, expected)


def test_filter_padding_tokens_flatten():
    """测试padding token的过滤功能"""
    # 创建测试数据
    hidden_state = torch.tensor([
        [[1, 10], [2, 20], [3, 30]],  # 第一个序列
        [[4, 40], [5, 50], [6, 60]]  # 第二个序列
    ])  # shape: [2, 3, 2]

    attention_mask = torch.tensor([
        [1, 1, 0],  # 第一个序列有2个有效token
        [1, 0, 0]  # 第二个序列有1个有效token
    ])

    # 过滤padding tokens
    filtered = filter_padding_tokens_flatten(hidden_state, attention_mask)

    # 验证结果
    expected = torch.tensor([
        [1, 10],  # 第一个序列的第一个token
        [2, 20],  # 第一个序列的第二个token
        [4, 40]  # 第二个序列的第一个token
    ])

    assert torch.equal(filtered, expected)


def test_unflatten_and_restore_padding():
    """测试padding恢复功能"""
    # 创建测试数据
    filtered_hidden_state = torch.tensor([
        [1, 10],  # 第一个序列的第一个token
        [2, 20],  # 第一个序列的第二个token
        [4, 40]  # 第二个序列的第一个token
    ])

    attention_mask = torch.tensor([
        [1, 1, 0],  # 第一个序列有2个有效token
        [1, 0, 0]  # 第二个序列有1个有效token
    ])

    # 恢复padding
    restored = unflatten_and_restore_padding(filtered_hidden_state, attention_mask)

    # 验证结果
    expected = torch.tensor([
        [[1, 10], [2, 20], [0, 0]],  # 第一个序列
        [[4, 40], [0, 0], [0, 0]]  # 第二个序列
    ])

    assert torch.equal(restored, expected)
