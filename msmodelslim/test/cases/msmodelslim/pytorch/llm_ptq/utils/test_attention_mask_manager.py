import threading

import torch

from msmodelslim.pytorch.llm_ptq.utils.attention_mask_manager import (
    get_current_attention_mask,
    set_current_attention_mask,
    clear_current_attention_mask,
    attention_mask_context
)


def test_attention_mask_thread_local():
    """测试attention mask的线程本地存储功能"""
    # 创建测试用的attention mask
    test_mask = torch.tensor([[1, 1, 0], [1, 0, 0]])

    def thread_func():
        # 在新线程中设置mask
        set_current_attention_mask(test_mask)
        # 验证能够正确获取
        assert torch.equal(get_current_attention_mask(), test_mask)
        # 清除mask
        clear_current_attention_mask()
        # 验证已被清除
        assert get_current_attention_mask() is None

    # 创建并运行新线程
    thread = threading.Thread(target=thread_func)
    thread.start()
    thread.join()

    # 验证主线程中没有mask
    assert get_current_attention_mask() is None


def test_attention_mask_context():
    """测试attention mask上下文管理器"""
    test_mask = torch.tensor([[1, 1, 0], [1, 0, 0]])

    # 验证上下文前无mask
    assert get_current_attention_mask() is None

    # 使用上下文管理器
    with attention_mask_context(test_mask):
        assert torch.equal(get_current_attention_mask(), test_mask)

    # 验证上下文后mask被清除
    assert get_current_attention_mask() is None
