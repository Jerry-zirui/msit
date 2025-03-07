import threading
from contextlib import contextmanager

# 使用 threading.local() 创建线程独立的存储
_thread_local = threading.local()


def get_current_attention_mask():
    """
    获取当前线程的 attention_mask。
    """
    return getattr(_thread_local, "attention_mask", None)


def set_current_attention_mask(attention_mask):
    """
    设置当前线程的 attention_mask。
    """
    _thread_local.attention_mask = attention_mask


def clear_current_attention_mask():
    """
    清除当前线程的 attention_mask。
    """
    if hasattr(_thread_local, "attention_mask"):
        del _thread_local.attention_mask


@contextmanager
def attention_mask_context(attention_mask):
    """
    上下文管理器，用于设置和清理当前线程的 attention_mask。
    """
    set_current_attention_mask(attention_mask)
    try:
        yield
    finally:
        clear_current_attention_mask()
