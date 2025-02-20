from msit.utils.hijack import hijacker, release, DumpConst
from onnxruntime import InferenceSession


from onnxruntime import InferenceSession

# 示例的hook函数
def pre_hook(*args, **kws):
    print("Pre-hook triggered!")
    print(f"Arguments: {args}, Keyword arguments: {kws}")
    return args, kws  # 可以修改输入参数

def post_hook(ret, *args, **kws):
    print("Post-hook triggered!")
    print(f"Returned value: {ret}")
    # 可以修改返回值
    return ret

# 劫持 InferenceSession 类的初始化方法
hijacker_handle = hijacker(
    stub=pre_hook,  # 预钩子
    module="onnxruntime",  # 模块名称
    cls="InferenceSession",  # 类名称
    function="__init__",  # 构造函数
    action=DumpConst.PRE_HOOK  # 使用预钩子
)

hijacker_handle_post = hijacker(
    stub=post_hook,  # 后钩子
    module="onnxruntime",  # 模块名称
    cls="InferenceSession",  # 类名称
    function="__init__",  # 构造函数
    action=DumpConst.POST_HOOK  # 使用后钩子
)

# 创建 InferenceSession 实例，会触发钩子
session = InferenceSession("/home/makai/test_model/simple_model.onnx")

print(hijacker_handle.call_data.get(1), hijacker_handle.released, hijacker_handle.unit.function)

# 释放劫持
release(hijacker_handle)
print(hijacker_handle.call_data.get(1), hijacker_handle.released, hijacker_handle.unit.function)
release(hijacker_handle_post)
