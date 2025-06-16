import pytest
import os
import sys
import json
import torch
from unittest.mock import MagicMock, patch
from argparse import ArgumentTypeError

# 假设MockOperationTest已定义
class MockOperationTest:
    def __init__(self, methodName='opTest', case_info=None):
        pass
    
    def golden_calc(self, in_tensors):
        pass


@pytest.fixture(scope="function")
def import_operation_test_module():
    """
    模拟torch_npu模块并导入OperationTest类
    """
    backup = {}
    # 备份已加载的模块
    for mod in ['torch_npu']:
        if mod in sys.modules:
            backup[mod] = sys.modules[mod]
    
    # 创建mock模块
    mock_torch_npu = MagicMock()
    sys.modules['torch_npu'] = mock_torch_npu
    
    # 导入要测试的模块
    from msit_llm.opcheck.operation_test import OperationTest
    OperationTest.__bases__ = (MockOperationTest,)
    
    # 提供测试所需的对象
    functions = {
        "OperationTest": OperationTest,
    }
    
    # 提供fixture值
    yield functions
    
    # 恢复原始模块
    for mod, module_obj in backup.items():
        sys.modules[mod] = module_obj
    # 移除测试中添加的模块
    for mod in ['torch_npu']:
        if mod not in backup and mod in sys.modules:
            del sys.modules[mod]

@pytest.fixture
def case_info():
    """通用的测试数据fixture"""
    return {
        'op_id': 'test_op',
        'op_name': 'TestOperation',
        'op_param': {},
        'tensor_path': '/test/path',
        'pid': '123',
        'atb_rerun': False,
        'optimization_closed': False,
        'precision_mode': 'force_fp32',
        'precision_metric': ['rel', 'abs'],
        'excuted_information': 'PASS'
    }

def test_operation_test_init(import_operation_test_module, case_info):
    """测试OperationTest的初始化"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    
    assert test_op.op_id == 'test_op'
    assert test_op.op_name == 'TestOperation'
    assert test_op.tensor_path == '/test/path'
    assert test_op.pid == '123'
    assert not test_op.atb_rerun
    assert not test_op.optimization_closed
    assert len(test_op.precision_standard) == 13
    assert len(test_op.erol_dict) == 9

def test_operation_test_setUp(import_operation_test_module, case_info):
    """测试setUp方法"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    with patch('os.path.exists', side_effect=[True, True, True]):
        with patch('os.listdir', side_effect=[
            ['intensor0.dat', 'intensor1.dat'],
            ['outtensor0.dat', 'outtensor1.dat']
        ]):
            with patch.object(OperationTest, 'read_tensor_from_file', return_value=[
                torch.tensor([1.0, 2.0], dtype=torch.float32),
                torch.tensor([3.0, 4.0], dtype=torch.float32)
            ]):
                with patch.object(OperationTest, 'force_dtype', return_value=[
                    torch.tensor([1.0, 2.0], dtype=torch.float32),
                    torch.tensor([3.0, 4.0], dtype=torch.float32)
                ]):
                    test_op = OperationTest(case_info=case_info)
                    test_op.setUp()
                    
                    assert len(test_op.in_tensors) == 2
                    assert len(test_op.out_tensors) == 2
                    assert all(t.dtype == torch.float32 for t in test_op.in_tensors)
                    assert all(t.dtype == torch.float32 for t in test_op.out_tensors)

def test_operation_test_force_dtype(import_operation_test_module, case_info):
    """测试force_dtype方法"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    
    # 准备输入张量
    mock_tensors = [
        torch.tensor([1.0, 2.0], dtype=torch.float32),
        torch.tensor([3, 4], dtype=torch.int32)
    ]
    
    # 测试force_fp16
    case_info['precision_mode'] = 'force_fp16'
    forced_tensors = test_op.force_dtype(mock_tensors, case_info['precision_mode'])
    assert forced_tensors[0].dtype == torch.float16
    assert forced_tensors[1].dtype == torch.int32
    
    # 测试force_fp32
    case_info['precision_mode'] = 'force_fp32'
    forced_tensors = test_op.force_dtype(mock_tensors, case_info['precision_mode'])
    assert forced_tensors[0].dtype == torch.float32
    
    # 测试默认模式
    case_info['precision_mode'] = 'default'
    forced_tensors = test_op.force_dtype(mock_tensors, case_info['precision_mode'])
    assert forced_tensors[0].dtype == torch.float32

def test_operation_test_get_in_tensors_from_single_device(import_operation_test_module):
    """测试get_in_tensors_from_single_device方法"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    case_info = {
        'op_id': 'test_op',
        'op_name': 'TestOperation',
        'op_param': {'rank': '0'},
        'tensor_path': '/test/path/0_123/before',
        'pid': '123',
        'atb_rerun': False,
        'optimization_closed': False,
        'precision_mode': 'force_fp32',
        'precision_metric': ['rel', 'abs'],
        'excuted_information': 'PASS'
    }
    
    with patch('os.path.exists', side_effect=[True, True]) as mock_exists:
        with patch('os.listdir', side_effect=[
            ['intensor0.dat', 'intensor1.dat'],
            ['intensor0.dat', 'intensor1.dat']
        ]) as mock_listdir:
            with patch('msit_llm.opcheck.operation_test.glob.glob', return_value=['/test/path/0_123/before']) as mock_glob:
                with patch.object(OperationTest, 'read_tensor_from_file', return_value=[
                    torch.tensor([1.0, 2.0], dtype=torch.float32),
                    torch.tensor([3.0, 4.0], dtype=torch.float32)
                ]) as mock_read:
                    test_op = OperationTest(case_info=case_info)
                    in_tensors = test_op.get_in_tensors_from_single_device(i=0, rank='0')
                    
                    assert len(in_tensors) == 2
                    assert all(t.dtype == torch.float32 for t in in_tensors)

def test_operation_test_get_new_in_tensors(import_operation_test_module):
    """测试get_new_in_tensors方法"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    case_info = {
        'op_id': 'test_op',
        'op_name': 'TestOperation',
        'op_param': {'rank': '0', 'rankRoot': 0, 'rankSize': 2},
        'tensor_path': '/test/path/0_123/before',
        'pid': '123',
        'atb_rerun': False,
        'optimization_closed': False,
        'precision_mode': 'force_fp32',
        'precision_metric': ['rel', 'abs'],
        'excuted_information': 'PASS'
    }
    
    with patch('os.path.exists', side_effect=[True, True, True, True]) as mock_exists:
        with patch('os.listdir', side_effect=[
            ['intensor0.dat', 'intensor1.dat'],
            ['intensor0.dat', 'intensor1.dat'],
            ['intensor0.dat', 'intensor1.dat']
        ]) as mock_listdir:
            with patch('msit_llm.opcheck.operation_test.glob.glob', side_effect=[
                ['/test/path/0_123/before'],
                ['/test/path/1_123/before']
            ]) as mock_glob:
                with patch.object(OperationTest, 'read_tensor_from_file', return_value=[
                    torch.tensor([1.0, 2.0], dtype=torch.float32),
                    torch.tensor([3.0, 4.0], dtype=torch.float32)
                ]) as mock_read:
                    test_op = OperationTest(case_info=case_info)
                    new_in_tensors = test_op.get_new_in_tensors()
                    
                    assert len(new_in_tensors) == 4  # 2 ranks * 2 tensors
                    assert all(t.dtype == torch.float32 for t in new_in_tensors)

def test_operation_test_validate_param(import_operation_test_module, case_info):
    """测试validate_param方法"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    
    # 测试参数存在的情况
    test_op.op_param = {'param1': 'value1', 'param2': 'value2'}
    assert test_op.validate_param('param1', 'param2')
    
    # 测试缺少参数的情况
    assert not test_op.validate_param('param1', 'missing_param')

def test_operation_test_validate_int_range(import_operation_test_module, case_info):
    """测试validate_int_range方法"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    
    # 测试有效范围
    test_op.validate_int_range(5, [5, 6, 7], 'param')
    
    # 测试无效范围
    with pytest.raises(ArgumentTypeError):
        test_op.validate_int_range(4, [5, 6, 7], 'param')

def test_operation_test_validate_path(import_operation_test_module, case_info):
    """测试validate_path方法"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    
    # 测试有效路径
    with patch('os.path.exists', return_value=True) as mock_exists:
        test_op.validate_path('/test/path')
        mock_exists.assert_called_once_with('/test/path')
    
    # 测试无效路径
    with patch('os.path.exists', return_value=False) as mock_exists:
        with pytest.raises(RuntimeError):
            test_op.validate_path('/invalid/path')
        mock_exists.assert_called_once_with('/invalid/path')

def test_operation_test_get_tensor_path(import_operation_test_module, case_info):
    """测试get_tensor_path方法"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    
    with patch('os.path.exists', return_value=True) as mock_exists:
        with patch('os.listdir', return_value=['intensor0.dat', 'intensor1.dat', 'outtensor0.dat']) as mock_listdir:
            # 测试intensor路径
            intensor_paths = test_op.get_tensor_path('/test/path', 'intensor')
            assert len(intensor_paths) == 2
            assert all('intensor' in p for p in intensor_paths)
            
            # 测试outtensor路径
            outtensor_paths = test_op.get_tensor_path('/test/path', 'outtensor')
            assert len(outtensor_paths) == 1
            assert all('outtensor' in p for p in outtensor_paths)

def test_operation_test_read_tensor_from_file(import_operation_test_module, case_info):
    """测试read_tensor_from_file方法"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    
    # 模拟npu()方法返回原张量
    mock_tensor = MagicMock()
    mock_tensor.npu.return_value = mock_tensor
    
    with patch('msit_llm.opcheck.operation_test.read_atb_data', return_value=mock_tensor) as mock_read_atb:
        tensor_files = ['/test/path/intensor0.dat', '/test/path/intensor1.dat']
        tensors = test_op.read_tensor_from_file(tensor_files)
        
        assert len(tensors) == 2

        # 验证read_atb_data被正确调用
        assert mock_read_atb.call_count == 2
        mock_read_atb.assert_any_call(os.path.realpath('/test/path/intensor0.dat'))
        mock_read_atb.assert_any_call(os.path.realpath('/test/path/intensor1.dat'))

def test_operation_test_get_rank_info(import_operation_test_module, case_info):
    """测试get_rank_info方法"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    
    # 设置rank信息
    test_op.op_param = {'rank': 0, 'rankRoot': 0, 'rankSize': 2}
    
    rank, rank_root, rank_size = test_op.get_rank_info()
    
    assert rank == 0
    assert rank_root == 0
    assert rank_size == 2

def test_operation_test_tearDown(import_operation_test_module, case_info):
    """测试tearDown方法"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    
    # 测试excuted_information不是PASS的情况
    test_op.case_info['excuted_information'] = 'FAILED'
    test_op.tearDown()
    assert test_op.case_info['excuted_information'] == 'FAILED'
    
    # 测试excuted_information是PASS的情况
    test_op.case_info['excuted_information'] = 'PASS'
    test_op.tearDown()
    assert test_op.case_info['excuted_information'] == 'PASS'

def test_operation_test_get_torch_atb_params_self_attention(import_operation_test_module, case_info):
    """测试get_torch_atb_params方法处理SelfAttentionOperation的情况"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    test_op.op_name = "SelfAttentionOperation"
    test_op.op_param = {
        "calcType": 1,
        "kvcacheCfg": 2,
        "maskType": 3,
        "kernelType": 4,
        "clampType": 5,
        "otherParam": "value"
    }
    
    # 模拟枚举类型
    with patch('msit_llm.opcheck.check_case.self_attention.CalcType') as mock_calc:
        with patch('msit_llm.opcheck.check_case.self_attention.KvCacheCfg') as mock_kv:
            with patch('msit_llm.opcheck.check_case.self_attention.MaskType') as mock_mask:
                with patch('msit_llm.opcheck.check_case.self_attention.KernelType') as mock_kernel:
                    with patch('msit_llm.opcheck.check_case.self_attention.ClampType') as mock_clamp:
                        # 设置枚举值的名称
                        mock_calc.return_value.name = "CALC_TYPE_1"
                        mock_kv.return_value.name = "KVCACHE_CFG_2"
                        mock_mask.return_value.name = "MASK_TYPE_3"
                        mock_kernel.return_value.name = "KERNEL_TYPE_4"
                        mock_clamp.return_value.name = "CLAMP_TYPE_5"
                        
                        params = test_op.get_torch_atb_params("SelfAttentionOperation")
                        
                        # 验证参数是否被正确转换为JSON字符串
                        expected = {
                            "calcType": "CALC_TYPE_1",
                            "kvcacheCfg": "KVCACHE_CFG_2",
                            "maskType": "MASK_TYPE_3",
                            "kernelType": "KERNEL_TYPE_4",
                            "clampType": "CLAMP_TYPE_5",
                            "otherParam": "value"
                        }
                        assert json.loads(params) == expected

def test_operation_test_get_torch_atb_params_paged_attention(import_operation_test_module, case_info):
    """测试get_torch_atb_params方法处理PagedAttentionOperation的情况"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    test_op.op_name = "PagedAttentionOperation"
    test_op.op_param = {
        "compressType": 1,
        "maskType": 2,
        "quantType": 3,
        "calcType": 4,
        "otherParam": "value"
    }
    
    # 模拟枚举类型
    with patch('msit_llm.opcheck.check_case.paged_attention.CompressType') as mock_compress:
        with patch('msit_llm.opcheck.check_case.paged_attention.MaskType') as mock_mask:
            with patch('msit_llm.opcheck.check_case.paged_attention.QuantType') as mock_quant:
                with patch('msit_llm.opcheck.check_case.paged_attention.CalcType') as mock_calc:
                    # 设置枚举值的名称
                    mock_compress.return_value.name = "COMPRESS_TYPE_1"
                    mock_mask.return_value.name = "MASK_TYPE_2"
                    mock_quant.return_value.name = "QUANT_TYPE_3"
                    mock_calc.return_value.name = "CALC_TYPE_4"
                    
                    params = test_op.get_torch_atb_params("PagedAttentionOperation")
                    
                    # 验证参数是否被正确转换为JSON字符串
                    expected = {
                        "compressType": "COMPRESS_TYPE_1",
                        "maskType": "MASK_TYPE_2",
                        "quantType": "QUANT_TYPE_3",
                        "calcType": "CALC_TYPE_4",
                        "otherParam": "value"
                    }
                    assert json.loads(params) == expected

def test_operation_test_run_op_torch_atb_missing_env(import_operation_test_module, case_info):
    """测试run_op_torch_atb方法在缺少环境变量时抛出异常"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    
    # 清除环境变量
    with patch.dict(os.environ, {"ATB_SPEED_HOME_PATH": ""}):
        with pytest.raises(RuntimeError) as exc_info:
            test_op.run_op_torch_atb("SelfAttentionOperation")
        assert "ATB_SPEED_HOME_PATH environment variable not valid" in str(exc_info.value)

def test_operation_test_rerun_op_self_attention(import_operation_test_module, case_info):
    """测试rerun_op方法处理SelfAttentionOperation的情况"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    test_op.op_name = "SelfAttentionOperation"
    
    # 模拟run_op_torch_atb方法
    with patch.object(OperationTest, 'run_op_torch_atb') as mock_run_op:
        mock_outputs = [torch.tensor([1.0]), torch.tensor([2.0])]
        mock_run_op.return_value = mock_outputs
        
        outputs = test_op.rerun_op("common")
        
        # 验证run_op_torch_atb方法被调用
        mock_run_op.assert_called_once_with("SelfAttentionOperation")
        
        # 验证返回值
        assert all(a.equal(b) for a, b in zip(outputs, [t.cpu() for t in mock_outputs]))

def test_operation_test_excute_common_success(import_operation_test_module, case_info):
    """测试excute_common方法成功执行的情况"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    test_op.in_tensors = [torch.tensor([1.0]), torch.tensor([2.0])]
    test_op.out_tensors = [torch.tensor([3.0]), torch.tensor([4.0])]
    test_op.atb_rerun = False
    
    # 模拟golden_calc方法
    with patch.object(OperationTest, 'golden_calc') as mock_golden_calc:
        # 模拟__golden_compare_all方法
        with patch.object(OperationTest, '_OperationTest__golden_compare_all') as mock_compare:
            mock_golden = [torch.tensor([3.0]), torch.tensor([4.0])]
            mock_golden_calc.return_value = mock_golden
            
            test_op.excute_common("common")
            
            # 验证golden_calc方法被调用
            mock_golden_calc.assert_called_once_with([torch.tensor([1.0]), torch.tensor([2.0])])
            
            # 验证__golden_compare_all方法被调用
            mock_compare.assert_called_once_with(
                [torch.tensor([3.0]), torch.tensor([4.0])],
                mock_golden
            )

def test_operation_test_excute_common_atb_rerun(import_operation_test_module, case_info):
    """测试excute_common方法在atb_rerun为True的情况"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    test_op.in_tensors = [torch.tensor([1.0]), torch.tensor([2.0])]
    test_op.op_name = "SelfAttentionOperation"
    test_op.atb_rerun = True
    
    # 模拟golden_calc方法
    with patch.object(OperationTest, 'golden_calc') as mock_golden_calc:
        # 模拟rerun_op方法
        with patch.object(OperationTest, 'rerun_op') as mock_rerun_op:
            # 模拟__golden_compare_all方法
            with patch.object(OperationTest, '_OperationTest__golden_compare_all') as mock_compare:
                mock_golden = [torch.tensor([3.0]), torch.tensor([4.0])]
                mock_golden_calc.return_value = mock_golden
                
                mock_rerun = [torch.tensor([3.1]), torch.tensor([4.1])]
                mock_rerun_op.return_value = mock_rerun
                
                test_op.excute_common("common")
                
                # 验证golden_calc方法被调用
                mock_golden_calc.assert_called_once_with([torch.tensor([1.0]), torch.tensor([2.0])])
                
                # 验证rerun_op方法被调用
                mock_rerun_op.assert_called_once_with("common")
                
                # 验证__golden_compare_all方法被调用
                mock_compare.assert_called_once_with(
                    mock_rerun,
                    mock_golden
                )

def test_operation_test_execute(import_operation_test_module, case_info):
    """测试execute方法"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    
    # 模拟excute_common方法
    with patch.object(OperationTest, 'excute_common') as mock_excute_common:
        test_op.execute()
        
        # 验证excute_common方法被调用
        mock_excute_common.assert_called_once_with("common")

def test_operation_test_execute_inplace(import_operation_test_module, case_info):
    """测试execute_inplace方法"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    
    # 模拟excute_common方法
    with patch.object(OperationTest, 'excute_common') as mock_excute_common:
        test_op.execute_inplace()
        
        # 验证excute_common方法被调用
        mock_excute_common.assert_called_once_with("inplace")

def test_operation_test_get_rel_pass_rate(import_operation_test_module, case_info):
    """测试get_rel_pass_rate方法"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    
    out = torch.tensor([1.0, 2.0, 3.0])
    golden = torch.tensor([1.1, 2.1, 3.1])
    etol = 0.1
    
    pass_rate, max_error = test_op.get_rel_pass_rate(out, golden, etol)
    
    # 计算预期结果
    rel_errors = torch.abs(out / golden - 1)
    expected_pass_rate = (torch.sum(rel_errors <= etol) / rel_errors.numel()).item() * 100
    expected_max_error = torch.max(rel_errors).item()
    
    assert pass_rate == pytest.approx(expected_pass_rate)
    assert max_error == pytest.approx(expected_max_error)

def test_operation_test_get_abs_pass_rate(import_operation_test_module, case_info):
    """测试get_abs_pass_rate方法"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    
    out = torch.tensor([1.0, 2.0, 3.0])
    golden = torch.tensor([1.1, 2.1, 3.1])
    etol = 0.15
    
    pass_rate, max_error = test_op.get_abs_pass_rate(out, golden, etol)
    
    # 计算预期结果
    abs_errors = torch.abs(out - golden)
    expected_pass_rate = (torch.sum(abs_errors <= etol) / abs_errors.numel()).item() * 100
    expected_max_error = torch.max(abs_errors).item()
    
    assert pass_rate == pytest.approx(expected_pass_rate)
    assert max_error == pytest.approx(expected_max_error)

def test_operation_test_get_other_precisions(import_operation_test_module, case_info):
    """测试get_other_precisions方法"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    test_op.case_info = {
        'precision_metric': ['abs', 'cos_sim', 'kl']
    }
    
    out = torch.tensor([1.0, 2.0, 3.0])
    golden = torch.tensor([1.1, 2.1, 3.1])
    etol = 0.1
    
    # 模拟子方法
    with patch.object(OperationTest, 'get_abs_pass_rate') as mock_abs:
        with patch('msit_llm.opcheck.operation_test.CMP_ALG_MAP') as mock_alg_map:
            mock_abs.return_value = (90.0, 0.15)
            
            mock_cos_sim = MagicMock()
            mock_cos_sim.return_value = (0.99, None)
            
            mock_kl_div = MagicMock()
            mock_kl_div.return_value = (0.01, None)
            
            mock_alg_map.__getitem__.side_effect = {
                "cosine_similarity": mock_cos_sim,
                "kl_divergence": mock_kl_div
            }.get
            
            (abs_pass_rate, max_abs, cos_sim, kl_div), message = test_op.get_other_precisions(out, golden, etol)
            
            # 验证结果格式
            assert isinstance(abs_pass_rate, str)
            assert isinstance(max_abs, str)
            assert isinstance(cos_sim, str)
            assert isinstance(kl_div, str)
            assert message == ""
            
            # 验证计算结果
            assert float(abs_pass_rate) == pytest.approx(90.0)
            assert float(max_abs) == pytest.approx(0.15)
            assert float(cos_sim) == pytest.approx(0.99)
            assert float(kl_div) == pytest.approx(0.01)

def test_operation_test_get_npu_device(import_operation_test_module, case_info):
    """测试get_npu_device方法"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    
    # 测试环境变量未设置的情况
    with patch.dict(os.environ, {}, clear=True):
        assert test_op.get_npu_device() == "npu:0"
    
    # 测试环境变量设置的情况
    with patch.dict(os.environ, {"NPU_DEVICE": "1"}):
        assert test_op.get_npu_device() == "npu:1" 

def test_operation_test_convert_data_format(import_operation_test_module, case_info):
    """测试convert_data_format方法"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    
    # 测试int8数据
    data_int8 = torch.ones(32, 64, dtype=torch.int8)
    result_int8 = test_op.convert_data_format(data_int8)
    assert result_int8.shape == (32, 64)
    assert result_int8.dtype == torch.int8
    
    # 测试float16数据
    data_fp16 = torch.ones(32, 32, dtype=torch.float16)
    result_fp16 = test_op.convert_data_format(data_fp16)
    assert result_fp16.shape == (32, 32)
    assert result_fp16.dtype == torch.float16

def test_operation_test_nz_2_nd(import_operation_test_module, case_info):
    """测试nz_2_nd方法"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    
    # 创建测试张量
    data = torch.randn(2, 4, 8, 16, 32, 64)
    
    result = test_op.nz_2_nd(data)
    
    # 验证结果形状
    expected_shape = (2, 4, 512, 8, 64)
    assert result.shape == expected_shape

def test_operation_test___golden_compare_all_pass(import_operation_test_module, case_info):
    """测试__golden_compare_all方法在所有比较都通过的情况"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    test_op.precision_standard = {"torch.float32": [0.001, 99.0]}
    test_op.erol_dict = {"0.001": 0.001}
    test_op.case_info = {"res_detail": []}
    
    # 创建测试张量
    out_tensors = [torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)]
    golden_out_tensors = [torch.tensor([1.0001, 2.0001, 3.0001], dtype=torch.float32)]
    
    # 模拟子方法
    with patch.object(OperationTest, 'get_rel_pass_rate') as mock_rel:
        with patch.object(OperationTest, 'get_other_precisions') as mock_other:
            with patch('msit_llm.opcheck.operation_test.CUSTOM_ALG_MAP', {}):
                mock_rel.return_value = (99.5, 0.0001)
                mock_other.return_value = (
                    ("99.5", "0.0001", "0.9999", "0.0000"), ""
                )
                
                test_op._OperationTest__golden_compare_all(out_tensors, golden_out_tensors)
                
                # 验证结果
                assert test_op.case_info['excuted_information'] == 'PASS'
                assert len(test_op.case_info['res_detail']) == 1
                assert test_op.case_info['fail_reason'] == ""

def test_operation_test___golden_compare_all_fail(import_operation_test_module, case_info):
    """测试__golden_compare_all方法在比较失败的情况"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    test_op.precision_standard = {"torch.float32": [0.001, 99.0]}
    test_op.erol_dict = {"0.001": 0.001}
    test_op.case_info = {"res_detail": []}
    
    # 创建测试张量
    out_tensors = [torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)]
    golden_out_tensors = [torch.tensor([1.01, 2.01, 3.01], dtype=torch.float32)]
    
    # 模拟子方法
    with patch.object(OperationTest, 'get_rel_pass_rate') as mock_rel:
        with patch.object(OperationTest, 'get_other_precisions') as mock_other:
            with patch('msit_llm.opcheck.operation_test.CUSTOM_ALG_MAP', {}):
                mock_rel.return_value = (98.0, 0.01)
                mock_other.return_value = (
                    ("98.0", "0.01", "0.99", "0.001"), ""
                )
                
                test_op._OperationTest__golden_compare_all(out_tensors, golden_out_tensors)
                
                # 验证结果
                assert test_op.case_info['excuted_information'] == 'FAILED'
                assert len(test_op.case_info['res_detail']) == 1
                assert "relative pass rate: 98.0 not met standart: 99.0" in test_op.case_info['fail_reason']    

def test_operation_test_rerun_op_other_operation_common(import_operation_test_module, case_info):
    """测试rerun_op方法处理其他操作的common执行类型"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    test_op.op_name = "AddOperation"
    test_op.in_tensors = [torch.tensor([1.0]), torch.tensor([2.0])]
    test_op.op_param = {"alpha": 1.0}
    
    # 创建模拟的OperationTorch类
    mock_operation_cls = MagicMock()
    mock_operation = MagicMock()
    mock_operation_cls.return_value = mock_operation
    mock_outputs = [torch.tensor([3.0])]
    mock_operation.execute.return_value = mock_outputs
    
    # 使用patch.object替换直接导入，避免不存在的模块
    with patch.object(sys.modules[__name__], 'torch', create=True) as mock_torch:
        # 设置mock_torch的结构
        mock_torch.classes = MagicMock()
        mock_torch.classes.OperationTorch = MagicMock()
        
        # 修改模拟的类注册方式，模拟TorchScript类的注册机制
        mock_registered_classes = {}
        mock_torch.classes.OperationTorch.register = MagicMock(side_effect=lambda name, cls: mock_registered_classes.update({name: cls}))
        
        # 设置OperationTorch为可调用对象，返回模拟的操作实例
        def mock_operation_torch_factory(name):
            if name in mock_registered_classes:
                return mock_registered_classes[name]()
            return mock_operation_cls(name)
            
        mock_torch.classes.OperationTorch.OperationTorch = mock_operation_torch_factory
        
        # 解决 __file__ 属性不存在的问题
        mock_operation_cls.__file__ = "/mock/path/OperationTorch.py"
        
        outputs = test_op.rerun_op("common")
        
        # 验证OperationTorch被正确初始化
        mock_operation_cls.assert_called_once_with("AddOperation")
        
        # 验证参数设置
        mock_operation.set_param.assert_called_once_with(json.dumps({"alpha": 1.0}))
        
        # 验证execute方法被调用
        mock_operation.execute.assert_called_once_with([torch.tensor([1.0]), torch.tensor([2.0])])
        
        # 验证返回值
        assert all(a.equal(b) for a, b in zip(outputs, [t.cpu() for t in mock_outputs]))    

def test_operation_test_rerun_op_other_operation_inplace(import_operation_test_module, case_info):
    """测试rerun_op方法处理其他操作的inplace执行类型"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    test_op.op_name = "AddOperation"
    test_op.in_tensors = [torch.tensor([1.0]), torch.tensor([2.0])]
    test_op.op_param = {"alpha": 1.0}
    test_op.case_info = {"inplace_idx": [0]}
    
    # 创建模拟的OperationTorch类
    mock_operation_cls = MagicMock()
    mock_operation = MagicMock()
    mock_operation_cls.return_value = mock_operation
    mock_outputs = [torch.tensor([3.0])]
    mock_operation.execute.return_value = mock_outputs
    
    # 使用patch.object替换直接导入，避免不存在的模块
    with patch.object(sys.modules[__name__], 'torch', create=True) as mock_torch:
        # 设置mock_torch的结构
        mock_torch.classes = MagicMock()
        mock_torch.classes.OperationTorch = MagicMock()
        
        # 修改模拟的类注册方式，模拟TorchScript类的注册机制
        mock_registered_classes = {}
        mock_torch.classes.OperationTorch.register = MagicMock(side_effect=lambda name, cls: mock_registered_classes.update({name: cls}))
        
        # 设置OperationTorch为可调用对象，返回模拟的操作实例
        def mock_operation_torch_factory(name):
            if name in mock_registered_classes:
                return mock_registered_classes[name]()
            return mock_operation_cls(name)
            
        mock_torch.classes.OperationTorch.OperationTorch = mock_operation_torch_factory
        
        # 解决 __file__ 属性不存在的问题
        mock_operation_cls.__file__ = "/mock/path/OperationTorch.py"
        
        outputs = test_op.rerun_op("inplace")
        
        # 验证OperationTorch被正确初始化
        mock_operation_cls.assert_called_once_with("AddOperation")
        
        # 验证参数设置
        mock_operation.set_param.assert_called_once_with(json.dumps({"alpha": 1.0}))
        
        # 验证execute方法被调用
        mock_operation.execute.assert_called_once_with([torch.tensor([1.0]), torch.tensor([2.0])])
        
        # 验证返回值
        assert all(a.equal(b) for a, b in zip(outputs, [torch.tensor([1.0]).cpu()]))       

def test_operation_test_run_op_torch_atb(import_operation_test_module, case_info):
    """测试run_op_torch_atb方法"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    test_op.op_name = "SelfAttentionOperation"
    test_op.in_tensors = [torch.tensor([1.0]), torch.tensor([2.0])]
    test_op.out_tensors = [torch.tensor([3.0]), torch.tensor([4.0])]
    test_op.bind_idx = [0]
    
    # 模拟环境变量和导入
    with patch.dict(os.environ, {"ATB_SPEED_HOME_PATH": "/mock/path"}):
        # 使用MagicMock直接模拟模块和类
        mock_libatb_torch = MagicMock()
        mock_graph_op_cls = MagicMock()
        mock_base_op_cls = MagicMock()
        
        # 设置模块和类的模拟关系
        mock_libatb_torch._GraphOperation = mock_graph_op_cls
        mock_libatb_torch._BaseOperation = mock_base_op_cls
        
        # 模拟get_torch_atb_params方法
        with patch.object(OperationTest, 'get_torch_atb_params', return_value='{"param": "value"}'):
            # 模拟forward方法返回值
            mock_outputs = {'out0': torch.tensor([5.0]), 'out1': torch.tensor([6.0])}
            mock_graph_op_instance = MagicMock()
            mock_graph_op_cls.return_value = mock_graph_op_instance
            mock_graph_op_instance.forward.return_value = mock_outputs
            
            # 模拟build方法不抛出异常
            mock_graph_op_instance.build.return_value = None
            
            # 使用patch.object替换__main__方式，避免main模块没有该属性的错误
            with patch.object(sys.modules[__name__], 'msit_llm', create=True) as mock_msit_llm:
                # 设置mock_msit_llm的结构
                mock_opcheck = MagicMock()
                mock_operation_test = MagicMock()
                mock_operation_test._libatb_torch = mock_libatb_torch
                
                mock_msit_llm.opcheck = mock_opcheck
                mock_opcheck.operation_test = mock_operation_test
                
                # 将mock_libatb_torch注入到测试环境中
                sys.modules['msit_llm.opcheck.operation_test._libatb_torch'] = mock_libatb_torch
                
                outputs = test_op.run_op_torch_atb("SelfAttentionOperation")
                
                # 验证方法调用
                mock_base_op_cls.assert_called_once_with(
                    op_type="SelfAttention",
                    op_param='{"param": "value"}',
                    op_name="SelfAttentionOperation"
                )
                mock_graph_op_instance.add_input_output.assert_called_once_with(
                    input=['in0', 'in1'],
                    output=['out0', 'out1']
                )
                mock_graph_op_instance.add_operation.assert_called_once_with(
                    mock_base_op_cls.return_value,
                    ['in0', 'in1'],
                    ['out0', 'out1']
                )
                mock_graph_op_instance.build.assert_called_once()
                
                # 验证forward方法调用参数
                mock_graph_op_instance.forward.assert_called_once()
                call_args = mock_graph_op_instance.forward.call_args[0][0]
                assert call_args['in0'].equal(torch.tensor([1.0]))
                assert call_args['in1'].equal(torch.tensor([2.0]))
                
                # 验证返回值
                assert list(outputs) == list(mock_outputs.values())
                
                # 清理临时注入的模块
                del sys.modules['msit_llm.opcheck.operation_test._libatb_torch'] 

def test_operation_test_get_soc_version(import_operation_test_module, case_info):
    """测试get_soc_version方法"""
    OperationTest = import_operation_test_module["OperationTest"]
    
    test_op = OperationTest(case_info=case_info)
    
    # 创建mock的torch.npu模块
    mock_torch_npu = MagicMock()
    
    # 使用patch.object替换直接导入，避免不存在的模块
    with patch.object(sys.modules[__name__], 'torch', create=True) as mock_torch:
        # 设置mock_torch的结构
        mock_torch.npu = mock_torch_npu
        
        # 测试Ascend910B设备
        with patch.object(mock_torch.npu, 'get_device_name', return_value="Ascend910B"):
            with patch.object(mock_torch.npu, 'device_count', return_value=8):
                with patch.object(mock_torch.npu, 'current_device', return_value=0):
                    assert test_op.get_soc_version() == 'Ascend910B'
                    
                    # 验证日志输出
                    with patch('msit_llm.opcheck.operation_test.logger.debug') as mock_logger:
                        test_op.get_soc_version()
                        mock_logger.assert_called_once_with(
                            "Device Properties: device_name: Ascend910B, soc_version: Ascend910B, device_count: 8, current_device: 0"
                        )
        
        # 测试Ascend910D设备
        with patch.object(mock_torch.npu, 'get_device_name', return_value="Ascend910D"):
            with patch.object(mock_torch.npu, 'device_count', return_value=4):
                with patch.object(mock_torch.npu, 'current_device', return_value=1):
                    assert test_op.get_soc_version() == 'Ascend910B'
                    
                    # 验证日志输出
                    with patch('msit_llm.opcheck.operation_test.logger.debug') as mock_logger:
                        test_op.get_soc_version()
                        mock_logger.assert_called_once_with(
                            "Device Properties: device_name: Ascend910D, soc_version: Ascend910B, device_count: 4, current_device: 1"
                        )
        
        # 测试Ascend310P设备
        with patch.object(mock_torch.npu, 'get_device_name', return_value="Ascend310P"):
            with patch.object(mock_torch.npu, 'device_count', return_value=16):
                with patch.object(mock_torch.npu, 'current_device', return_value=3):
                    assert test_op.get_soc_version() == 'Ascend310P'
                    
                    # 验证日志输出
                    with patch('msit_llm.opcheck.operation_test.logger.debug') as mock_logger:
                        test_op.get_soc_version()
                        mock_logger.assert_called_once_with(
                            "Device Properties: device_name: Ascend310P, soc_version: Ascend310P, device_count: 16, current_device: 3"
                        )
        
        # 测试不支持的设备
        with patch.object(mock_torch.npu, 'get_device_name', return_value="Ascend900"):
            with patch.object(mock_torch.npu, 'device_count', return_value=8):  # 任意值，因为错误发生在获取设备名称后
                with patch.object(mock_torch.npu, 'current_device', return_value=0):  # 任意值
                    with pytest.raises(RuntimeError) as exc_info:
                        test_op.get_soc_version()
                    assert "Ascend900 is not supported" in str(exc_info.value)    