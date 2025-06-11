# Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import sys
from unittest.mock import MagicMock, patch

import pytest

from msserviceprofiler.vllm_profiler.vllm_profiler_core.model_hookers import (
    ExecutorBaseExecuteModelHook,
    ModelRunnerExecuteHook,
    ModelForwardHook,
    SetForwardContextHook,
    GLOBAL_FORWARD_PROF,
)


def test_executor_base_init():
    fake_executor_base = MagicMock()
    fake_executor_base.execute_model = MagicMock()
    fake_dist_executor_base = MagicMock()
    fake_dist_executor_base.execute_model = MagicMock()

    vllm_executor_executor_base = MagicMock(
        ExecutorBase=fake_executor_base,
        DistributedExecutorBase=fake_dist_executor_base
    )

    sys.modules["vllm.executor.executor_base"] = vllm_executor_executor_base

    hooker = ExecutorBaseExecuteModelHook()

    with patch.object(hooker, "do_hook") as mock_do_hook:
        hooker.init()

        assert mock_do_hook.call_count == 2
        # Check first call for ExecutorBase
        hook_points1, profiler_func_maker1 = mock_do_hook.call_args_list[0][0]
        assert hook_points1 == [fake_executor_base.execute_model]
        assert callable(profiler_func_maker1)
        
        # Check second call for DistributedExecutorBase
        hook_points2, profiler_func_maker2 = mock_do_hook.call_args_list[1][0]
        assert hook_points2 == [fake_dist_executor_base.execute_model]
        assert callable(profiler_func_maker2)


def test_executor_base_execute_model_maker():
    mock_ori_func = MagicMock(return_value="Result")

    mock_this = MagicMock()
    mock_execute_model_req = MagicMock()
    
    # Setup mock sequence group metadata
    mock_seq_metadata1 = MagicMock()
    mock_seq_metadata1.request_id = "req1"
    mock_seq_metadata1.is_prompt = True
    mock_seq_data1 = MagicMock()
    mock_seq_data1.get_len.return_value = 10
    mock_seq_data1.prompt_token_ids = [1, 2, 3]
    mock_seq_metadata1.seq_data = {"seq1": mock_seq_data1}
    
    mock_seq_metadata2 = MagicMock()
    mock_seq_metadata2.request_id = "req2"
    mock_seq_metadata2.is_prompt = False
    mock_seq_data2 = MagicMock()
    mock_seq_data2.get_len.return_value = 5
    mock_seq_data2.prompt_token_ids = [1, 2]
    mock_seq_metadata2.seq_data = {"seq2": mock_seq_data2}
    
    mock_execute_model_req.seq_group_metadata_list = [mock_seq_metadata1, mock_seq_metadata2]

    hooker = ExecutorBaseExecuteModelHook()
    with patch.object(hooker, "do_hook") as mock_do_hook:
        hooker.init()

        mock_do_hook.assert_called()
        _, execute_model_maker = mock_do_hook.call_args_list[0][0]
        execute_model = execute_model_maker(mock_ori_func)

        # Mock Profiler methods
        with patch('ms_service_profiler.Profiler') as mock_profiler:
            mock_profiler_instance = MagicMock()
            mock_profiler.return_value = mock_profiler_instance
            
            result = execute_model(mock_this, mock_execute_model_req)
            
            # Verify Profiler was called correctly
            mock_profiler_instance.res.assert_called_with([
                {"rid": "req1", "iter_size": 7},  # 10 - 3
                {"rid": "req2", "iter_size": 3}    # 5 - 2
            ])
            mock_profiler_instance.attr.assert_any_call("batch_type", "Prefill")
            mock_profiler_instance.attr.assert_any_call("batch_size", 2)
            mock_profiler_instance.span_start.assert_called_with("modelExec")
            mock_profiler_instance.span_end.assert_called_once()
            
            # Verify preprocess profiler
            assert mock_profiler.call_count == 2  # main profiler and preprocess profiler
            
            # Verify original function was called
            mock_ori_func.assert_called_once()
            assert result == "Result"


def test_execute_init():
    fake_model_runner = MagicMock()
    fake_model_runner.execute_model = MagicMock()

    vllm_work_model_runner = MagicMock(ModelRunner=fake_model_runner)

    sys.modules["vllm.worker.model_runner"] = vllm_work_model_runner

    hooker = ModelRunnerExecuteHook()

    with patch.object(hooker, "do_hook") as mock_do_hook:
        hooker.init()

        mock_do_hook.assert_called_once()
        hook_points, profiler_func_maker = mock_do_hook.call_args[0]
        assert hook_points == [fake_model_runner.execute_model]
        assert callable(profiler_func_maker)


def test_execute_model_maker():
    mock_ori_func = MagicMock(side_effect=["Result", "SecondResult"])

    mock_this = MagicMock()
    mock_model_input = MagicMock()
    mock_model_input.atten_metadata.prefill_metadata = True
    mock_model_input.request_ids_to_seq_ids.item.return_value = [("req1", "seq1")]
    mock_model_input.input_tokens.shape = [5, 0]

    hooker = ModelRunnerExecuteHook()
    with patch.object(hooker, "do_hook") as mock_do_hook:
        hooker.init()

        mock_do_hook.assert_called_once()
        _, execute_model_maker = mock_do_hook.call_args[0]
        execute_model = execute_model_maker(mock_ori_func)

        # 第一次执行，不进入profiler逻辑
        assert hooker.is_model_first_run is True
        result = execute_model(mock_this, mock_model_input, MagicMock())
        mock_ori_func.assert_called_once()
        assert result == "Result"

        # 第二次执行，进入profiler逻辑
        result = execute_model(mock_this, mock_model_input, MagicMock())
        assert result == "SecondResult"


def test_forward_init():
    fake_common_attention_state = MagicMock()
    fake_common_attention_state.begin_forward = MagicMock()

    vllm_attention_backends_utils = MagicMock(CommonAttentionState=fake_common_attention_state)

    sys.modules["vllm.attention.backends.utils"] = vllm_attention_backends_utils

    hooker = ModelForwardHook()

    with patch.object(hooker, "do_hook") as mock_do_hook:
        hooker.init()

        mock_do_hook.assert_called_once()
        hook_points, profiler_func_maker = mock_do_hook.call_args[0]
        assert hook_points == [fake_common_attention_state.begin_forward]
        assert callable(profiler_func_maker)


def test_begin_forward_maker():
    mock_ori_func = MagicMock(side_effect=["Result", "SecondResult"])

    mock_this = MagicMock()
    mock_model_input = MagicMock()
    mock_model_input.request_ids_to_seq_ids.item.return_value = [("req1", "seq1")]

    hooker = ModelForwardHook()
    with patch.object(hooker, "do_hook") as mock_do_hook:
        hooker.init()

        mock_do_hook.assert_called_once()
        _, begin_forward_maker = mock_do_hook.call_args[0]
        begin_forward = begin_forward_maker(mock_ori_func)

        # 第一次执行，不进入profiler逻辑
        assert hooker.is_forward_first_run is True
        result = begin_forward(mock_this, mock_model_input)
        mock_ori_func.assert_called_once()
        assert result == "Result"

        # 第二次执行，进入profiler逻辑
        result = begin_forward(mock_this, mock_model_input)
        assert result == "SecondResult"


def test_set_forward_context_init():
    # Create a mock module for vllm.forward_context
    mock_forward_context = MagicMock()
    mock_forward_context.set_forward_context = MagicMock()
    
    # Patch sys.modules to return our mock when 'vllm.forward_context' is imported
    with patch.dict('sys.modules', {'vllm.forward_context': mock_forward_context}):
        hooker = SetForwardContextHook()

        with patch.object(hooker, "do_hook") as mock_do_hook:
            hooker.init()

            mock_do_hook.assert_called_once()
            hook_points, profiler_func_maker = mock_do_hook.call_args[0]
            assert hook_points == [mock_forward_context.set_forward_context]
            assert callable(profiler_func_maker)


def test_set_forward_context_maker():
    mock_ori_func = MagicMock()
    mock_context = MagicMock()
    mock_ori_func.return_value = mock_context
    
    # Setup global forward profiler
    global GLOBAL_FORWARD_PROF
    original_global = GLOBAL_FORWARD_PROF.copy()
    
    try:
        mock_profiler = MagicMock()
        GLOBAL_FORWARD_PROF = [mock_profiler]
        
        hooker = SetForwardContextHook()
        with patch.object(hooker, "do_hook") as mock_do_hook:
            hooker.init()
            
            mock_do_hook.assert_called_once()
            _, set_forward_context_maker = mock_do_hook.call_args[0]
            set_forward_context = set_forward_context_maker(mock_ori_func)
            
            # Test with profiler available
            with set_forward_context():
                mock_ori_func.assert_called_once()
                mock_profiler.span_start.assert_called_with("forward")
                mock_profiler.span_end.assert_not_called()
            
            mock_profiler.span_end.assert_called_once()
            
            # Test without profiler available
            GLOBAL_FORWARD_PROF = []
            with set_forward_context():
                pass
            
    finally:
        GLOBAL_FORWARD_PROF = original_global