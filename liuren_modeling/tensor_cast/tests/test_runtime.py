import unittest
import torch
from ..runtime import Runtime
from ..machine import A2
from ..performance_model.analytic import AnalyticPerformanceModel
from ..transformer_model import TransformerModel, ModelConfig, ParallelConfig, QuantConfig

class PerfAnalysisTestCase(unittest.TestCase):
    def test_simple_model_eager(self):
        def func(x):
            return x + x

        machine_config = A2
        perf_model = AnalyticPerformanceModel(machine_config)
        with Runtime(perf_model, machine_config) as runtime, torch.no_grad():
            x = torch.randn([100], device="meta")
            y = func(x)
        for op_invoke_info, estimated_result in runtime.execution_traces:
            print(f"{op_invoke_info}: {estimated_result}")

    def test_simple_model_compile(self):
        @torch.compile(backend="eager")
        def func(x):
            return x + x

        machine_config = A2
        perf_model = AnalyticPerformanceModel(machine_config)
        with Runtime(perf_model, machine_config) as runtime, torch.no_grad():
            x = torch.randn([100], device="meta")
            y = func(x)
        for op_invoke_info, estimated_result in runtime.execution_traces:
            print(f"{op_invoke_info}: {estimated_result}")

    def test_qwen3_prefill_eager(self):
        num_tokens = 100
        model_id = "Qwen/Qwen3-32B"
        model_config = ModelConfig(ParallelConfig(), QuantConfig())
        model = TransformerModel(model_id, model_config)
        inputs = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        position_ids = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        machine_config = A2
        perf_model = AnalyticPerformanceModel(machine_config)
        with Runtime(perf_model, machine_config) as runtime, torch.no_grad():
            outputs = model.forward(inputs, position_ids)
            self.assertEqual(outputs.shape, (1, num_tokens, model.hidden_size))
        for op_invoke_info, estimated_result in runtime.execution_traces:
            print(f"{op_invoke_info}: {estimated_result}")

    def test_qwen3_prefill_compile(self):
        num_tokens = 100
        model_id = "Qwen/Qwen3-32B"
        model_config = ModelConfig(ParallelConfig(), QuantConfig())
        model = torch.compile(TransformerModel(model_id, model_config))
        inputs = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        position_ids = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        machine_config = A2
        perf_model = AnalyticPerformanceModel(machine_config)
        with Runtime(perf_model, machine_config) as runtime, torch.no_grad():
            outputs = model.forward(inputs, position_ids)
            self.assertEqual(outputs.shape, (1, num_tokens, model.hidden_size))
        for op_invoke_info, estimated_result in runtime.execution_traces:
            print(f"{op_invoke_info}: {estimated_result}")