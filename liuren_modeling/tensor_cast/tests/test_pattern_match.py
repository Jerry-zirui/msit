import unittest

import torch
from parameterized import parameterized

from ..compilation import get_backend
from ..machine import A2

from ..model_config import ModelConfig, ParallelConfig, QuantConfig
from ..performance_model.analytic import AnalyticPerformanceModel
from ..runtime import Runtime
from ..transformer_model import TransformerModel


class PatternReplaceTestCase(unittest.TestCase):
    def setUp(self):
        num_tokens = 100
        self.compile_backend = get_backend()
        with torch.device("meta"):
            self.inputs = torch.empty([1, num_tokens], dtype=torch.long)
            self.position_ids = torch.empty([1, num_tokens], dtype=torch.long)

    @parameterized.expand(
        [
            ["Qwen/Qwen3-32B"],
        ]
    )
    def test_rms_norm_pattern(self, model_id):
        # FIXME: this test cannot pass with torch>=2.8, we should fix it
        num_tokens = 100
        model_config = ModelConfig(ParallelConfig(), QuantConfig())
        model = TransformerModel(model_id, model_config)
        model = torch.compile(
            model, backend=self.compile_backend, fullgraph=True, dynamic=True
        )
        machine_config = A2
        perf_model = AnalyticPerformanceModel(machine_config)
        with Runtime(perf_model, machine_config) as runtime, torch.no_grad():
            outputs = model.forward(self.inputs, self.position_ids)
            self.assertEqual(outputs.shape, (1, num_tokens, model.hidden_size))
        self.assertIn("rms_norm", runtime.table_averages())
