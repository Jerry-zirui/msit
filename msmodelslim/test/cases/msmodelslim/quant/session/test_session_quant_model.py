import unittest
from unittest.mock import patch, MagicMock
import torch.nn as nn
from pydantic import BaseModel

# Assuming all necessary imports are already defined in your original code
from typing import Dict, Optional, List, Any
from msmodelslim.quant.session.session import M4, W8A8, W8A8_DYNAMIC, FA3
from msmodelslim.quant.session.session import M4ProcessorConfig, SessionConfig, process_session_cfg, W8A8QuantConfig, \
    W8A8ProcessorConfig, W8A8DynamicQuantConfig, W8A8DynamicProcessorConfig, FA3ProcessorConfig, M3ProcessorConfig

# Mocking classes and functions
class MockAntiOutlierConfig(BaseModel):
    dev_type: str
    dev_id: int
    anti_method: Optional[str] = None

class MockQuantConfig(BaseModel):
    dev_type: str
    dev_id: int
    _cur_config: MagicMock

    def __init__(self, dev_type, dev_id):
        super().__init__(dev_type=dev_type, dev_id=dev_id)
        self._cur_config = MagicMock(act_method=None, disable_names=None, is_dynamic=False)

    def fa_quant(self):
        return self

    def _modify_quant_param(self):
        pass

class MockCalibrator(MagicMock):
    def run(self):
        pass

    def save(self, output_path, safetensors_name, json_name, save_type, part_file_size):
        pass

class MockAntiOutlier(MagicMock):
    def process(self):
        pass

@patch('msmodelslim.pytorch.llm_ptq.anti_outlier.AntiOutlier', new=MockAntiOutlier)
@patch('msmodelslim.pytorch.llm_ptq.llm_ptq_tools.Calibrator', new=MockCalibrator)
@patch('msmodelslim.pytorch.llm_ptq.llm_ptq_tools.QuantConfig', new=MockQuantConfig)
@patch('msmodelslim.pytorch.llm_ptq.anti_outlier.AntiOutlierConfig', new=MockAntiOutlierConfig)
class TestProcessSessionCfg(unittest.TestCase):

    def test_process_session_cfg_with_anti_outlier(self):
        # Arrange
        processor_cfg_map = {M4: M4ProcessorConfig()}
        session_cfg = SessionConfig(processor_cfg_map=processor_cfg_map, device='npu')
        expected_anti_cfg = MockAntiOutlierConfig(dev_type='npu', dev_id=0)
        expected_anti_cfg.anti_method = M4
        expected_quant_cfg = MockQuantConfig(dev_type='npu', dev_id=0)
        expected_save_cfg = None

        # Act
        result = process_session_cfg(session_cfg, device_id=0)

        # Assert
        self.assertEqual(result[0].dev_type, expected_anti_cfg.dev_type)
        self.assertEqual(result[0].dev_id, expected_anti_cfg.dev_id)
        self.assertEqual(result[0].anti_method, expected_anti_cfg.anti_method)
        self.assertEqual(result[1].dev_type, expected_quant_cfg.dev_type)
        self.assertEqual(result[1].dev_id, expected_quant_cfg.dev_id)
        self.assertEqual(result[2], expected_save_cfg)

    def test_process_session_cfg_with_quantization(self):
        # Arrange
        w8a8_config = W8A8QuantConfig(act_method='minmax')
        w8a8_processor_config = W8A8ProcessorConfig(cfg=w8a8_config, disable_names=['layer1'])
        processor_cfg_map = {W8A8: w8a8_processor_config}
        session_cfg = SessionConfig(processor_cfg_map=processor_cfg_map, device='npu')
        expected_anti_cfg = None
        expected_quant_cfg = MockQuantConfig(dev_type='npu', dev_id=0)
        expected_quant_cfg._cur_config.act_method = 1
        expected_quant_cfg._cur_config.disable_names = ['layer1']
        expected_save_cfg = None

        # Act
        result = process_session_cfg(session_cfg, device_id=0)

        # Assert
        self.assertEqual(result[0], expected_anti_cfg)
        self.assertEqual(result[1]._cur_config.act_method, expected_quant_cfg._cur_config.act_method)
        self.assertEqual(result[1]._cur_config.disable_names, expected_quant_cfg._cur_config.disable_names)
        self.assertEqual(result[2], expected_save_cfg)

    def test_process_session_cfg_with_fa3_quantization(self):
        # Arrange
        w8a8_dynamic_config = W8A8DynamicQuantConfig(act_method='histogram')
        w8a8_dynamic_processor_config = W8A8DynamicProcessorConfig(cfg=w8a8_dynamic_config, disable_names=['layer2'])
        fa3_processor_config = FA3ProcessorConfig()
        processor_cfg_map = {W8A8_DYNAMIC: w8a8_dynamic_processor_config, FA3: fa3_processor_config}
        session_cfg = SessionConfig(processor_cfg_map=processor_cfg_map, device='npu')
        expected_anti_cfg = None
        expected_quant_cfg = MockQuantConfig(dev_type='npu', dev_id=0)
        expected_quant_cfg._cur_config.act_method = 2
        expected_quant_cfg._cur_config.disable_names = ['layer2']
        expected_quant_cfg._cur_config.is_dynamic = True
        expected_save_cfg = None

        # Act
        result = process_session_cfg(session_cfg, device_id=0)

        # Assert
        self.assertEqual(result[0], expected_anti_cfg)
        self.assertEqual(result[1]._cur_config.act_method, expected_quant_cfg._cur_config.act_method)
        self.assertEqual(result[1]._cur_config.disable_names, expected_quant_cfg._cur_config.disable_names)
        self.assertEqual(result[1]._cur_config.is_dynamic, expected_quant_cfg._cur_config.is_dynamic)
        self.assertEqual(result[2], expected_save_cfg)

    def test_process_session_cfg_with_invalid_processor(self):
        # Arrange
        invalid_processor_config = M3ProcessorConfig()
        processor_cfg_map = {'invalid': invalid_processor_config}
        session_cfg = SessionConfig(processor_cfg_map=processor_cfg_map, device='npu')

        # Act & Assert
        with self.assertRaises(ValueError) as context:
            process_session_cfg(session_cfg, device_id=0)
        self.assertTrue("The processor_cfg_map in session_config is not supported, please check." in str(context.exception))

if __name__ == '__main__':
    unittest.main()
