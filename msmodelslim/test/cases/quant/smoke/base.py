#  -*- coding: utf-8 -*-
#  Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
#  #
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#  #
#  http://www.apache.org/licenses/LICENSE-2.0
#  #
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import os
import shutil
import tempfile
import unittest
from abc import abstractmethod

import yaml

from msmodelslim.quant import SessionCfgV2
from msmodelslim.quant.processor import AscendV1Config


class SessionTestCaseBase(unittest.TestCase):

    def setUp(self):
        """测试前的准备工作"""

        self.temp_dir = tempfile.mkdtemp()
        self.temp_dir = os.path.realpath(self.temp_dir)
        self.assertTrue(os.path.exists(self.temp_dir))

        # 创建W8A8量化配置
        self.yaml_cfg_file = os.path.join(os.path.dirname(__file__), "configs", self.yaml_file_name())
        self.session_cfg = SessionCfgV2.model_validate(yaml.safe_load(open(self.yaml_cfg_file, "r"))['session_cfg'])

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    @abstractmethod
    def yaml_file_name(self) -> str:
        pass

    def setup_ascendv1(self):
        self.assertIsInstance(self.session_cfg.processor_groups[1].configs[0], AscendV1Config)
        ascendV1_saver_cfg = self.session_cfg.processor_groups[1].configs[0]
        ascendV1_saver_cfg.save_directory = self.temp_dir
