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

import os

from msit.utils.path import MsitPath
from msit.common.log import logger
from msit.common.cli import run_subprocess
from msit.common.exceptions import MsitException
from msit.common.constants import DumpConst, PathConst, MsgConst


class CANNTools:
    def __init__(self):
        self.cann_path = os.environ.get(DumpConst.ENVVAR_ASCEND_TOOLKIT_HOME, DumpConst.DEFAULT_ASCEND_TOOLKIT_HOME)

    def model2json(self, model_path: str, json_path):
        model_path = MsitPath(model_path, PathConst.FILE, "r", \
                              PathConst.SIZE_20G, PathConst.SUFFIX_CONVERT_MODEL).check()
        json_path = MsitPath(json_path, PathConst.FILE, "w", suffix=PathConst.SUFFIX_JSON).check()
        atc = self._get_atc_path()
        logger.info("Start converting the model format to JSON.")
        if model_path.endswith(PathConst.SUFFIX_OM):
            mode_type = DumpConst.ATC_MODE_OM2JSON
        else:
            mode_type = DumpConst.ATC_MODE_GETXT2JSON
        act_cmd = [atc, "--mode="+mode_type, "--om="+model_path, "--json="+json_path]
        logger.info(f"The ATC command line: {' '.join(act_cmd)}.")
        run_subprocess(act_cmd)
        logger.info(f"The model has been converted to a JSON file, located at {json_path}.")

    def _get_atc_path(self):
        try:
            atc_path = MsitPath(
                os.path.join(self.cann_path, DumpConst.ENVVAR_ATC_FILE_PATH), 
                PathConst.FILE, PathConst.MODE_EXEC
            ).check()
        except Exception as e1:
            logger.error(str(e1))
            try:
                atc_path = MsitPath(
                    os.path.join(self.cann_path, DumpConst.ENVVAR_OLD_ATC_FILE_PATH), 
                    PathConst.FILE, PathConst.MODE_EXEC
                ).check()
            except Exception as e2:
                raise MsitException(MsgConst.CANN_FAILED) from e2
        return atc_path
    

cann_tools = CANNTools()
