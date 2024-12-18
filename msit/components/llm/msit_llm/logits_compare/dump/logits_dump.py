# Copyright (c) 2024-2024 Huawei Technologies Co., Ltd.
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
import re
import sys
import shutil
import subprocess

import pandas as pd

from msit_llm.common.log import logger
from msit_llm.logits_compare.bad_case.bad_case_analyze import Analyzer
from msit_llm.logits_compare.utils import execute_command, check_gpu, check_npu, get_timestamp
from msit_llm.common.utils import load_file_to_read_common_check, check_output_path_legality


class LogitsDump:
    def __init__(self, bad_case_path, dataset_path, model_infer_cmd, max_layer_id, token_length, 
                 gpu_acc_path, npu_acc_path, output):
        self.bad_case_path = bad_case_path
        self.dataset_path = dataset_path
        self.model_infer_cmd = model_infer_cmd
        self.max_layer_id = max_layer_id
        self.token_length = token_length
        self.gpu_acc_path = gpu_acc_path
        self.npu_acc_path = npu_acc_path
        self.output = output
    
    def get_from_bad_case_path(self):
        self.bad_case_path = load_file_to_read_common_check(self.bad_case_path)
        return pd.read_csv(self.bad_case_path)
         
    def get_logits_layer(self) -> int:
        '''
        Function:
            Obtain the number of the last layer of the network based on the network model from the first dump.
        '''
        current_directory = os.getcwd()
        folders = [f for f in os.listdir(current_directory) if os.path.isdir(os.path.join(current_directory, f))]
        for folder in folders:
            if folder[0:23] != "msit_logits_dump_layer_":
                folders.remove(folder)
        if len(folders) != 1:
            for foler in folders:
                try:
                    shutil.rmtree(current_directory + "/" + foler) # 清理
                except FileNotFoundError as err:
                    logger.error(f"File not found, canot remove: {err}")
                    raise
            logger.error("Get biggest layer error: msit_logits_dump_layer_ folder must exists one")
            raise RuntimeError
        logits_dump_layer_path = current_directory + "/" + folders[0]
        layer_dump_folders = [f for f in os.listdir(logits_dump_layer_path) \
                              if os.path.isdir(os.path.join(logits_dump_layer_path, f))]
        for folder in layer_dump_folders:
            if folder[0:10] != "msit_dump_":
                folders.remove(folder)
        # dump下来符合msit_dump_为前缀的应该只有一个，这个文件夹也应该作为临时文件，用于获得最大编号
        if len(layer_dump_folders) != 1:
            try:
                shutil.rmtree(logits_dump_layer_path) # 清理
            except FileNotFoundError as err:
                logger.error(f"File not found, canot remove: {err}")
                raise
            logger.error("Get biggest layer error: msit_dump_ folder must exists one")
            raise RuntimeError
        
        msit_dump_path = logits_dump_layer_path + "/" + layer_dump_folders[0]
        layer_path = msit_dump_path + "/" + "layer"
        layer_folders = [f for f in os.listdir(layer_path) if os.path.isdir(os.path.join(layer_path, f))]
        pid_path = layer_path + "/" + layer_folders[0]
        layer_names = [f for f in os.listdir(pid_path) if os.path.isfile(os.path.join(pid_path, f))]
        layer_nums = []
        for layer_name in layer_names:
            layer_num = re.search(r"(\d+)\.json", layer_name)
            try:
                layer_num = int(layer_num)
            except:
                raise ValueError("Find layer number error")
            layer_nums.append(layer_num)

        try:
            shutil.rmtree(msit_dump_path) # 清理第一次dump下来的临时文件
        except FileNotFoundError as err:
            logger.error(f"File not found, canot remove: {err}")
            raise
        except PermissionError as err:
            logger.error(f"Permission not allow to remove file: {err}")
            raise

        logger.info(f"The number of the last layer of the model is: {max(layer_nums)}")
        return max(layer_nums)


    def set_npu_run(self):
        '''
        Function:
            infer model in npu
        '''
        # npu_logits_path = ""
        # set bad case list and dump token length
        # os.environ['LOGITS_SAVE_PATH']
        # os.environ['BAD_CASE_LIST'] = self.bad_case_list
        # os.environ['ASVE_TOKEN_LENGTH'] = self.token_length
        if self.output is not None:
            self.output = check_output_path_legality(self.output)

        # bad_case_list = bad_case_data['key'].tolist()
        if self.max_layer_id is None:
            layer_dump_path = "msit_logits_dump_layer_" + get_timestamp()
            layer_dump_path = check_output_path_legality(layer_dump_path)
            cmd_dump_layer = "msit llm dump --exec \"{}\" --type layer -o {}".format(self.model_infer_cmd, layer_dump_path)
            execute_command(cmd_dump_layer)
            logger.info("Dump command for layer id success.")

            layer_id = self.get_logits_layer()
        else:
            layer_id = self.max_layer_id

        cmd_dump_logits = "msit llm dump --exec \"{}\" --type model tensor -ids {} -er 0,{} -child Flase, -stp 1 -o {}"\
                            .format(self.model_infer_cmd, layer_id, self.token_length, self.output)

        # execute_command(self.model_infer_cmd)
        execute_command(cmd_dump_logits)
        logger.info("Dump command for logits result success.")
    
    def set_gpu_run(self):
        '''
        Function:
            infer model. Before infer model, need to insert this code to model run script:
            from msit_llm import DumpConfig, register_hook #在模型py文件中文件开头导入DumpConfig和register_hook

            # dump_last_logits=True 参数表示要 dump 输出 logits
            # dump_path="./torch_dump" 参数指定 dump 保存路径
            dump_config = DumpConfig(dump_last_logits=True, token_range=list(range(1000)), dump_path="./torch_dump")
            register_hook(model, dump_config)  # model是要dump中间tensor的模型实例，在模型初始化后添加代码
        '''
        # gpu_logits_path = ""
        # set bad case list and dump token length
        # os.environ['LOGITS_SAVE_PATH']
        # os.environ['BAD_CASE_LIST'] = self.bad_case_list
        # os.environ['ASVE_TOKEN_LENGTH'] = self.token_length

        # bad_case_list = bad_case_data['key'].tolist()

        execute_command(self.model_infer_cmd)
        logger.info("Dump command for logits result success.")

        # return gpu_logits
    
    def dump_logits(self):
        if self.bad_case_path is not None:
            bad_case_data = self.get_from_bad_case_path()
        else:
            if self.npu_acc_path is None or self.gpu_acc_path is None:
                raise RuntimeError("Bad case analyzer: "\
                                   "please input the accuracy evaluation results of the dataset for NPU and GPU.")
            else:
                # bad_case会存放在当前文件夹./msit_bad_case/analyzer/msit_bad_case_result_{timestamp}.csv
                bad_case_data = Analyzer.from_csv(self.gpu_acc_path, self.npu_acc_path)

        if check_gpu():
            logger.info("The current process is running in an GPU environment and will execute the GPU dump")
            self.set_gpu_run()
        elif check_npu():
            logger.info("The current process is running in an NPU environment and will execute the NPU dump")
            self.set_npu_run()
        
    