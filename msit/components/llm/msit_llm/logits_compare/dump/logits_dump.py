import os
import re
import sys
import shutil
import subprocess

import pandas as pd

from utils.log import logger
from bad_case.bad_case_analyze import Analyzer
from utils.utils import execute_command, check_gpu, check_npu


class LogitsDump:
    def __init__(self, bad_case_path, model_infer_cmd, token_length, 
                 gpu_acc_path, npu_acc_path, output):
        self.bad_case_path = bad_case_path
        self.model_infer_cmd = model_infer_cmd
        self.token_length = token_length
        self.gpu_acc_path = gpu_acc_path
        self.npu_acc_path = npu_acc_path
        self.output = output

    def is_file_path(self, path):
        return os.path.exists(path)
    
    def get_from_bad_case_path(self):
        if (self.is_file_path(self.bad_case_path)):
            return pd.read_csv(self.bad_case_path)
    
    def get_execute_cmd(script_path):
        if script_path.endswith('.sh'):
            return "bash"
        elif script_path.endswitch('.py'):
            return sys.executable.split('/')[-1]
        else:
            raise Exception("The running script is not fit '.sh' or '.py', please check")
        
    def get_logits_layer() -> int:
        current_directory = os.getcwd()
        folders = [f for f in os.listdir(current_directory) if os.path.isdir(os.path.join(current_directory, f))]
        for folder in folders:
            if folder[0:10] != "msit_dump_":
                folders.remove(folder)
        if len(folders) != 1:
            logger.error("Get biggest layer error: model dump layer error")
            raise RuntimeError
        msit_dump_path = current_directory + "/" + folders[0]
        layer_path = msit_dump_path + "/" + "layer"
        layer_folders = [f for f in os.listdir(layer_path) if os.path.isdir(os.path.join(layer_path, f))]
        if len(layer_folders) != 1:
            logger.error("Get biggest layer error: model dump layer error")
            raise RuntimeError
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
            shutil.rmtree(msit_dump_path)
        except FileNotFoundError as err:
            logger.error(f"File not found, canot remove: {err}")
            raise
        except PermissionError as err:
            logger.error(f"Permission not allow to remove file: {err}")
            raise

        logger.info(f"The number of the last layer of the model is: {max(layer_nums)}")
        return max(layer_nums)

    def set_npu_run(self, bad_case_list):
        '''
        Function:
            Construct bad case dataset with bad case analyze result.
            infer model
        '''
        # npu_logits_path = ""
        # set bad case list and dump token length
        # os.environ['LOGITS_SAVE_PATH']
        # os.environ['BAD_CASE_LIST'] = self.bad_case_list
        # os.environ['ASVE_TOKEN_LENGTH'] = self.token_length

        cmd_dump_layer = [
            "msit",
            "llm",
            "dump",
            "--exec {}".format(self.model_infer_cmd),
            "--type",
            "layer"
        ]

        execute_command(cmd_dump_layer)

        layer_id = self.get_logits_layer()

        cmd_dump_logits = [
            "msit",
            "llm",
            "dump",
            "--exec {}".format(self.model_infer_cmd),
            "--type",
            "model",
            "tensor",
            "-ids",
            layer_id,
            "-er 0,{}".format(self.token_length),
            "-child",
            "Flase",
            "-stp",
            "1"
        ]

        execute_command(cmd_dump_logits)
    
    def set_gpu_run(self, bad_case_list):
        '''
        Function:
            Construct bad case dataset with bad case analyze result.
            infer model
        '''
        # gpu_logits_path = ""
        # set bad case list and dump token length
        # os.environ['LOGITS_SAVE_PATH']
        # os.environ['BAD_CASE_LIST'] = self.bad_case_list
        # os.environ['ASVE_TOKEN_LENGTH'] = self.token_length

        execute_command(self.model_infer_cmd)

        # return gpu_logits
    
    def dump_logits(self):
        if self.bad_case_path is not None:
            bad_case_list = self.get_from_bad_case_path()
        else:
            if self.npu_acc_path is None or self.gpu_acc_path is None:
                raise RuntimeError("please input the accuracy evaluation results of the dataset for NPU and GPU.")
            else:
                bad_case_list = Analyzer.from_csv(self.gpu_acc_path, self.npu_acc_path)

        if check_gpu():
            self.set_gpu_run(bad_case_list)
        elif check_npu():
            self.set_npu_run(bad_case_list)
        
    