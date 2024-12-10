import os
import sys
import subprocess

from bad_case.bad_case_analyze import Analyzer
from utils.utils import execute_command, check_gpu, check_npu


class LogitsDump:
    def __init__(self, bad_case_list, gpu_run_script, npu_run_script, token_length, 
                 gpu_result_path, npu_result_path, output):
        self.bad_case_list = bad_case_list
        self.gpu_run_script = gpu_run_script
        self.npu_run_script = npu_run_script
        self.token_length = token_length
        self.gpu_result_path = gpu_result_path
        self.npu_result_path = npu_result_path
        self.output = output

    def is_file_path(self, path):
        return os.path.exists(path)
    
    def get_from_bad_case_list(self):
        if (self.is_file_path(self.bad_case_list)):
            with open(self.bad_case_list):
                # todo
                pass
        else:
            return self.bad_case_list
    
    def get_execute_cmd(script_path):
        if script_path.endswith('.sh'):
            return "bash"
        elif script_path.endswitch('.py'):
            return sys.executable.split('/')[-1]
        else:
            raise Exception("The running script is not fit '.sh' or '.py', please check")
        
    def get_logits_layer():
        layer = 31
        return layer

    def set_npu_run(self):
        # npu_logits_path = ""
        # set bad case list and dump token length
        # os.environ['LOGITS_SAVE_PATH']
        # os.environ['BAD_CASE_LIST'] = self.bad_case_list
        # os.environ['ASVE_TOKEN_LENGTH'] = self.token_length
        
        execute_cmd = self.get_execute_cmd(self.npu_run_script)

        cmd_dump_layer = [
            "msit",
            "llm",
            "dump",
            "--exec {} {}".format(execute_cmd, self.npu_run_script),
            "--type",
            "layer"
        ]

        execute_command(cmd_dump_layer)
        layer_id = self.get_logits_layer()

        cmd_dump_logits = [
            "msit",
            "llm",
            "dump",
            "--exec {} {}".format(execute_cmd, self.npu_run_script),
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
    
    def set_gpu_run(self):
        # gpu_logits_path = ""
        # set bad case list and dump token length
        # os.environ['LOGITS_SAVE_PATH']
        # os.environ['BAD_CASE_LIST'] = self.bad_case_list
        # os.environ['ASVE_TOKEN_LENGTH'] = self.token_length

        execute_cmd = self.get_execute_cmd(self.npu_run_script)
        cmd_dump_logits = f"{execute_cmd} {self.gpu_run_script}"
        execute_command(cmd_dump_logits)

        # return gpu_logits
    
    def dump_logits(self):
        if self.bad_case_list is not None:
            self.bad_case_list = self.get_from_bad_case_list()
        else:
            if self.npu_result_path is None or self.gpu_result_path is None:
                raise RuntimeError("please input the accuracy evaluation results of the dataset for NPU and GPU.")
            else:
                self.bad_case_list = Analyzer.from_csv(self.gpu_result_path, self.npu_result_path)

        if check_gpu():
            self.set_gpu_run()
        elif check_npu():
            self.set_npu_run()
        
    