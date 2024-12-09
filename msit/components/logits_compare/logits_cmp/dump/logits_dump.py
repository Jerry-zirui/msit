import os
import subprocess


class LogitsDump:
    def __init__(self, bad_case_list, gpu_run_script, npu_run_script, token_length, environment):
        self.bad_case_list = bad_case_list
        self.gpu_run_script = gpu_run_script
        self.npu_run_script = npu_run_script
        self.token_length = token_length
        self.environment = environment

    def is_file_path(self, path):
        return os.path.exists(path)
    
    def get_from_bad_case_list(self):
        if (self.is_file_path(self.bad_case_list)):
            with open(self.bad_case_list):
                pass
        else:
            return self.bad_case_list
    
    def set_npu_run(self):
        npu_logits_path = ""
        # set bad case list and dump token length
        # os.environ['LOGITS_SAVE_PATH']
        # os.environ['BAD_CASE_LIST'] = self.bad_case_list
        # os.environ['ASVE_TOKEN_LENGTH'] = self.token_length

        cmd = ""
        if self.npu_run_script is not None:
            npu_logits = subprocess.run(self.npu_run_script)

        npu_logits = subprocess.run(cmd)
    
    def set_gpu_run(self):
        gpu_logits_path = ""
        # set bad case list and dump token length
        # os.environ['LOGITS_SAVE_PATH']
        # os.environ['BAD_CASE_LIST'] = self.bad_case_list
        # os.environ['ASVE_TOKEN_LENGTH'] = self.token_length

        cmd = ""
        if self.gpu_run_script is not None:
            gpu_logits = subprocess.run(self.gpu_run_script)
        gpu_logits = subprocess.run(cmd)
        # return gpu_logits
    
    def dump_logits(self):
        self.bad_case_list = self.get_from_bad_case_list()

        if self.environment.lower() == "gpu":
            self.set_gpu_run()
        elif self.environment.lower() == "npu":
            self.set_npu_run()
    