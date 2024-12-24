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

import json
import pandas as pd

from msit_llm.common.log import logger
from msit_llm.logits_compare.bad_case.bad_case_analyze import Analyzer
from msit_llm.logits_compare.utils import execute_command, check_gpu, check_npu, get_timestamp
from msit_llm.common.utils import load_file_to_read_common_check, check_output_path_legality
from components.utils.file_open_check import ms_open, sanitize_csv_value, MAX_SIZE_LIMITE_NORMAL_FILE


def get_logits_layer() -> int:
        '''
        Function:
            Obtain the number of the last layer of the network based on the network model from the first dump.
        '''
        logger.info("Obtain the number of the last layer of the network based on the network model from the first dump")
        current_directory = os.getcwd()
        folders = [f for f in os.listdir(current_directory) if os.path.isdir(os.path.join(current_directory, f))]
        for folder in folders:
            logger.debug(f"all folder: {folder}")
            if folder[0:23] != "msit_logits_first_dump_":
                folders.remove(folder)
        for folder in folders:
            logger.debug(f"Prefix \"msit_logits_first_dump_\" folder: {folder}")
        if len(folders) != 1:
            logger.debug(f"Prefix \"msit_logits_first_dump_\" folders length: {len(folders)}")
            logger.error("Get biggest layer error: The folder with the prefix \"msit_logits_first_dump_\" must have only one instance." \
                          "Please manually delete the other folders.")
            raise RuntimeError
        logits_dump_layer_path = current_directory + "/" + folders[0]
        layer_dump_folders = [f for f in os.listdir(logits_dump_layer_path) \
                              if os.path.isdir(os.path.join(logits_dump_layer_path, f))]
        for folder in layer_dump_folders:
            if folder[0:10] != "msit_dump_":
                layer_dump_folders.remove(folder)
        # dump下来符合msit_dump_为前缀的应该只有一个，这个文件夹也应该作为临时文件，用于获得最大编号
        if len(layer_dump_folders) != 1:
            logger.error("Get biggest layer error: The folder with the prefix \"msit_dump_\" must have only one instance." \
                          "Please manually delete the other folders.")
            raise RuntimeError
        
        msit_dump_path = logits_dump_layer_path + "/" + layer_dump_folders[0]
        layer_path = msit_dump_path + "/" + "layer"
        layer_folders = [f for f in os.listdir(layer_path) if os.path.isdir(os.path.join(layer_path, f))]
        pid_path = layer_path + "/" + layer_folders[0]
        layer_names = [f for f in os.listdir(pid_path) if os.path.isfile(os.path.join(pid_path, f))]
        layer_nums = []
        for layer_name in layer_names:
            layer_num = re.search(r'\d+', layer_name)
            try:
                layer_num = int(layer_num.group())
            except:
                raise ValueError("Find layer number error")
            layer_nums.append(layer_num)

        try:
            logger.info(f"Remove temp first dump folder:{logits_dump_layer_path}")
            shutil.rmtree(logits_dump_layer_path) # 清理第一次dump下来的临时文件
        except FileNotFoundError as err:
            logger.error(f"File not found, canot remove: {err}")
            raise
        except PermissionError as err:
            logger.error(f"Permission not allow to remove file: {err}")
            raise

        logger.info(f"The number of the last layer of the model is: {max(layer_nums)}")
        return max(layer_nums)


def generate_new_jsonl(input_file, output_file, rows_to_keep):
    with ms_open(input_file, 'r', max_size=MAX_SIZE_LIMITE_NORMAL_FILE) as f:
        with ms_open(output_file, 'w', max_size=MAX_SIZE_LIMITE_NORMAL_FILE) as out_f:
            for idx, line in enumerate(f):
                if idx in rows_to_keep:
                    out_f.write(line)


def dataset_recover(dataset, dataset_path):
    dataset = dataset.lower()
    dataset_folder = os.path.join(dataset_path, dataset)
    backup_folder = os.path.join(dataset_path, "dataset_backup")

    if not os.path.exists(backup_folder):
        logger.error("Backup folder not exists, please check the folders.")
        raise RuntimeError

    if dataset == "boolq":        
        dataset_json_path = os.path.join(dataset_folder, "dev.jsonl")
        dataset_json_path_bak = backup_folder + "/" + dataset + "/" + "dev.jsonl"
        try:
            os.remove(dataset_json_path)
            shutil.copy(dataset_json_path_bak, dataset_folder)
            shutil.rmtree(backup_folder)
        except:
            logger.error("Dataset recovery faild")
            raise RuntimeError
        logger.info("Dataset recovery success")
    elif dataset == "humaneval":
        dataset_json_path = os.path.join(dataset_folder, "human-eval.jsonl")
        dataset_json_path_bak = backup_folder + "/" + dataset + "/" + "human-eval.jsonl"
        try:
            os.remove(dataset_json_path)
            shutil.copy(dataset_json_path_bak, dataset_folder)
            shutil.rmtree(backup_folder)
        except:
            logger.error("Dataset recovery faild")
            raise RuntimeError
        logger.info("Dataset recovery success")
    elif dataset == "ceval":
        dataset_val_path = os.path.join(dataset_folder, "val")
        dataset_val_path_bak = backup_folder + "/" + dataset + "/val"
        dataset_json_path = os.path.join(dataset_folder, "human-eval.jsonl")
        dataset_json_path_bak = backup_folder + "/" + dataset + "/" + "human-eval.jsonl"
        try:
            os.remove(dataset_json_path)
            shutil.rmtree(dataset_val_path)
            shutil.copy(dataset_json_path_bak, dataset_folder)
            shutil.copytree(dataset_val_path_bak, dataset_val_path)
            shutil.rmtree(backup_folder)
        except:
            logger.error("Dataset recovery faild")
            raise RuntimeError
        logger.info("Dataset recovery success")

def dataset_filter(dataset, bad_case_id_list, dataset_path):
    dataset = dataset.lower()
    dataset_folder = os.path.join(dataset_path, dataset)
    backup_folder = os.path.join(dataset_path, "dataset_backup")
    backup_dataset_folder = os.path.join(backup_folder, dataset)
    if os.path.exists(backup_folder):
        logger.error("Backup folder already exists, please manually remove the folders.")
        raise RuntimeError
    
    try:
        shutil.copytree(dataset_folder, backup_dataset_folder)
    except:
        logger.error("Backup dataset error")
        raise RuntimeError
    logger.debug("Dataset folder backup")

    if dataset == "boolq":
        dataset_json_path = os.path.join(dataset_folder, "dev.jsonl")
        dataset_json_path_bak = backup_folder + "/" + dataset + "/" + "dev.jsonl"
        try:
            os.remove(dataset_json_path)
        except:
            logger.error("Remove dataset json path error")
            raise RuntimeError
        generate_new_jsonl(dataset_json_path_bak, dataset_json_path, bad_case_id_list)
        logger.info("Filter dataset boolq json file success")
    elif dataset == "humaneval":
        dataset_json_path = os.path.join(dataset_folder, "human-eval.jsonl")
        dataset_json_path_bak = backup_folder + "/" + dataset + "/" + "human-eval.jsonl"
        try:
            os.remove(dataset_json_path)
        except:
            logger.error("Remove dataset json path error")
            raise RuntimeError
        generate_new_jsonl(dataset_json_path_bak, dataset_json_path, bad_case_id_list)
        logger.info("Filter dataset humaneval json file success")
    elif dataset == "ceval":
        wrong_dict = {}
        for item in bad_case_id_list:
            key, value = item.rsplit('_', 1)
            if key in wrong_dict:
                wrong_dict[key].append(int(value))
            else:
                wrong_dict[key] = [int(value)]
        
        for i, wrong_case in enumerate(wrong_dict):
            dataset_val_path = os.path.join(dataset_folder, "val")
            try:
                shutil.rmtree(dataset_val_path)
                os.makedirs(dataset_val_path, mode=0o700, exist_ok=False)
            except:
                logger.error("Remove or create ceval dataset val folder error")
                raise RuntimeError

            dataset_val_csv = os.path.join(dataset_val_path, f'{wrong_case}_val.csv')
            dataset_val_csv_bak = backup_folder + "/" + dataset + "/val" + "/" + f'{wrong_case}_val.csv'

            df = pd.read_csv(dataset_val_csv_bak)
            selected_ids = wrong_dict[wrong_case]
            filtered_df = df[df['id'].isin(selected_ids)]
            rows = [row for row in filtered_df]
            for line in rows:
                for ele in line:
                    sanitize_csv_value(ele)
            filtered_df.to_csv(dataset_val_csv, index=False)
        logger.info("Filter dataset ceval val folder success")
        
        dataset_json_path = os.path.join(dataset_folder, "subject_mapping.json")
        dataset_json_path_bak = backup_folder + "/" + dataset + "/" + "subject_mapping.json"
        with ms_open(dataset_json_path_bak, 'r', max_size=MAX_SIZE_LIMITE_NORMAL_FILE) as f:
            data = json.load(f)

        filtered_map = {key: data[key] for key in wrong_dict}
        with ms_open('/path/to/new/subject_mapping.json', 'w') as file:
            json.dump(filtered_map, file, ensure_ascii=False, indent=4)
        logger.info("Filter dataset ceval json file success")

class LogitsDump:
    def __init__(self, bad_case_path, model_infer_cmd, max_layer_id, dataset_type, dataset_path, token_length, 
                 gpu_acc_path, npu_acc_path, output):
        self.bad_case_path = bad_case_path
        self.model_infer_cmd = model_infer_cmd
        self.max_layer_id = max_layer_id
        self.dataset_type = dataset_type
        self.dataset_path = dataset_path
        self.token_length = token_length
        self.gpu_acc_path = gpu_acc_path
        self.npu_acc_path = npu_acc_path
        self.output = output
    
    def get_from_bad_case_path(self):
        self.bad_case_path = load_file_to_read_common_check(self.bad_case_path)
        return pd.read_csv(self.bad_case_path)
         

    # def save_bad_case_as_txt(self, bad_case_data):
    #     if self.output is not None:
    #         self.output = check_output_path_legality(self.output)
    #     else:
    #         self.output = os.path.dirname(os.path.abspath(__file__))
    #     queries = [f'"{str(item).replace("\"", "\\\"")}"' for item in bad_case_data['queries']]

    #     bad_case_txt_path = os.path.join(self.output, "bad_case_data.txt")

    #     with ms_open(bad_case_txt_path, mode='w') as f:
    #         f.write(f'[{",".join(queries)}]')
    #     logger.info("Save bad case data to bad_case_data.txt successfully")
        

    def set_npu_run(self, bad_case_data):
        '''
        Function:
            infer model in npu
        '''
        if self.output is not None:
            self.output = check_output_path_legality(self.output)
        # self.save_bad_case_as_txt(bad_case_data)

        bad_case_id_list = bad_case_data['key'].tolist()
        
        if self.dataset_path is None:
            logger.error("The dataset path for modeltest inference is None, please set the dataset path")
            raise RuntimeError
        dataset_filter(self.dataset_type, bad_case_id_list, self.dataset_path)

        if self.max_layer_id is None:
            layer_dump_path = "msit_logits_first_dump_" + get_timestamp()
            cmd_dump_layer = "msit llm dump --exec \"{}\" --type layer -o {}".format(self.model_infer_cmd, layer_dump_path)
            execute_command(cmd_dump_layer)
            logger.info("Dump command for layer id success.")

            layer_id = get_logits_layer()
        else:
            layer_id = self.max_layer_id

        # run_bash_path = "usr/local/Ascend/llm_model/tests/modeltest/run.sh"
        # input_path = os.path.join(self.output, "bad_case_data.txt")
        # model_name = "llama"
        # model_weight = "/usr/local/Ascend/llama3-8b/"
        # device_num = 8
        # modeltest_infer_cmd = "bash {} pa_fp16 precision_single [[512,512]] {} 1 {} {} {}".format(run_bash_path, input_path, \
        #                                                                                       model_name, model_weight, device_num)

        cmd_dump_logits = "msit llm dump --exec \"{}\" --type model tensor -ids {} -er 0,{} -child 0 -stp 1 -o {}"\
                            .format(self.model_infer_cmd, layer_id, self.token_length, self.output)

        execute_command(cmd_dump_logits)
        logger.info("Dump command for logits result success.")
        dataset_recover(self.dataset_type, self.dataset_path)
    
    def set_gpu_run(self, bad_case_data):
        '''
        Function:
            infer model. Before infer model, need to insert this code to model run script:
            from msit_llm import DumpConfig, register_hook #在模型py文件中文件开头导入DumpConfig和register_hook

            # dump_last_logits=True 参数表示要 dump 输出 logits
            # dump_path="./torch_dump" 参数指定 dump 保存路径
            dump_config = DumpConfig(dump_last_logits=True, token_range=list(range(1000)), dump_path="./torch_dump")
            register_hook(model, dump_config)  # model是要dump中间tensor的模型实例,在模型初始化后添加代码
        '''

        bad_case_id_list = bad_case_data['key'].tolist()

        if self.dataset_path is None:
            logger.error("The dataset path for modeltest inference is None, please set the dataset path")
            raise RuntimeError
        
        dataset_filter(self.dataset_type, bad_case_id_list, self.dataset_path)

        execute_command(self.model_infer_cmd)
        logger.info("Dump command for logits result success.")
        dataset_recover(self.dataset_type, self.dataset_path)
    
    def dump_logits(self):
        if self.bad_case_path is not None:
            bad_case_data = self.get_from_bad_case_path()
        else:
            if self.npu_acc_path is None or self.gpu_acc_path is None:
                logger.error("Please input bad case path or accuracy evaluation results in two environments")
                raise RuntimeError
            else:
                # bad_case会存放在当前文件夹./msit_bad_case/analyzer/msit_bad_case_result_{timestamp}.csv
                bad_case_data = Analyzer.from_csv(self.gpu_acc_path, self.npu_acc_path)

        if bad_case_data is None:
            logger.error("Bad case data is None, please check")
            raise RuntimeError
        
        if check_gpu():
            logger.info("The current process is running in an GPU environment and will execute the GPU dump")
            self.set_gpu_run(bad_case_data)
        elif check_npu():
            logger.info("The current process is running in an NPU environment and will execute the NPU dump")
            self.set_npu_run(bad_case_data)
        
    