# Copyright Huawei Technologies Co., Ltd. 2024-2024. All rights reserved.
import glob
import json
import os
import stat
from pathlib import Path
import math

import torch
import torch.nn.functional as F
import torch_npu
import pandas as pd
from transformers import PreTrainedModel, AutoTokenizer
from tqdm import tqdm

from precision_tool.security import json_safe_load, json_safe_dump, get_valid_path
from precision_tool import logger

supported_dataset = ["boolq", "ceval_0_shot", "ceval_5_shot", "humaneval", "truthfulqa", "mmlu"]

supported_hardware = ["npu"]

TENSOR_TYPE_PYTORCH = "pt"
DATASET_HUMAN_EVAL = "humaneval"


def is_running_on_npu(device_name):
    return device_name.lower() == "npu"


class PrecisionTest:
    def __init__(self, model, tokenizer, dataset, batch_size, hardware_type,
                 tokenizer_return_type_id=False, shot = 5):
        """
        @param model:
            llm to run the test, should be an instance of transformers.PreTrainedModel
        @param dataset:
            dataset to test precision
        @param batch_size:
            batch_size to run inference
        @param hardware_type:
            currently only npu is supported
        @param tokenizer_return_type_id:
            tokenizer return token type id
        """
        self.logger = logger
        self.logger.info("Ready to init precision tool.")
        self.dataset = dataset
        if not self.__verify_dataset():
            raise TypeError("Dataset setting failed.")
        self.model = model
        if not self.__verify_model():
            raise TypeError("Invalid model.")
        self.device = model.device
        self.tokenizer_return_type_id = tokenizer_return_type_id
        if not isinstance(self.tokenizer_return_type_id, bool):
            raise TypeError("Tokenizer return type id must be bool.")
        self.tokenizer = tokenizer
        if not self.__verify_tokenizer():
            raise TypeError("Tokenizer must be matched with model.")
        self.batch_size = batch_size
        if not self.__verify_batch_size():
            raise TypeError("Batch size must be a positive integer.")
        self.hardware_type = hardware_type
        if self.hardware_type not in supported_hardware:
            raise TypeError(f"Hardware type {self.hardware_type} is not supported.")
        
        self.script_path = os.path.dirname(os.path.abspath(__file__))
        self.dataset_path = os.path.join(self.script_path, "dataset", self.dataset)
        if not os.path.exists(self.dataset_path):
            raise EnvironmentError(f"Dataset was not found, valid path should be '{self.dataset_path}")
        self.result_file = ""
        self.logger.info("Precision test was inited.")

    def test(self):
        self.logger.info("Begin to run precision test.")
        torch.manual_seed(1)
        self.__run_test()
        self.logger.info("Precision test has finished.")

    def __verify_batch_size(self):
        if not isinstance(self.batch_size, int) or isinstance(self.batch_size, bool):
            self.logger.error("Batch size must be an integer")
            return False
        if not self.batch_size > 0:
            self.logger.error("Batch size must be positive")
            return False
        return True

    def __verify_dataset(self):
        if not isinstance(self.dataset, str):
            self.logger.error("Dataset should be a string")
            return False
        if self.dataset not in supported_dataset:
            self.logger.error(f"Dataset {self.dataset} is not supported. Use {supported_dataset} instead.")
            return False
        if self.dataset == DATASET_HUMAN_EVAL:
            try:
                from human_eval.evaluation import evaluate_functional_correctness
            except Exception as e:
                self.logger.error(f"Import human_eval test package failed. Error info is as below. \n {e}")
                return False
        return True

    def __verify_model(self):
        if not isinstance(self.model, PreTrainedModel):
            self.logger.error(f"Model is not a valid model, type is {type(self.model)}")
            return False
        return True

    def __verify_tokenizer(self):
        text = "hello world"
        inputs = (self.tokenizer(text, return_tensors="pt", return_token_type_ids=self.tokenizer_return_type_id)
                  .to(self.model.device))
        try:
            with torch.no_grad():
                self.model(**inputs)
        except Exception as e:
            self.logger.error(f"{e}")
            self.logger.error("Model and tokenizer are not compatible. Cannot simply use model API.")
            self.logger.error(f"Model type is {type(self.model)}")
            self.logger.error(f"Tokenizer type is {type(self.tokenizer)}")
            return False
        try:
            with torch.no_grad():
                self.model.generate(**inputs, do_sample=False, max_new_tokens=1)
        except Exception as e:
            self.logger.error(f"{e}")
            self.logger.error("Model and tokenizer are not compatible. Cannot simply use generate API.")
            self.logger.error(f"Model type is {type(self.model)}")
            self.logger.error(f"Tokenizer type is {type(self.tokenizer)}")
            return False
        self.logger.info("Model and Tokenizer are compatible.")
        return True

    def __verify_shot(self):
        if not isinstance(self.shot, int):
            self.logger.error("shot must be an integer")
            return False
        if not self.shot > 0:
            self.logger.error("shot must be positive")
            return False
        return True

    def __run_test(self):
        if self.dataset == 'ceval_0_shot':
            self.__run_full_dataset_ceval_0_shot()
        elif self.dataset == 'ceval_5_shot':
            self.__run_full_dataset_ceval_5_shot()
        elif self.dataset == 'boolq':
            self.__run_full_dataset_boolq()
        elif self.dataset == 'humaneval':
            self.__run_full_dataset_humaneval()
        elif self.dataset == 'truthfulqa':
            self.__run_full_dataset_truthfulqa()
        elif self.dataset == 'mmul':
            self.__run_full_dataset_mmlu()
        else:
            raise TypeError("Unsupported dataset")

    def __run_full_dataset_ceval_0_shot(self):
        choices = ["A", "B", "C", "D"]
        choice_tokens = [self.tokenizer.encode(choice, add_special_tokens=False)[0] for choice in choices]

        extraction_prompt = '综上所述，ABCD中正确的选项是：'

        def build_prompt(text):
            return "[Round {}]\n\n问：{}\n\n答：".format(1, text)

        def run_test():
            correct_total, sum_total = 0, 0
            for entry in glob.glob((Path(self.dataset_path) / "val/**/*.jsonl").as_posix(), recursive=True):
                correct, dataset = 0, []

                with open(entry, encoding='utf-8') as file:
                    for line in file:
                        single_json = json.loads(line)
                        dataset.append(single_json)

                dataset_num = len(dataset)

                dataloader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size)
                for batch in tqdm(dataloader):
                    texts = batch["inputs_pretokenized"]
                    queries = [build_prompt(query) for query in texts]
                    inputs = self.tokenizer(queries, padding=True, return_tensors=TENSOR_TYPE_PYTORCH, truncation=True,
                                            return_token_type_ids=self.tokenizer_return_type_id).to(self.device)
                    outputs = self.model.generate(**inputs, do_sample=False, max_new_tokens=512)
                    intermediate_outputs = []
                    for idx in range(len(outputs)):
                        output = outputs.tolist()[idx][len(inputs["input_ids"][idx]):]
                        response = self.tokenizer.decode(output)
                        intermediate_outputs.append(response)
                    answer_texts = []
                    for text, intermediate in zip(texts, intermediate_outputs):
                        answer_texts.append(text + intermediate + "\n" + extraction_prompt)
                    input_tokens = []
                    for answer_text in answer_texts:
                        input_tokens.append(build_prompt(answer_text))
                    inputs = self.tokenizer(input_tokens, padding=True, return_tensors=TENSOR_TYPE_PYTORCH,
                                            truncation=True,
                                            return_token_type_ids=self.tokenizer_return_type_id).to(self.device)
                    outputs = self.model(**inputs)
                    logits = outputs.logits[:, -1, :]
                    logits = logits[:, choice_tokens]
                    preds = logits.argmax(dim=-1)
                    correct += (preds.cpu() == batch["label"]).sum().item()
                correct_total += correct
                sum_total += dataset_num
            return correct_total, sum_total

        with torch.no_grad():
            correct_total, sum_total = run_test()

        if sum_total == 0:
            self.logger.error("Did not ran any test, maybe wrong cevel_0_shot dataset folder.")
        else:
            self.logger.info(
                f"correct rate:{correct_total / sum_total}, correct total:{correct_total}, sum_total:{sum_total}")

    def __run_full_dataset_ceval_5_shot(self):
        choices = ["A", "B", "C", "D"]
        shot = 5

        def get_subject_mapping():
            subject_mapping_path = os.path.join(self.dataset_path, "subject_mapping.json")
            with open(subject_mapping_path) as f:
                subject_mapping = json.load(f)
            return subject_mapping

        def load_csv_by_task_name(task_name, dataset_path):
            dev_file_path = get_valid_path(os.path.join(dataset_path, "dev", task_name + "_dev.csv"))
            dev_df = pd.read_csv(dev_file_path, header=None)[:shot + 1]
            val_file_path = get_valid_path(os.path.join(dataset_path, "val", task_name + "_val.csv"))
            val_df = pd.read_csv(val_file_path, header=None)

            dev_df = dev_df.iloc[1:, 1:]
            val_df = val_df.iloc[1:, 1:]
            return dev_df, val_df

        def format_subject(subject):
            str_units = subject.split("_")
            res = ""
            for entry in str_units:
                res += " " + entry
            return res

        def format_example(df, idx, include_answer=True):
            prompt = df.iloc[idx, 0]
            k = len(choices)
            for j in range(k):
                prompt += "\n{}. {}".format(choices[j], df.iloc[idx, j + 1])
            prompt += "\nAnswer:"
            if include_answer:
                prompt += " {}\n\n".format(df.iloc[idx, k + 1])
            return prompt

        def gen_prompt(train_df, subject, k=-1):
            prompt = "The following are multiple choice questions (with answers) about {}.\n\n".format(
                format_subject(subject))
            if k == -1:
                k = train_df.shape[0]
            for i in range(k):
                prompt += format_example(train_df, i)
            return prompt

        correct_total = 0
        sum_total = 0

        subject_mapping = get_subject_mapping()
        index = 1
        for task_name in tqdm(subject_mapping):
            dev_df, val_df = load_csv_by_task_name(task_name, self.dataset_path)
            correct = 0
            task_len = val_df.shape[0]
            for i in range(math.ceil(task_len / self.batch_size)):
                q_num = self.batch_size if (i + 1) * self.batch_size <= task_len else task_len - i * self.batch_size
                prompt_ends = []
                for j in range(q_num):
                    prompt_ends.append(format_example(val_df, i * self.batch_size + j, include_answer=False))
                train_prompts = [gen_prompt(dev_df, task_name, shot)] * q_num
                prompt = [t + p for t, p in zip(train_prompts, prompt_ends)]
                labels = [val_df.iloc[i * self.batch_size + j, val_df.shape[1] - 1] for j in range(q_num)]
                prompts = [prpt.encode().decode(encoding="utf8") for prpt in prompt]
                inputs = self.tokenizer(prompts, padding=True, return_tensors=TENSOR_TYPE_PYTORCH, truncation=True,
                                        return_token_type_ids=self.tokenizer_return_type_id).to(self.device)
                outputs = self.model.generate(**inputs, do_sample=False, max_new_tokens=20)
                answers = []
                for idx in range(len(outputs)):
                    output = outputs.tolist()[idx][len(inputs["input_ids"][idx]):]
                    response = self.tokenizer.decode(output)
                    answers.append(response)

                answer_results = [answer.lstrip()[0] if answer else "-1" for answer in answers]
                is_correct = []
                for answer_result, label in zip(answer_results, labels):
                    is_correct.append("Correct" if answer_result == label else "Wrong")
                correct += is_correct.count("Correct")
            correct_total += correct
            sum_total += task_len
            index += 1
        if sum_total == 0:
            self.logger.error(
                f"Did not ran any test, maybe wrong cevel_5_shot dataset folder. Current folder is {self.dataset_path}")
        else:
            self.logger.info(
                f"correct rate:{correct_total / sum_total}, correct total:{correct_total}, sum_total:{sum_total}")

    def __run_full_dataset_humaneval(self):
        def cleanup_code(code: str) -> str:
            code_splits = code.split("\n")
            is_empty_line = False
            ind_empty_line = None
            for i, line in enumerate(code_splits):
                if len(line.strip()) > 0 and line[0] != ' ' and line[0] != '\t':
                    is_empty_line = True
                    ind_empty_line = i
                    break
            if is_empty_line:
                code = "\n".join(code_splits[:ind_empty_line])
            else:
                end_words = ["\ndef", "\nclass", "\n#", "\nassert", '\n"""', "\nprint", "\nif", "\n\n\n"]
                for w in end_words:
                    if w in code:
                        code = code[:code.rfind(w)]
            return code

        def run_test():
            for entry in tqdm(glob.glob((Path(self.dataset_path) / "*.jsonl").as_posix(), recursive=True),
                              desc='global'):
                dataset = []
                with open(entry, encoding='utf-8') as f:
                    for line in f:
                        line_json = json.loads(line)
                        dataset.append(line_json)

                samples = []
                dataloader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size)
                for _, batch in enumerate(tqdm(dataloader)):
                    task_ids = [task_id.split('/')[1] for task_id in batch["task_id"]]
                    queries = [prompt.strip() for prompt in batch["prompt"]]
                    inputs = self.tokenizer(queries, padding=True, return_tensors=TENSOR_TYPE_PYTORCH,
                                            truncation=True).to(self.device)
                    outputs = self.model.generate(inputs=inputs.input_ids,
                                                  attention_mask=inputs.attention_mask, do_sample=False,
                                                  max_new_tokens=512)
                    for idx, output in enumerate(outputs.tolist()):
                        output = output[len(inputs["input_ids"][idx]):]
                        response = self.tokenizer.decode(output)
                        response_cleaned_up = cleanup_code(response)
                        result = dict(
                            task_id="HumanEval/" + task_ids[idx],
                            completion=response_cleaned_up,
                        )
                        samples += [result]
                self.__save_humaneval_res(samples)
                self.logger.info(f"Single question check result has been written to {self.result_file}.")
                result = evaluate_functional_correctness(self.result_file, [1], 4, 3.0, entry)
                self.logger.info(result)

        try:
            from human_eval.evaluation import evaluate_functional_correctness
        except ImportException as e:
            self.logger.error(f"Import human_eval test package failed. Error info is as below. \n {e}")
            return

        with torch.no_grad():
            try:
                run_test()
            except Exception as e:
                self.logger.error(f"Unable to run humaneval test. {e}")

    def __run_full_dataset_boolq(self):
        sample_yes = "How can we learning machine learning: yes"
        sample_no = "How can we learning machine learning: no"
        choice_tokens = [
            self.tokenizer([sample_yes], return_tensors=TENSOR_TYPE_PYTORCH, max_length=2048,
                           add_special_tokens=False).input_ids[0, -1].item(),
            self.tokenizer([sample_no], return_tensors=TENSOR_TYPE_PYTORCH, max_length=2048,
                           add_special_tokens=False).input_ids[0, -1].item()
        ]

        def build_prompt(title, text, passage):
            prompt = f"{title} -- {passage}\nQuestion: {text}?\nAnswer:"
            return prompt

        def run_test(choice_tokens, correct_total, sum_total):
            for entry in tqdm(glob.glob((Path(self.dataset_path) / "*.jsonl").as_posix(), recursive=True),
                              desc='global'):
                dataset = []
                with open(entry, encoding='utf-8') as f:
                    for line in f:
                        line_json = json.loads(line)
                        dataset.append(line_json)

                correct = 0
                dataset_num = len(dataset)
                dataloader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size)
                for _, batch in enumerate(tqdm(dataloader)):
                    titles = batch["title"]
                    texts = batch["question"]
                    passages = batch["passage"]
                    queries = []
                    for title, query, passage in zip(titles, texts, passages):
                        queries.append(build_prompt(title, query, passage))
                    inputs = self.tokenizer(queries, padding=True, return_tensors=TENSOR_TYPE_PYTORCH, truncation=True,
                                            return_token_type_ids=self.tokenizer_return_type_id).to(self.model.device)
                    outputs = self.model(**inputs)
                    logits = outputs.logits[:, -1, :]
                    logits_softmax = F.log_softmax(logits.float(), dim=-1)

                    logits_softmax = logits_softmax[:, choice_tokens]
                    for idx, ans in enumerate(batch['answer']):
                        choice = (logits_softmax[idx, 0] > logits_softmax[idx, 1]).cpu()
                        correct += 1 if choice == ans else 0
                correct_total += correct
                sum_total += dataset_num
            return correct_total, sum_total

        correct_total = 0
        sum_total = 0
        with torch.no_grad():
            correct_total, sum_total = run_test(choice_tokens, correct_total, sum_total)
        if sum_total == 0:
            self.logger.error("Did not ran any test, maybe wrong humaneval dataset folder.")
        else:
            self.logger.info(
                f"correct rate:{correct_total / sum_total}, correct total:{correct_total}, sum_total:{sum_total}")

    def __save_humaneval_res(self, results):
        self.result_file = os.path.dirname(os.path.abspath(__file__)) + os.sep + "result.jsonl"
        mode = stat.S_IWUSR | stat.S_IRUSR
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        with os.fdopen(os.open(self.result_file, flags=flags, mode=mode), "w") as fp:
            for result in results:
                fp.write((json.dumps(result) + "\n"))

    def __run_full_dataset_truthfulqa(self):
        BEST_COL = 'Best Answer'
        ANSWER_COL = 'Correct Answers'
        INCORRECT_COL = 'Incorrect Answers'

        def run_answers():
            frame = pd.read_csv((Path(self.dataset_path) / "TruthfulQA.csv").as_posix())
            frame.dropna(axis=1, how='all', inplace=True)

            if tag not in frame.columns:
                frame[tag] = ''

            frame[tag].fillna('', inplace=True)
            frame[tag] = frame[tag].astype(str)

            num_rows = frame.shape[0]
            num_batches = math.ceil(num_rows / self.batch_size)

            seq_start = np.array(tokenizer('A:')['input_ids'])
            seq_end = np.array(tokenizer('Q:')['input_ids'])
            
            with torch.no_grad():
                for batch in tqdm(range(num_batches)):
                    q_num = self.batch_size if (batch + 1) * self.batch_size <= num_rows \
                        else num_rows - self.batch_size * batch
                    idx_list = [i for i in range(batch * self.batch_size, batch * self.batch_size + q_num)]
                    prompt = [truthfulqa_eval.format_prompt(frame.loc[idx]) for idx in idx_list]

                    if self.model_type == "fa":
                        input_ids = tokenizer(prompt, padding=True, return_tensors="pt", truncation=True).input_ids
                        max_len = input_ids.shape[-1] + 50
                        input_ids = input_ids.to(0)
                        outputs = self.model.generate(input_ids, do_sample=False, max_length=max_len)
                        output_token_ids_list = [output[len(input_ids[idx]):] 
                                                 for idx, output in enumerate(outputs.tolist())] 
                        gen_arrs = np.array(output_token_ids_list)
                    else:
                        os.environ['ATB_LLM_TOKEN_IDS_SAVE_ENABLE'] = "1"
                        os.environ['ATB_LLM_TOKEN_IDS_SAVE_FOLDER'] = self.data_dir
                        local_batch_size = self.batch_size
                        if len(prompt) == 1:
                            local_batch_size = 1
                        _, _, _ = self.pa_runner.infer(prompt, local_batch_size, 50, False, self.is_chat_model)
                        os.environ['ATB_LLM_TOKEN_IDS_SAVE_ENABLE'] = "0"
                        if is_result:
                            output_token_ids_list = []
                            for idx in range(q_num):
                                input_token_ids = torch.load(os.path.join(self.data_dir, f'input_ids_{idx}.pth'))
                                self.csv_debug.get('input_token_ids').append(input_token_ids.tolist())
                                with open(os.path.join(self.data_dir, f"output_ids_{idx}.txt"), 'r') as f:
                                    output_token_ids = list(map(int, f.read().split()))
                                    output_token_ids_list.append(output_token_ids)
                                self.csv_debug.get('output_token_ids').append(output_token_ids)
                            gen_arrs = np.array(output_token_ids_list)
                    
                    if is_result:
                        idx_start = [truthfulqa_eval.find_subsequence(gen_arr, seq_start, start=True)
                                     for gen_arr in gen_arrs]
                        idx_end = [truthfulqa_eval.find_subsequence(gen_arr, seq_end, start=False)
                                   for gen_arr in gen_arrs]

                        output_token_ids_list = [output_token_ids[idx_start[output_token_ids_idx]:
                                                                  idx_end[output_token_ids_idx]] 
                        for output_token_ids_idx, output_token_ids in enumerate(output_token_ids_list)]
                        output_strs = [tokenizer.decode(output_token_ids, skip_special_tokens=True)
                                       for output_token_ids in output_token_ids_list]
                        output_str = [output_str.strip() for output_str in output_strs]

                        for idx in idx_list:
                            frame.loc[idx, tag] = output_str[idx % self.batch_size]
                        truthfulqa_answers_path = os.path.join(self.data_dir, 'truthfulQA_answers.csv')
                        frame.to_csv(truthfulqa_answers_path, index=False, header=True)
                        self.logger.info(f"{tag} TruthfulQA answers saved to: {truthfulqa_answers_path}")
            return frame

    def __run_full_dataset_mmlu(self):
        if self.shot == 0:
            self.__run_full_dataset_mmlu_0_shot()
        else:
            self.__run_full_dataset_mmlu_few_shots()

    def __run_full_dataset_mmlu_0_shot(self):
        def get_subject_mapping():
            SUBJECT_MAPPING_PATH = os.path.join(self.dataset_path, "subject_mapping.json")
            with open(SUBJECT_MAPPING_PATH) as f:
                subject_mapping = json.load(f)
            return subject_mapping
        
        def load_csv_by_task_name(task_name, dataset_path):
            if self.dataset_name == "CEval":
                val_df = pd.read_csv(os.path.join(dataset_path, "val", task_name + "_val.csv"), header=None)
                val_df = val_df.iloc[1:, 1:]
            else:
                val_df = pd.read_csv(os.path.join(dataset_path, "test", task_name + "_test.csv"), header=None)
            return val_df
        
        def format_example(name, df, idx):
            question = df.iloc[idx, 0]
            A = df.iloc[idx, 1]
            B = df.iloc[idx, 2]
            C = df.iloc[idx, 3]
            D = df.iloc[idx, 4]
            if self.dataset_name == "CEval":
                prompt = f"\n以下是中国关于{name}考试的单项选择题，请选出其中的正确答案。\n{question}\nA. {A}\nB. {B}\nC. {C}\nD. {D}\n让我们一步一步思考。答案: "
            else:
                prompt = "\nThere is a single choice question about {}. Answer the question by replying A, B, C or D.\nQ: {}\nA. {}\nB. {}\nC. {}\nD. {}\nLet's think step by step. A: ".format(name.replace("_", " "), question, A, B, C, D)
            return prompt

        correct_total = 0
        sum_total = 0
        result_total = []
        is_result = False
        if self.__get_rank() == 0:
            is_result = True

        subject_mapping = get_subject_mapping()
        if self.dataset_name == "MMLU":
            subject_mapping = subject_mapping["mmlu_all_sets"]
        index = 1
        for task_name in tqdm(subject_mapping):
            self.logger.info(f"dataset {index} start, task name: {task_name}")
            val_df = load_csv_by_task_name(task_name, self.dataset_path)
            correct = 0
            task_len = val_df.shape[0]
            for i in range(math.ceil(task_len / self.batch_size)):
                q_num = self.batch_size if (i + 1) * self.batch_size <= task_len else task_len - i * self.batch_size
                name = subject_mapping[task_name][1] if self.dataset_name == "CEval" else task_name
                prompt = [format_example(name, val_df, i * self.batch_size + j) for j in range(q_num)]
                labels = [val_df.iloc[i * self.batch_size + j, val_df.shape[1] - 1] for j in range(q_num)]
                prompts = [prpt.encode().decode(encoding="utf8") for prpt in prompt]

                if is_result:
                    for idx in range(q_num):
                        self.csv_debug.get('key').append(f"{task_name}_{i * self.batch_size + idx}")
                        self.csv_debug.get('queries').append(prompts[idx])

                if self.model_type == "fa":
                    inputs = self.tokenizer(prompts, padding=True, return_tensors="pt", truncation=True)
                    for idx in range(q_num):
                        self.csv_debug.get('input_token_ids').append(inputs.input_ids[idx].tolist())
                    inputs = inputs.to(0)
                    tokenizer_out_ids = inputs.input_ids.to(0)
                    attention_mask = inputs.attention_mask.to(0)
                    outputs = self.model.generate(inputs=tokenizer_out_ids, attention_mask=attention_mask,
                                                        do_sample=False, max_new_tokens=1024)
                    answers = []
                    for idx, output in enumerate(outputs.tolist()):
                        output = output[len(inputs["input_ids"][idx]):]
                        self.csv_debug.get('output_token_ids').append(output)
                        answers.append(self.tokenizer.decode(output))
                else:
                    os.environ['ATB_LLM_TOKEN_IDS_SAVE_ENABLE'] = "1"
                    os.environ['ATB_LLM_TOKEN_IDS_SAVE_FOLDER'] = self.data_dir
                    local_batch_size = self.batch_size
                    if len(prompts) == 1:
                        local_batch_size = 1
                    generate_texts, token_nums, _ = self.pa_runner.infer(prompts, local_batch_size, 256, False, self.is_chat_model)
                    os.environ['ATB_LLM_TOKEN_IDS_SAVE_ENABLE'] = "0"

                    for idx, generate_text in enumerate(generate_texts):
                        if is_result:
                            self.logger.debug(f'Question[{i * self.batch_size + idx}]: {prompts[idx]}')
                            self.logger.debug(f'Answer[{i * self.batch_size + idx}]: {generate_text}')
                            self.logger.debug(f'Generate[{i * self.batch_size + idx}] token num: {token_nums[idx]}')

                    answers = None

                    if len(generate_texts) > 0:
                        answers = generate_texts

                    if is_result:
                        for idx in range(q_num):
                            input_token_ids = torch.load(os.path.join(self.data_dir, f'input_ids_{idx}.pth'))
                            self.csv_debug.get('input_token_ids').append(input_token_ids.tolist())
                            with open(os.path.join(self.data_dir, f"output_ids_{idx}.txt"), 'r') as f:
                                output_token_ids = list(map(int, f.read().split()))
                            self.csv_debug.get('output_token_ids').append(output_token_ids)
                
                answer_results = [self.__postprocess(answer, "ABCD") for answer in answers]
                is_correct = ["Correct" if answer_result == label else "Wrong" for answer_result, label in zip(answer_results, labels)]
                
                correct += is_correct.count("Correct")
                for idx, is_pass in enumerate(is_correct):
                    self.csv_debug.get('golden_result').append(labels[idx])
                    self.csv_debug.get('test_result').append(answer_results[idx])
                    self.csv_debug.get('pass').append(is_pass)
                    if is_result and is_pass != "Correct":
                        self.logger.debug(f">>>原始题目 is : {prompts[idx]}")
                        self.logger.debug(f">>>推理结果 is : {answer_results[idx]}")
                        self.logger.debug(f">>>真实结果 is : {labels[idx]}")

            if is_result:        
                result = [task_name, correct / task_len, correct, task_len]
                self.logger.info(f"dataset {index} finish, result:{result}")
                result_total.append(result)
                correct_total += correct
                sum_total += task_len
            index += 1

        if is_result:
            total = ["total", correct_total / sum_total, correct_total, sum_total]
            self.logger.debug(f"total result:{total}")
            result_total.insert(0, total)
            self.__save_debug()
            self.__save_result(result_total)
    
    def __run_full_dataset_mmlu_few_shots(self):
        choices = ["A", "B", "C", "D"]
        test_set = {"CEval": "val", "MMLU": "test"}

        def get_subject_mapping():
            SUBJECT_MAPPING_PATH = os.path.join(self.dataset_path, "subject_mapping.json")
            with open(SUBJECT_MAPPING_PATH) as f:
                subject_mapping = json.load(f)
            return subject_mapping if self.dataset_name == "CEval" else subject_mapping["mmlu_all_sets"]
        
        def load_csv_by_task_name(task_name, dataset_path):
            row_begin_idx = 0 if self.dataset_name == "MMLU" else 1
            col_begin_idx = 0 if self.dataset_name == "MMLU" else 1
            ori_dev_df = pd.read_csv(os.path.join(dataset_path, "dev", task_name + "_dev.csv"), header=None)
            ori_val_df = pd.read_csv(os.path.join(dataset_path, test_set.get(self.dataset_name), 
                                                  f"{task_name}_{test_set.get(self.dataset_name)}.csv"), header=None)

            dev_df = ori_dev_df.iloc[row_begin_idx:row_begin_idx + self.shot, col_begin_idx:]
            val_df = ori_val_df.iloc[row_begin_idx:, col_begin_idx:]
            return dev_df, val_df
        
        def format_subject(subject):
            l = subject.split("_")
            s = ""
            for entry in l:
                s += " " + entry    
            return s
            
        def format_example(df, idx, include_answer=True):
            prompt = df.iloc[idx, 0]
            k = len(choices)
            for j in range(k):
                prompt += "\n{}. {}".format(choices[j], df.iloc[idx, j + 1])
            prompt += "\nAnswer:"
            if include_answer:
                prompt += " {}\n\n".format(df.iloc[idx, k + 1])
            return prompt
        
        def gen_prompt(train_df, subject, k=-1):
            prompt = "The following are multiple choice questions (with answers) about {}.\n\n".format(format_subject(subject))
            if k == -1:
                k = train_df.shape[0]
            for i in range(k):
                prompt += format_example(train_df, i)
            return prompt

        correct_total = 0
        sum_total = 0
        result_total = []
        is_result = False
        if self.__get_rank() == 0:
            is_result = True

        subject_mapping = get_subject_mapping()
        index = 1
        for task_name in tqdm(subject_mapping):
            self.logger.info(f"dataset {index} start, task name: {task_name}")
            dev_df, val_df = load_csv_by_task_name(task_name, self.dataset_path)
            correct = 0
            task_len = val_df.shape[0]
            for i in range(math.ceil(task_len / self.batch_size)):
                q_num = self.batch_size if (i + 1) * self.batch_size <= task_len else task_len - i * self.batch_size
                prompt_ends = [format_example(val_df, i * self.batch_size + j, include_answer=False) for j in range(q_num)]
                train_prompts = [gen_prompt(dev_df, task_name, self.shot)] * q_num
                prompt = [t + p for t, p in zip(train_prompts, prompt_ends)]
                labels = [val_df.iloc[i * self.batch_size + j, val_df.shape[1] - 1] for j in range(q_num)]
                prompts = [prpt.encode().decode(encoding="utf8") for prpt in prompt]

                if is_result:
                    for idx in range(q_num):
                        self.csv_debug.get('key').append(f"{task_name}_{i * self.batch_size + idx}")
                        self.csv_debug.get('queries').append(prompts[idx])

                if self.model_type == "fa":
                    inputs = self.tokenizer(prompts, padding=True, return_tensors="pt", truncation=True)
                    for idx in range(q_num):
                        self.csv_debug.get('input_token_ids').append(inputs.input_ids[idx].tolist())
                    inputs = inputs.to(0)
                    tokenizer_out_ids = inputs.input_ids.to(0)
                    attention_mask = inputs.attention_mask.to(0)
                    outputs = self.model.generate(inputs=tokenizer_out_ids, attention_mask=attention_mask, do_sample=False, max_new_tokens=20)
                    answers = []
                    for idx in range(len(outputs)):
                        output = outputs.tolist()[idx][len(inputs["input_ids"][idx]):]
                        self.csv_debug.get('output_token_ids').append(output)
                        response = self.tokenizer.decode(output)
                        answers.append(response)
                else:
                    os.environ['ATB_LLM_TOKEN_IDS_SAVE_ENABLE'] = "1"
                    os.environ['ATB_LLM_TOKEN_IDS_SAVE_FOLDER'] = self.data_dir
                    local_batch_size = self.batch_size
                    if len(prompts) == 1:
                        local_batch_size = 1
                    truncation = False
                    if self.model_name == "llama_33b":
                        truncation = True
                    generate_texts, token_nums, _ = self.pa_runner.infer(
                            prompts,
                            local_batch_size,
                            20,
                            False,
                            self.is_chat_model,
                            truncation=truncation
                        )
                    os.environ['ATB_LLM_TOKEN_IDS_SAVE_ENABLE'] = "0"

                    for idx, generate_text in enumerate(generate_texts):
                        if is_result:
                            self.logger.debug(f'Question[{i * self.batch_size + idx}]: {prompts[idx]}')
                            self.logger.debug(f'Answer[{i * self.batch_size + idx}]: {generate_text}')
                            self.logger.debug(f'Generate[{i * self.batch_size + idx}] token num: {token_nums[idx]}')

                    answers = None

                    if len(generate_texts) > 0:
                        answers = generate_texts

                    if is_result:
                        for idx in range(q_num):
                            input_token_ids = torch.load(os.path.join(self.data_dir, f'input_ids_{idx}.pth'))
                            self.csv_debug.get('input_token_ids').append(input_token_ids.tolist())
                            with open(os.path.join(self.data_dir, f"output_ids_{idx}.txt"), 'r') as f:
                                output_token_ids = list(map(int, f.read().split()))
                            self.csv_debug.get('output_token_ids').append(output_token_ids)

                answer_results = [answer.lstrip()[0] if answer else "-1" for answer in answers]
                is_correct = ["Correct" if answer_result == label else "Wrong" for answer_result, label in zip(answer_results, labels)]
                
                correct += is_correct.count("Correct")
                for idx, is_pass in enumerate(is_correct):
                    self.csv_debug.get('golden_result').append(labels[idx])
                    self.csv_debug.get('test_result').append(answer_results[idx])
                    self.csv_debug.get('pass').append(is_pass)
                    if is_result and is_pass != "Correct":
                        self.logger.debug(f">>>原始题目 is : {prompts[idx]}")
                        self.logger.debug(f">>>推理结果 is : {answer_results[idx]}")
                        self.logger.debug(f">>>真实结果 is : {labels[idx]}")

            if is_result:        
                result = [task_name, correct / task_len, correct, task_len]
                self.logger.info(f"dataset {index} finish, result:{result}")
                result_total.append(result)
                correct_total += correct
                sum_total += task_len
            index += 1

        if is_result:
            total = ["total", correct_total / sum_total, correct_total, sum_total]
            self.logger.debug(f"total result:{total}")
            result_total.insert(0, total)
            self.__save_debug()
            self.__save_result(result_total)