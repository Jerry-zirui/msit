import json
import os

import pandas as pd


class FileReader:
    def __init__(self, file_path):
        self.file = None
        self.batch = None
        self.json = None
        self.path = file_path
        self.path_parse()

    def path_parse(self):
        if os.path.isdir(os.path.join(self.path, "ASCEND_PROFILER_OUTPUT")):
            self.path = os.path.join(self.path, "ASCEND_PROFILER_OUTPUT")
        elif os.path.isdir(os.path.join(self.path, "mindstudio_profiler_output")):
            self.path = os.path.join(self.path, "mindstudio_profiler_output")
        else:
            print("输入目录错误")
        for filename in os.listdir(self.path):
            if filename.startswith("op_summary"):
                self.file = pd.read_csv(os.path.join(self.path, filename))
        for filename in os.listdir(self.path):
            if filename.startswith("kernel_details"):
                self.file = pd.read_csv(os.path.join(self.path, filename))
        for filename in os.listdir(self.path):
            if filename.startswith("msprof_tx") and filename.endswith("csv"):
                self.batch = pd.read_csv(os.path.join(self.path, filename))

        json_files = [
            f for f in os.listdir(self.path)
            if os.path.isfile(os.path.join(self.path, f)) and f.endswith('.json')]

        if json_files:
            json_path = max(
                [os.path.join(self.path, f) for f in json_files],
                key=lambda x: os.path.getsize(x))
            self.json = json_path
