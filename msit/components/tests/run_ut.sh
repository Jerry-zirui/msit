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

# step1  当前脚本优先完成全量UT测试
# step2  识别modify_files.txt 进行增量代码UT执行
CUR_DIR=$(dirname $(readlink -f $0))
COMPONENTS_DIR=${CUR_DIR}/..
TOP_DIR=${COMPONENTS_DIR}/..


install_pytest() {
    if ! pip show pytest &> /dev/null; then
        echo "pytest not found, trying to install..."
        pip install pytest
    fi

    if ! pip show pytest-cov &> /dev/null; then
        echo "pytest-cov not found, trying to install..."
        pip install pytest-cov
    fi
}

run_graph_ut() {
    GRAPH_DIR=${COMPONENTS_DIR}/graph
    export PYTHONPATH=${GRAPH_DIR}:${PYTHONPATH}
    python -m pytest ${CUR_DIR}/graph_ut --cov-config ${CUR_DIR}/.coveragerc \
    --cov=${GRAPH_DIR}/msit_graph --cov-branch \
    --cov-report=html:${CUR_DIR}/graph_ut/htmlcov --cov-report=xml:${CUR_DIR}/graph_ut/xmlcov
}

run_llm_ut() {
    echo "wait coding"
}


# test profile

main() {
    install_pytest
    export PYTHONPATH=${TOP_DIR}:${PYTHONPATH}
    run_graph_ut
}

main