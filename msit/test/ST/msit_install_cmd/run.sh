#这是一组环境变量设置命令，用于设置华为Ascend AI芯片的日志级别和输出方式。
export ASCEND_GLOBAL_LOG_LEVEL=3
export ASCEND_SLOG_PRINT_TO_STDOUT=0
export SLOG_PRINT_TO_STDOUT=0
declare -i ret_ok=0
declare -i ret_failed=1
run_ok=$ret_ok

PROJECT_PATH=$(echo $PROJECT_PATH)  # 工程路径

CASE_NAME=msit_install_cmd   # 用例名称
bash $PROJECT_PATH/msit_update/run.sh  # 检测是否需要更新msit

source $PROJECT_PATH/resource/msit_convert/mindie/set_env.sh


check_ret(){
    if [ $? -eq 0 ]
    then
        echo ${CASE_NAME}[$@], success
    else
        echo ${CASE_NAME}[$@], failed
        run_ok=$ret_failed    
    fi
}

# 添加执行权限
chmod u+x ${PROJECT_PATH}/resource/msit_code/msit/msit/install.sh
check_ret +x

# 卸载msit
bash ${PROJECT_PATH}/resource/msit_code/msit/msit/install.sh --uninstall -y
check_ret uninstall

# 安装msit
pip install ${PROJECT_PATH}/resource/msit_code/msit/msit/msit
check_ret install by pip

mkdir -p ${PROJECT_PATH}/resource/msit_install/download

# 下载
msit download all -d ${PROJECT_PATH}/resource/msit_install/download
check_ret download all

# 重装msit
msit install llm -f ${PROJECT_PATH}/resource/msit_install/download
check_ret install llm

msit install compare -f ${PROJECT_PATH}/resource/msit_install/download
check_ret install compare

msit install analyze -f ${PROJECT_PATH}/resource/msit_install/download
check_ret install analyze

msit install benchmark -f ${PROJECT_PATH}/resource/msit_install/download
check_ret install benchmark

msit install convert -f ${PROJECT_PATH}/resource/msit_install/download
check_ret install convert

msit install surgeon -f ${PROJECT_PATH}/resource/msit_install/download
check_ret install surgeon

msit install profile -f ${PROJECT_PATH}/resource/msit_install/download
check_ret install profile

msit install all -f ${PROJECT_PATH}/resource/msit_install/download
check_ret install all

msit build-extra benchmark -f ${PROJECT_PATH}/resource/msit_install/download
check_ret build-extra benchmark

msit check all
check_ret check all

exit $run_ok

