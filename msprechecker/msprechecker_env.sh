#!/bin/bash
# --------------------------------------------------
# 环境变量管理脚本 (直接 source 执行)
# 使用方式:
#   source msprechecker_env.sh    # 应用预期配置
#   source msprechecker_env.sh 0  # 还原为原始状态
# --------------------------------------------------

if [ "$1" = "0" ]; then
    export CPU_AFFINITY_CONF="缺失"
    export NPU_MEMORY_FRACTION="缺失"
    export TASK_QUEUE_ENABLE="缺失"
    export HCCL_OP_EXPANSION_MODE="缺失"
    export HCCL_DETERMINISTIC="缺失"
    export HCCL_RDMA_PCIE_DIRECT_POST_NOSTRICT="缺失"
    export MINDIE_LOG_LEVEL="缺失"
    export ASCEND_GLOBAL_LOG_LEVEL="缺失"
    export ATB_WORKSPACE_MEM_ALLOC_ALG_TYPE="缺失"
    export ATB_WORKSPACE_MEM_ALLOC_GLOBAL="缺失"
    export PYTORCH_NPU_ALLOC_CONF="缺失"
else
    export CPU_AFFINITY_CONF="2"  # CPU 细粒度绑核
    export NPU_MEMORY_FRACTION="0.97"  # NPU内存占用比例，建议逐渐调高，但是太高会引起OOM
    export TASK_QUEUE_ENABLE="2"  # 配置task_queue 算子下发队列优化登记，可能导致运行中NPU内存峰值上升
    export HCCL_OP_EXPANSION_MODE="AIV"  # 配置通信算法的编排展开位置，代表通信算法的编排展开位置在 Device侧的 AI Vector Core 计算单元（MindIE 2.0.T3 和 MindIE 2.0.T3.1 使能 AIV 会有崩溃风险，请不要设置它）
    export HCCL_DETERMINISTIC="False"  # 关闭确定性计算，只有在调试的时候才会需要打开
    export HCCL_RDMA_PCIE_DIRECT_POST_NOSTRICT="True"  # host bound 时性能有提升 (某些局点该环境变量和内核版本升级可以二选一)
    export MINDIE_LOG_LEVEL="ERROR"  # 大量的日志打印是十分耗时的行为，且在正常的服务过程中，不需要这些日志
    export ASCEND_GLOBAL_LOG_LEVEL="3"  # 大量的日志打印是十分耗时的行为，且在正常的服务过程中，不需要这些日志
    export ATB_WORKSPACE_MEM_ALLOC_ALG_TYPE="2"  # wordkpace 内存分配算法选择，可通过选择不同的算法测试workspace分配情况
    export ATB_WORKSPACE_MEM_ALLOC_GLOBAL="1"  # 使用全局中间tensor 内存分配算法，会对中间tensor内存进行大小计算与分配
    export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"  # 使能内存池扩展段功能，既虚拟内存特性；设置为True,可以优化内存碎片对内存的占用
fi
