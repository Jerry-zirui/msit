# 使用配置文件进行一键量化
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export TASK_QUEUE_ENABLE=2
export CPU_AFFINITY_CONF=1
export TOKENIZERS_PARALLELISM=false
export ALGO=0

torchrun --nproc_per_node=${NPROC_PER_NODE:-8} \
    -m msmodelslim.cli multimodal_quant \
    --model_type HunyuanVideo \
    --model_path /path/to/hunyuan_video_pipeline \
    --save_path /path/to/quantized_model \
    --device npu \
    --trust_remote_code True \
    --config_path hunyuanvideo_w8a8_dynamic.yaml \