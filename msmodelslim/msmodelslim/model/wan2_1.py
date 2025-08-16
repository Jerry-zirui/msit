# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import os
from easydict import EasyDict
from pathlib import Path
from dataclasses import dataclass
from tqdm import tqdm
from msmodelslim.app.base.const import DeviceType
from msmodelslim.tools.logger import logger
from msmodelslim.model.default_multimodal_sd import MultimodalModelAdapter
from msmodelslim.model.factory import ModelFactory
from msmodelslim.infra.multimodal_sd_dataset_loader import get_rank
from typing import Optional, Dict, Any
import argparse
import random
import sys
import torch

EXAMPLE_PROMPT = {
    "t2v-1.3B": {
        "prompt": "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted "
                  "stage.",
    },
    "t2v-14B": {
        "prompt": "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted "
                  "stage.",
    },
    "t2i-14B": {
        "prompt": "一个朴素端庄的美人",
    },
    "i2v-14B": {
        "prompt":
            "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. The fluffy-furred "
            "feline gazes directly at the camera with a relaxed expression. Blurred beach scenery forms the "
            "background featuring crystal-clear waters, distant green hills, and a blue sky dotted with white clouds. "
            "The cat assumes a naturally relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up "
            "shot highlights the feline's intricate details and the refreshing atmosphere of the seaside.",
        "image":
            "examples/i2v_input.JPG",
    },
}


@ModelFactory.register("Wan2_1")
class Wan2_1Adapter(MultimodalModelAdapter):
    def __init__(self,
                 model_type: str,
                 ori_path: Path,
                 device: DeviceType = DeviceType.NPU,
                 trust_remote_code: bool = False,
                 **kwargs):
        super().__init__(model_type, ori_path, device, trust_remote_code, **kwargs)

    def set_model_args(self, override_config_path: Optional[str] = None):
        # 覆盖默认参数配置
        self._set_model_args(override_config_path)

    def _set_model_args(self, override_config_path: Optional[str] = None):
        self.replace_model_args_with_yaml(override_config_path)

    def add_attentioncache_args(self, parser: argparse.ArgumentParser):
        group = parser.add_argument_group(title="Attention Cache args")

        group.add_argument("--use_attentioncache", action='store_true')
        group.add_argument("--attentioncache_ratio", type=float, default=1.2)
        group.add_argument("--attentioncache_interval", type=int, default=4)
        group.add_argument("--start_step", type=int, default=12)
        group.add_argument("--end_step", type=int, default=37)

        return parser

    def _validate_args(self, args):
        """Get default parameter configuration, integrating hyvideo config parameters"""
        try:
            import wan
            from wan.configs import WAN_CONFIGS, SIZE_CONFIGS, MAX_AREA_CONFIGS, SUPPORTED_SIZES
            from wan.utils.prompt_extend import DashScopePromptExpander, QwenPromptExpander
            from wan.utils.utils import cache_video, cache_image, str2bool
            from wan.distributed.parallel_mgr import ParallelConfig, init_parallel_env, finalize_parallel_env
            from wan.distributed.tp_applicator import TensorParallelApplicator
        except ImportError as e:
            # Concise import error message
            raise ImportError(
                "Failed to import required components from wan. "
            ) from e

        # Basic check
        assert args.ckpt_dir is not None, "Please specify the checkpoint directory."
        assert args.task in WAN_CONFIGS, f"Unsupport task: {args.task}"
        assert args.task in EXAMPLE_PROMPT, f"Unsupport task: {args.task}"

        # The default sampling steps are 40 for image-to-video tasks and 50 for text-to-video tasks.
        if args.sample_steps is None:
            args.sample_steps = 40 if "i2v" in args.task else 50

        if args.sample_shift is None:
            args.sample_shift = 5.0
            if "i2v" in args.task and args.size in ["832*480", "480*832"]:
                args.sample_shift = 3.0

        # The default number of frames are 1 for text-to-image tasks and 81 for other tasks.
        if args.frame_num is None:
            args.frame_num = 1 if "t2i" in args.task else 81

        # T2I frame_num check
        if "t2i" in args.task:
            assert args.frame_num == 1, f"Unsupport frame_num {args.frame_num} for task {args.task}"

        args.base_seed = args.base_seed if args.base_seed >= 0 else random.randint(
            0, sys.maxsize)
        # Size check
        assert args.size in SUPPORTED_SIZES[args.task], \
            f"Unsupport size {args.size} for task {args.task}," \
            f" supported sizes are: {', '.join(SUPPORTED_SIZES[args.task])} "

    def _get_default_model_args(self) -> Dict[str, Any]:
        """Get default parameter configuration, integrating hyvideo config parameters"""
        try:
            import wan
            from wan.configs import WAN_CONFIGS, SIZE_CONFIGS, MAX_AREA_CONFIGS, SUPPORTED_SIZES
            from wan.utils.prompt_extend import DashScopePromptExpander, QwenPromptExpander
            from wan.utils.utils import cache_video, cache_image, str2bool
            from wan.distributed.parallel_mgr import ParallelConfig, init_parallel_env, finalize_parallel_env
            from wan.distributed.tp_applicator import TensorParallelApplicator
        except ImportError as e:
            # Concise import error message
            raise ImportError(
                "Failed to import required components from wan. "
            ) from e

        try:
            # Create argument parser and add all necessary configurations
            parser = argparse.ArgumentParser(
                description="Generate a image or video from a text prompt or image using Wan"
            )
            parser.add_argument(
                "--task",
                type=str,
                default="t2v-14B",
                choices=list(WAN_CONFIGS.keys()),
                help="The task to run.")
            parser.add_argument(
                "--size",
                type=str,
                default="1280*720",
                choices=list(SIZE_CONFIGS.keys()),
                help="The area (width*height) of the generated video. For the I2V task, the aspect ratio of the output video will follow that of the input image."
            )
            parser.add_argument(
                "--frame_num",
                type=int,
                default=None,
                help="How many frames to sample from a image or video. The number should be 4n+1"
            )
            parser.add_argument(
                "--ckpt_dir",
                type=str,
                default=None,
                help="The path to the checkpoint directory.")
            parser.add_argument(
                "--offload_model",
                type=str2bool,
                default=None,
                help="Whether to offload the model to CPU after each model forward, reducing GPU memory usage."
            )
            parser.add_argument(
                "--cfg_size",
                type=int,
                default=1,
                help="The size of the cfg parallelism in DiT.")
            parser.add_argument(
                "--ulysses_size",
                type=int,
                default=1,
                help="The size of the ulysses parallelism in DiT.")
            parser.add_argument(
                "--ring_size",
                type=int,
                default=1,
                help="The size of the ring attention parallelism in DiT.")
            parser.add_argument(
                "--tp_size",
                type=int,
                default=1,
                help="The size of the tensor parallelism in DiT.")
            parser.add_argument(
                "--vae_parallel",
                action="store_true",
                default=False,
                help="Whether to use parallel for vae.")
            parser.add_argument(
                "--t5_fsdp",
                action="store_true",
                default=False,
                help="Whether to use FSDP for T5.")
            parser.add_argument(
                "--t5_cpu",
                action="store_true",
                default=False,
                help="Whether to place T5 model on CPU.")
            parser.add_argument(
                "--dit_fsdp",
                action="store_true",
                default=False,
                help="Whether to use FSDP for DiT.")
            parser.add_argument(
                "--save_file",
                type=str,
                default=None,
                help="The file to save the generated image or video to.")
            parser.add_argument(
                "--prompt",
                type=str,
                default=None,
                help="The prompt to generate the image or video from.")
            parser.add_argument(
                "--use_prompt_extend",
                action="store_true",
                default=False,
                help="Whether to use prompt extend.")
            parser.add_argument(
                "--prompt_extend_method",
                type=str,
                default="local_qwen",
                choices=["dashscope", "local_qwen"],
                help="The prompt extend method to use.")
            parser.add_argument(
                "--prompt_extend_model",
                type=str,
                default=None,
                help="The prompt extend model to use.")
            parser.add_argument(
                "--prompt_extend_target_lang",
                type=str,
                default="zh",
                choices=["zh", "en"],
                help="The target language of prompt extend.")
            parser.add_argument(
                "--base_seed",
                type=int,
                default=-1,
                help="The seed to use for generating the image or video.")
            parser.add_argument(
                "--image",
                type=str,
                default=None,
                help="The image to generate the video from.")
            parser.add_argument(
                "--sample_solver",
                type=str,
                default='unipc',
                choices=['unipc', 'dpm++'],
                help="The solver used to sample.")
            parser.add_argument(
                "--sample_steps", type=int, default=None, help="The sampling steps.")
            parser.add_argument(
                "--sample_shift",
                type=float,
                default=None,
                help="Sampling shift factor for flow matching schedulers.")
            parser.add_argument(
                "--sample_guide_scale",
                type=float,
                default=5.0,
                help="Classifier free guidance scale.")
            parser = self.add_attentioncache_args(parser)
            args = parser.parse_args([])
            self.model_args = args

            # 这里获取不到over_path 需要考虑换地方实现
            self.set_model_args("")

            self._validate_args(self.model_args)

        except Exception as e:
            raise RuntimeError(
                "Error processing configuration parameters. "
                "May be due to wan config changes or incompatible parameters."
            ) from e

    def setup_cache(self):
        """设置Cache机制"""
        try:
            from mindiesd import CacheConfig, CacheAgent
        except ImportError as e:
            # Concise import error message
            raise ImportError(
                "Failed to import required components from mindiesd. "
            ) from e

        if self.model_args.use_attentioncache:
            config = CacheConfig(
                method="attention_cache",
                blocks_count=len(self.transformer.blocks),
                steps_count=self.model_args.sample_steps,
                step_start=self.model_args.start_step,
                step_interval=self.model_args.attentioncache_interval,
                step_end=self.model_args.end_step
            )
        else:
            config = CacheConfig(
                method="attention_cache",
                blocks_count=len(self.transformer.blocks),
                steps_count=self.model_args.sample_steps
            )
        cache = CacheAgent(config)
        if self.model_args.dit_fsdp:
            for block in self.transformer._fsdp_wrapped_module.blocks:
                block._fsdp_wrapped_module.cache = cache
                block._fsdp_wrapped_module.args = self.model_args
        else:
            for block in self.transformer.blocks:
                block.cache = cache
                block.args = self.model_args

    def load_pipeline(self):
        self._load_pipeline()
        self.setup_cache()

    def _init_logging(self, rank):
        # logging
        import logging
        if rank == 0:
            # set format
            logging.basicConfig(
                level=logging.INFO,
                format="[%(asctime)s] %(levelname)s: %(message)s",
                handlers=[logging.StreamHandler(stream=sys.stdout)])
        else:
            logging.basicConfig(level=logging.ERROR)

    def _load_pipeline(self):
        # 动态导入外部依赖
        try:
            import wan
            from wan.configs import WAN_CONFIGS, SIZE_CONFIGS, MAX_AREA_CONFIGS, SUPPORTED_SIZES
            from wan.utils.prompt_extend import DashScopePromptExpander, QwenPromptExpander
            from wan.utils.utils import cache_video, cache_image, str2bool
            from wan.distributed.parallel_mgr import ParallelConfig, init_parallel_env, finalize_parallel_env
            from wan.distributed.tp_applicator import TensorParallelApplicator
            import logging

            rank = int(os.getenv("RANK", 0))
            world_size = int(os.getenv("WORLD_SIZE", 1))
            local_rank = int(os.getenv("LOCAL_RANK", 0))
            device = local_rank
            self._init_logging(rank)

            args = self.model_args
            cfg = WAN_CONFIGS[args.task]
            if args.ulysses_size > 1:
                assert cfg.num_heads % args.ulysses_size == 0, f"`num_heads` must be divisible by `ulysses_size`."
            logging.info(f"Generation job args: {args}")
            logging.info(f"Generation model config: {cfg}")

            logging.info("Creating WanT2V pipeline.")
            self.wan_t2v = wan.WanT2V(
                config=cfg,
                checkpoint_dir=args.ckpt_dir,
                device_id=device,
                rank=rank,
                t5_fsdp=args.t5_fsdp,
                dit_fsdp=args.dit_fsdp,
                use_usp=(args.ulysses_size > 1 or args.ring_size > 1),
                t5_cpu=args.t5_cpu,
                use_vae_parallel=args.vae_parallel,
            )

            self.transformer = self.wan_t2v.model
            self.wan_t2v.model.to('npu')

        except ImportError as e:
            raise ImportError(f"Failed to import wan: {e}")

    def _get_transformer(self):
        return self.transformer

    def _get_calib_data(self, calib_config: dict):
        # 实现dump机制
        if not hasattr(self, '_calib_data') or self._calib_data is None:
            self._calib_data = self._dump_calib_data(calib_config)
        return self._calib_data

    def _dump_calib_data(self, calib_config: dict):
        """执行dump过程获取校准数据"""
        # # from example.multimodal_sd.utils import DumperManager
        # from msmodelslim.infra.multimodal_sd_dataset_loader import DumperManager
        # 
        # dump_data_dir = calib_config.get('dump_data_dir', './dump_data')
        # 
        # # 配置dump参数
        # capture_mode = calib_config.get('capture_mode', 'timestep')
        # dumper_manager = DumperManager(
        #     self.transformer, capture_mode=capture_mode)
        # 
        # # 执行推理获取激活值
        # self._run_calib_inference(calib_config)
        # 
        # # 返回dump的数据
        # dump_data_path = os.path.join(dump_data_dir, f'calib_data_rank_{get_rank()}.pth')
        # dumper_manager.save(dump_data_path)

        pass

    def _run_calib_inference(self, calib_config: dict):
        # """运行校准推理"""
        # # 根据配置运行推理，这里需要根据具体模型调整
        # prompts = calib_config.get('prompt', ['A cat walks on the grass, realistic style.'])
        # infer_steps = calib_config.get('steps', 50)
        # video_size = calib_config.get('video_size', [720, 1280])
        # video_length = calib_config.get('video_length', 129)
        # seed = calib_config.get('seed', 42)
        # neg_prompt = calib_config.get('neg_prompt', '')
        # cfg_scale = calib_config.get('cfg_scale', 7.5)
        # num_videos = calib_config.get('num_videos', 1)
        # flow_shift = calib_config.get('flow_shift', 0)
        # batch_size = calib_config.get('batch_size', 1)
        # embedded_cfg_scale = calib_config.get('embedded_cfg_scale', 7.5)
        # save_path = calib_config.get('save_path', './result')
        # 
        # # # 设置并行参数 这里没必要
        # # if self.cache_config:
        # #     self.pipeline.args.ulysses_degree = self.cache_config.ulysses_degree
        # #     self.pipeline.args.ring_degree = self.cache_config.ring_degree
        # #     self.pipeline.args.vae_parallel = self.cache_config.vae_parallel
        # 
        # # for prompt in prompts:
        # #     self.pipeline(
        # #         prompt=prompt,
        # #         num_inference_steps=steps,
        # #         # 其他必要参数
        # #     )
        # 
        # # Start sampling
        # for idx in tqdm(range(len(prompts)), desc='Dump calib data by float model inference'):
        #     if idx == 0:
        #         # warm
        #         outputs = self.sampler.predict(
        #             prompt=prompts[0],
        #             height=video_size[0],
        #             width=video_size[1],
        #             video_length=video_length,
        #             seed=seed,
        #             negative_prompt=neg_prompt,
        #             infer_steps=2,
        #             guidance_scale=cfg_scale,
        #             num_videos_per_prompt=num_videos,
        #             flow_shift=flow_shift,
        #             batch_size=batch_size,
        #             embedded_guidance_scale=embedded_cfg_scale
        #         )
        # 
        #     outputs = self.sampler.predict(
        #         prompt=prompts[idx],
        #         height=video_size[0],
        #         width=video_size[1],
        #         video_length=video_length,
        #         seed=seed,
        #         negative_prompt=neg_prompt,
        #         infer_steps=infer_steps,
        #         guidance_scale=cfg_scale,
        #         num_videos_per_prompt=num_videos,
        #         flow_shift=flow_shift,
        #         batch_size=batch_size,
        #         embedded_guidance_scale=embedded_cfg_scale
        #     )
        #     samples = outputs['samples']
        # 
        #     # Save samples
        #     if 'LOCAL_RANK' not in os.environ or int(os.environ['LOCAL_RANK']) == 0:
        #         from hyvideo.utils.file_utils import save_videos_grid
        # 
        #         for i, sample in enumerate(samples):
        #             sample = samples[i].unsqueeze(0)
        #             video_path = f"{save_path}/sample_{idx}.mp4"
        #             save_videos_grid(sample, video_path, fps=24)
        #             logger.info('Sample save to: %r', video_path)
        pass

    def _get_model_pedigree(self) -> str:
        pass

    def _load_model(self, device: DeviceType = DeviceType.NPU, trust_remote_code: bool = False):
        pass

    def _load_config(self):
        pass

    def _load_hook(self) -> None:
        pass

    def _persist_hook(self) -> None:
        pass

    def _load_tokenizer(self, trust_remote_code=False):
        pass
