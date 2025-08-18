# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import os
from easydict import EasyDict
from pathlib import Path
from dataclasses import dataclass
from tqdm import tqdm
from msmodelslim.app.base.const import DeviceType
from msmodelslim.utils.logging import logger
from msmodelslim.model.default_multimodal_sd import MultimodalModelAdapter
from msmodelslim.model.factory import ModelFactory
from msmodelslim.infra.multimodal_sd_dataset_loader import get_rank
from typing import Optional, Dict, Any
import argparse


@dataclass
class CacheConfig:
    """Cache配置数据类"""
    use_dit_cache: bool = False
    cache_start_steps: int = 0
    cache_interval: int = 1
    cache_end_steps: int = 19

    single_block_start: int = 0
    single_block_end: int = 15
    double_block_start: int = 0
    double_block_end: int = 15

    use_attention_cache: bool = False
    attention_start_step: int = 0
    attention_end_step: int = 19
    attention_interval: int = 1

    ulysses_degree: int = 1
    ring_degree: int = 1
    vae_parallel: bool = False


@ModelFactory.register("HunyuanVideo")
class HunyuanVideoAdapter(MultimodalModelAdapter):
    def _set_model_args(self, **kwargs) -> None:
        pass

    def _get_default_model_args(self, **kwargs) -> None:
        pass

    def __init__(self,
                 model_type: str,
                 ori_path: Path,
                 device: DeviceType = DeviceType.NPU,
                 trust_remote_code: bool = False,
                 **kwargs):
        super().__init__(model_type, ori_path, device, trust_remote_code, **kwargs)
        self.cache_config = None
        self.cache_agents = {}

        # 初始化默认参数
        self.args = self._get_default_args()

    def _get_default_args(self) -> Dict[str, Any]:
        """Get default parameter configuration, integrating hyvideo config parameters"""
        try:
            from hyvideo.config import (
                sanity_check_args, add_device_args, add_network_args,
                add_extra_models_args, add_denoise_schedule_args,
                add_inference_args, add_parallel_args, add_ditcache_args,
                add_attentioncache_args
            )
        except ImportError as e:
            # Concise import error message
            raise ImportError(
                "Failed to import required components from hyvideo.config. "
                "Check: 1) hyvideo is installed 2) compatible version 3) correct environment paths."
            ) from e

        try:
            # Create argument parser and add all necessary configurations
            parser = argparse.ArgumentParser(description="HunyuanVideo inference script")
            parser = add_device_args(parser)
            parser = add_network_args(parser)
            parser = add_extra_models_args(parser)
            parser = add_denoise_schedule_args(parser)
            parser = add_inference_args(parser)
            parser = add_parallel_args(parser)
            parser = add_ditcache_args(parser)
            parser = add_attentioncache_args(parser)

            # Parse and validate arguments
            args = parser.parse_args([])  # Pass empty list to avoid reading CLI arguments
            args = sanity_check_args(args)

            # Convert to dictionary and return
            return vars(args)

        except Exception as e:
            raise RuntimeError(
                "Error processing configuration parameters. "
                "May be due to hyvideo config changes or incompatible parameters."
            ) from e

    def setup_cache(self, cache_config: CacheConfig):
        """设置Cache机制"""
        self.cache_config = cache_config
        self._setup_dit_cache()
        self._setup_attention_cache()

    def _setup_dit_cache(self):
        """设置DIT Block Cache"""
        if not self.cache_config.use_dit_cache:
            return

        try:
            from mindiesd import CacheConfig, CacheAgent

            # Single Block Cache
            if hasattr(self.transformer, 'single_blocks'):
                config_single = CacheConfig(
                    method="dit_block_cache",
                    blocks_count=len(self.transformer.single_blocks),
                    steps_count=self.cache_config.cache_end_steps + 1,
                    step_start=self.cache_config.cache_start_steps,
                    step_interval=self.cache_config.cache_interval,
                    step_end=self.cache_config.cache_end_steps,
                    block_start=self.cache_config.single_block_start,
                    block_end=self.cache_config.single_block_end
                )
                cache_single = CacheAgent(config_single)
                self.transformer.cache_single = cache_single
                self.cache_agents['single'] = cache_single

            # Double Block Cache
            if hasattr(self.transformer, 'double_blocks'):
                config_double = CacheConfig(
                    method="dit_block_cache",
                    blocks_count=len(self.transformer.double_blocks),
                    steps_count=self.cache_config.cache_end_steps + 1,
                    step_start=self.cache_config.cache_start_steps,
                    step_interval=self.cache_config.cache_interval,
                    step_end=self.cache_config.cache_end_steps,
                    block_start=self.cache_config.double_block_start,
                    block_end=self.cache_config.double_block_end
                )
                cache_double = CacheAgent(config_double)
                self.transformer.cache_double = cache_double
                self.cache_agents['double'] = cache_double

        except ImportError as e:
            self.logger.warning(f"Failed to setup DIT cache: {e}")

    def _setup_attention_cache(self):
        """设置Attention Cache"""
        if not self.cache_config.use_attention_cache:
            return

        try:
            from mindiesd import CacheConfig, CacheAgent

            # 为所有transformer块设置attention cache
            if hasattr(self.transformer, 'double_blocks'):
                config_double = CacheConfig(
                    method="attention_cache",
                    blocks_count=len(self.transformer.double_blocks),
                    steps_count=self.cache_config.attention_end_step + 1,
                    step_start=self.cache_config.attention_start_step,
                    step_interval=self.cache_config.attention_interval,
                    step_end=self.cache_config.attention_end_step
                )
                cache_double = CacheAgent(config_double)
                for block in self.transformer.double_blocks:
                    block.cache = cache_double
                self.cache_agents['attention_double'] = cache_double

            if hasattr(self.transformer, 'single_blocks'):
                config_single = CacheConfig(
                    method="attention_cache",
                    blocks_count=len(self.transformer.single_blocks),
                    steps_count=self.cache_config.attention_end_step + 1,
                    step_start=self.cache_config.attention_start_step,
                    step_interval=self.cache_config.attention_interval,
                    step_end=self.cache_config.attention_end_step
                )
                cache_single = CacheAgent(config_single)
                for block in self.transformer.single_blocks:
                    block.cache = cache_single
                self.cache_agents['attention_single'] = cache_single

        except ImportError as e:
            self.logger.warning(f"Failed to setup attention cache: {e}")

    def _load_pipeline(self, calib_config: EasyDict):
        # 动态导入外部依赖
        try:
            from hyvideo.inference import HunyuanVideoSampler
            self.sampler = HunyuanVideoSampler.from_pretrained(
                self.ori_path, args=calib_config
            )
            self.pipeline = self.sampler.pipeline
            self.transformer = self.pipeline.transformer
        except ImportError as e:
            raise ImportError(f"Failed to import HunyuanVideo: {e}")

    def _get_transformer(self):
        return self.transformer

    def _get_calib_data(self, calib_config: dict):
        # 实现dump机制
        if not hasattr(self, '_calib_data') or self._calib_data is None:
            self._calib_data = self._dump_calib_data(calib_config)
        return self._calib_data

    def _dump_calib_data(self, calib_config: dict):
        """执行dump过程获取校准数据"""
        # from example.multimodal_sd.utils import DumperManager
        from msmodelslim.infra.multimodal_sd_dataset_loader import DumperManager

        dump_data_dir = calib_config.get('dump_data_dir', './dump_data')

        # 设置Cache（如果配置中指定）
        if 'cache_config' in calib_config:
            cache_config = CacheConfig(**calib_config['cache_config'])
            self.setup_cache(cache_config)

        # 配置dump参数
        capture_mode = calib_config.get('capture_mode', 'timestep')
        dumper_manager = DumperManager(
            self.transformer, capture_mode=capture_mode)

        # 执行推理获取激活值
        self._run_calib_inference(calib_config)

        # 返回dump的数据
        dump_data_path = os.path.join(dump_data_dir, f'calib_data_rank_{get_rank()}.pth')
        dumper_manager.save(dump_data_path)

    def _run_calib_inference(self, calib_config: dict):
        """运行校准推理"""
        # 根据配置运行推理，这里需要根据具体模型调整
        prompts = calib_config.get('prompt', ['A cat walks on the grass, realistic style.'])
        infer_steps = calib_config.get('steps', 50)
        video_size = calib_config.get('video_size', [720, 1280])
        video_length = calib_config.get('video_length', 129)
        seed = calib_config.get('seed', 42)
        neg_prompt = calib_config.get('neg_prompt', '')
        cfg_scale = calib_config.get('cfg_scale', 7.5)
        num_videos = calib_config.get('num_videos', 1)
        flow_shift = calib_config.get('flow_shift', 0)
        batch_size = calib_config.get('batch_size', 1)
        embedded_cfg_scale = calib_config.get('embedded_cfg_scale', 7.5)
        save_path = calib_config.get('save_path', './result')

        # # 设置并行参数 这里没必要
        # if self.cache_config:
        #     self.pipeline.args.ulysses_degree = self.cache_config.ulysses_degree
        #     self.pipeline.args.ring_degree = self.cache_config.ring_degree
        #     self.pipeline.args.vae_parallel = self.cache_config.vae_parallel

        # for prompt in prompts:
        #     self.pipeline(
        #         prompt=prompt,
        #         num_inference_steps=steps,
        #         # 其他必要参数
        #     )

        # Start sampling
        for idx in tqdm(range(len(prompts)), desc='Dump calib data by float model inference'):
            if idx == 0:
                # warm
                outputs = self.sampler.predict(
                    prompt=prompts[0],
                    height=video_size[0],
                    width=video_size[1],
                    video_length=video_length,
                    seed=seed,
                    negative_prompt=neg_prompt,
                    infer_steps=2,
                    guidance_scale=cfg_scale,
                    num_videos_per_prompt=num_videos,
                    flow_shift=flow_shift,
                    batch_size=batch_size,
                    embedded_guidance_scale=embedded_cfg_scale
                )

            outputs = self.sampler.predict(
                prompt=prompts[idx],
                height=video_size[0],
                width=video_size[1],
                video_length=video_length,
                seed=seed,
                negative_prompt=neg_prompt,
                infer_steps=infer_steps,
                guidance_scale=cfg_scale,
                num_videos_per_prompt=num_videos,
                flow_shift=flow_shift,
                batch_size=batch_size,
                embedded_guidance_scale=embedded_cfg_scale
            )
            samples = outputs['samples']

            # Save samples
            if 'LOCAL_RANK' not in os.environ or int(os.environ['LOCAL_RANK']) == 0:
                from hyvideo.utils.file_utils import save_videos_grid

                for i, sample in enumerate(samples):
                    sample = samples[i].unsqueeze(0)
                    video_path = f"{save_path}/sample_{idx}.mp4"
                    save_videos_grid(sample, video_path, fps=24)
                    logger.info('Sample save to: %r', video_path)

    def apply_quantization(self, process_model_func, quant_config, calib_data):
        import torch
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=True):
            process_model_func(model=self.transformer,
                               process_cfgs=quant_config,
                               pipeline=quant_config.spec.pipeline,
                               execution_device="npu:0",
                               offload_device="meta",
                               calib_data=calib_data)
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
