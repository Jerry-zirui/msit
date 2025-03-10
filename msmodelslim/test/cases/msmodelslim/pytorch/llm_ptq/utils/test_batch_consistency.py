import torch
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np
from typing import List, Dict
import pytest

class TestBatchConsistency:
    @pytest.fixture(scope="class")
    def setup(self):
        # 初始化模型和tokenizer
        model_name = "meta-llama/Llama-2-7b-chat-hf"
        model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            torch_dtype=torch.float16,
            device_map="auto"
        )
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # 从文件加载prompt数据
        with open("msmodelslim/example/DeepSeek/calib_prompt.json", "r") as f:
            prompts = json.load(f)[:10]  # 取前10条数据用于测试
            
        return {
            "model": model,
            "tokenizer": tokenizer,
            "prompts": prompts
        }

    def run_inference(self, model, tokenizer, prompts: List[str], batch_size: int):
        # 对prompts进行分批处理
        results = []
        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i + batch_size]
            
            # tokenize
            inputs = tokenizer(
                batch_prompts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            ).to(model.device)
            
            # forward pass
            with torch.no_grad():
                outputs = model(**inputs)
                
            # 获取每个序列的最后一个token的logits
            last_token_logits = []
            for j in range(len(batch_prompts)):
                seq_len = (inputs.attention_mask[j] == 1).sum()
                last_token_logits.append(
                    outputs.logits[j, seq_len-1].cpu().numpy()
                )
            
            results.extend(last_token_logits)
            
        return results

    def test_batch_consistency(self, setup):
        model = setup["model"]
        tokenizer = setup["tokenizer"]
        prompts = setup["prompts"]
        
        batch_sizes = [1, 2, 4, 8, 16]
        all_results = {}
        
        # 使用不同的batch size运行推理
        for batch_size in batch_sizes:
            results = self.run_inference(model, tokenizer, prompts, batch_size)
            all_results[batch_size] = results
            
        # 验证不同batch size的结果是否一致
        reference_results = all_results[1]  # 使用batch_size=1的结果作为参考
        
        for batch_size in batch_sizes[1:]:
            current_results = all_results[batch_size]
            
            for i in range(len(prompts)):
                # 计算相对误差
                rel_diff = np.max(
                    np.abs(reference_results[i] - current_results[i]) / 
                    (np.abs(reference_results[i]) + 1e-6)
                )
                
                assert rel_diff < 1e-3, (
                    f"Batch size {batch_size}, prompt {i}: "
                    f"Relative difference {rel_diff} exceeds threshold"
                ) 