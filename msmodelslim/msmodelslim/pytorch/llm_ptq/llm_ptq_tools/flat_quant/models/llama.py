from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.models.model_utils import (ModelStructureBridge, 
                                            AttnNormLinearPair, 
                                            AttnLinearLinearPair, 
                                            MLPNormLinearPair, 
                                            MLPLinearLinearPair)
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.models.model_bridge_registry import (
    ConfigMatcher, 
    CompositeMatcher, 
    ModuleNameMatcher,
    model_bridge_registry
)


class LlamaStructureBridge(ModelStructureBridge):
    """LLaMA模型结构桥接器"""
    
    @classmethod
    def create_matcher(cls):
        """创建LLaMA模型的匹配器"""
        # 基于配置的匹配器
        config_matcher = ConfigMatcher({
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM", "LLaMAForCausalLM"]
        })
        
        # 基于模块名称的匹配器，检查是否包含llama特有的模块结构
        module_matcher = ModuleNameMatcher([
            r".*input_layernorm.*",
            r".*post_attention_layernorm.*", 
            r".*self_attn\.q_proj.*",
            r".*self_attn\.k_proj.*",
            r".*self_attn\.v_proj.*",
            r".*self_attn\.o_proj.*",
            r".*mlp\.gate_proj.*",
            r".*mlp\.up_proj.*",
            r".*mlp\.down_proj.*"
        ], match_all=False)  # 只要匹配一部分即可
        
        # 组合匹配器：配置匹配或模块匹配
        return CompositeMatcher([config_matcher, module_matcher], logic="OR")
    
    def analyze_structure(self):
        """分析LLaMA模型结构，与Qwen类似但可能有细微差别"""
        # LLaMA的结构与Qwen非常相似
        attn_norm_linear_names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
        attn_linear_linear_names = ["self_attn.o_proj"]
        mlp_norm_linear_names = ["mlp.gate_proj", "mlp.up_proj"]
        mlp_linear_linear_names = ["mlp.down_proj"]
        
        for name, module in self.model.named_modules():
            if "input_layernorm" in name:
                linears = []
                for linear_name in attn_norm_linear_names:
                    linears.append(name.replace("input_layernorm", linear_name))
                prefix_name = '.'.join(name.split('.')[:3])
                self.register_structure_pair(AttnNormLinearPair(self.config, name, linears, prefix_name))
            if "self_attn.v_proj" in name:
                linears = []
                for linear_name in attn_linear_linear_names:
                    linears.append(name.replace("self_attn.v_proj", linear_name))
                prefix_name = '.'.join(name.split('.')[:3])
                self.register_structure_pair(AttnLinearLinearPair(self.config, name, linears, prefix_name))
            if "post_attention_layernorm" in name:
                linears = []
                for linear_name in mlp_norm_linear_names:
                    linears.append(name.replace("post_attention_layernorm", linear_name))
                prefix_name = '.'.join(name.split('.')[:3])
                self.register_structure_pair(MLPNormLinearPair(self.config, name, linears, prefix_name))
            if "mlp.up_proj" in name:
                linears = []
                for linear_name in mlp_linear_linear_names:
                    linears.append(name.replace("mlp.up_proj", linear_name))
                prefix_name = '.'.join(name.split('.')[:3])
                self.register_structure_pair(MLPLinearLinearPair(self.config, name, linears, prefix_name))
        self._layers_name = "model.layers"


# 自动注册LlamaStructureBridge
model_bridge_registry.register(
    LlamaStructureBridge, 
    LlamaStructureBridge.create_matcher(),
    priority=90  # 比默认桥接器高，但比Qwen低
)