from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.models.model_utils import (ModelStructureBridge, 
                                            AttnNormLinearPair, 
                                            AttnLinearLinearPair, 
                                            MLPNormLinearPair, 
                                            MLPLinearLinearPair)
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.models.model_bridge_registry import (
    ModuleNameMatcher,
    model_bridge_registry
)


class DefaultStructureBridge(ModelStructureBridge):
    """默认模型结构桥接器，适用于大多数Transformer模型"""
    
    @classmethod
    def create_matcher(cls):
        """创建默认匹配器，匹配包含基本Transformer结构的模型"""
        return ModuleNameMatcher([
            r".*attention.*",
            r".*attn.*", 
            r".*mlp.*",
            r".*feed_forward.*",
            r".*ffn.*"
        ], match_all=False)
    
    def _get_attention_patterns(self):
        """获取注意力层的命名模式，子类可以重写"""
        return {
            "norm_names": ["input_layernorm", "ln_1", "attention_norm", "self_attn_layer_norm"],
            "qkv_names": ["q_proj", "k_proj", "v_proj", "query", "key", "value"],
            "output_names": ["o_proj", "out_proj", "dense", "output"],
        }
    
    def _get_mlp_patterns(self):
        """获取MLP层的命名模式，子类可以重写"""
        return {
            "norm_names": ["post_attention_layernorm", "ln_2", "ffn_norm", "final_layer_norm"],
            "gate_up_names": ["gate_proj", "up_proj", "fc1", "wi_0", "wi_1", "c_fc"],
            "down_names": ["down_proj", "fc2", "wo", "c_proj"],
        }
    
    def _find_layers_pattern(self):
        """查找layers的模式"""
        for name, module in self.model.named_modules():
            if hasattr(module, '__iter__') and len(name.split('.')) <= 3:
                # 检查是否是层容器
                try:
                    if len(list(module)) > 1:  # 包含多个子层
                        # 检查子模块是否包含attention或mlp
                        for sub_name, sub_module in module.named_modules():
                            if any(pattern in sub_name.lower() for pattern in ['attn', 'mlp', 'attention']):
                                return name
                except:
                    continue
        return "layers"  # 默认值
    
    def analyze_structure(self):
        """分析默认模型结构"""
        attn_patterns = self._get_attention_patterns()
        mlp_patterns = self._get_mlp_patterns()
        
        # 动态查找layers路径
        self._layers_name = self._find_layers_pattern()
        
        # 收集所有模块名称以便匹配
        module_names = {name for name, _ in self.model.named_modules()}
        
        # 处理注意力层
        for name in module_names:
            # 查找norm层
            for norm_pattern in attn_patterns["norm_names"]:
                if norm_pattern in name:
                    # 尝试找到对应的qkv投影层
                    base_path = name.replace(norm_pattern, "")
                    qkv_linears = []
                    
                    for qkv_pattern in attn_patterns["qkv_names"]:
                        potential_names = [
                            f"{base_path}attention.{qkv_pattern}",
                            f"{base_path}self_attention.{qkv_pattern}",
                            f"{base_path}self_attn.{qkv_pattern}",
                            f"{base_path}attn.{qkv_pattern}",
                            f"{base_path}{qkv_pattern}",
                        ]
                        for potential_name in potential_names:
                            if potential_name in module_names:
                                qkv_linears.append(potential_name)
                                break
                    
                    if qkv_linears:
                        prefix_name = '.'.join(name.split('.')[:3])
                        self.register_structure_pair(AttnNormLinearPair(self.config, name, qkv_linears, prefix_name))
                    break
        
        # 处理注意力输出层
        for name in module_names:
            for qkv_pattern in attn_patterns["qkv_names"]:
                if qkv_pattern in name and ("v_proj" in name or "value" in name):
                    # 查找对应的输出层
                    base_path = name.replace(qkv_pattern, "")
                    output_linears = []
                    
                    for output_pattern in attn_patterns["output_names"]:
                        potential_name = f"{base_path}{output_pattern}"
                        if potential_name in module_names:
                            output_linears.append(potential_name)
                            break
                    
                    if output_linears:
                        prefix_name = '.'.join(name.split('.')[:3])
                        self.register_structure_pair(AttnLinearLinearPair(self.config, name, output_linears, prefix_name))
                    break
        
        # 处理MLP层
        for name in module_names:
            # 查找MLP norm层
            for norm_pattern in mlp_patterns["norm_names"]:
                if norm_pattern in name:
                    # 尝试找到对应的gate/up投影层
                    base_path = name.replace(norm_pattern, "")
                    gate_up_linears = []
                    
                    for gate_up_pattern in mlp_patterns["gate_up_names"]:
                        potential_names = [
                            f"{base_path}mlp.{gate_up_pattern}",
                            f"{base_path}feed_forward.{gate_up_pattern}",
                            f"{base_path}ffn.{gate_up_pattern}",
                            f"{base_path}{gate_up_pattern}",
                        ]
                        for potential_name in potential_names:
                            if potential_name in module_names:
                                gate_up_linears.append(potential_name)
                                break
                    
                    if gate_up_linears:
                        prefix_name = '.'.join(name.split('.')[:3])
                        self.register_structure_pair(MLPNormLinearPair(self.config, name, gate_up_linears, prefix_name))
                    break
        
        # 处理MLP输出层
        for name in module_names:
            for gate_up_pattern in mlp_patterns["gate_up_names"]:
                if gate_up_pattern in name and ("up_proj" in name or "wi_1" in name or "fc1" in name):
                    # 查找对应的down层
                    base_path = name.replace(gate_up_pattern, "")
                    down_linears = []
                    
                    for down_pattern in mlp_patterns["down_names"]:
                        potential_name = f"{base_path}{down_pattern}"
                        if potential_name in module_names:
                            down_linears.append(potential_name)
                            break
                    
                    if down_linears:
                        prefix_name = '.'.join(name.split('.')[:3])
                        self.register_structure_pair(MLPLinearLinearPair(self.config, name, down_linears, prefix_name))
                    break


# 注册默认桥接器，优先级设置为最低
model_bridge_registry.register(
    DefaultStructureBridge, 
    DefaultStructureBridge.create_matcher(),
    priority=0  # 最低优先级，作为fallback
)