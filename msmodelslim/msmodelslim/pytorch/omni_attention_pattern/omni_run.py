# run this python file to find the pattern
from msmodelslim.pytorch.omni_attention_pattern.omni_config import OmniAttentionConfig
from msmodelslim.pytorch.omni_attention_pattern.omni_tools import OmniAttentionGeneticSearcher

config = OmniAttentionConfig(debug=False, model_path="/home/ma-user/work/Qwen25-instruct-7B", pool_size=20)
print(config)

searcher = OmniAttentionGeneticSearcher(config)
searcher.search()