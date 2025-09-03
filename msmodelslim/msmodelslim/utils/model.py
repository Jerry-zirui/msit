from torch import nn

class GraphOpt:
    @staticmethod
    def get_module(model: nn.Module, submodule_key=None):
        if submodule_key is None:
            return submodule_key
        tokens = submodule_key.split('.')
        cur_mod = model
        for s in tokens:
            cur_mod = getattr(cur_mod, s, None)
        return cur_mod

    @staticmethod
    def set_module(model,
                   submodule_key,
                   module):
        tokens = submodule_key.split('.')
        sub_tokens = tokens[:-1]
        cur_mod = model
        for s in sub_tokens:
            cur_mod = getattr(cur_mod, s)
        setattr(cur_mod, tokens[-1], module)
    
    @staticmethod
    def get_sibling(name: str, model: nn.Module):
        name_list = name.split('.')
        
        siblings = []
        prefix = ""
        split = ""
        module = model
        for name in name_list:
            for sub_name, _ in module.named_children():
                if sub_name != name:
                    siblings.append(prefix + split + sub_name)
            prefix = prefix + split + name
            module = getattr(module, name)
            split = "."
        return siblings
