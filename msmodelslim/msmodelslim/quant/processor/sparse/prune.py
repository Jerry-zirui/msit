import torch
import torch.nn as nn
import random
from datasets import load_dataset

from msmodelslim.msmodelslim.quant.processor.sparse.admm import AdmmPruner
from datetime import datetime


class TokenizerWrapper:
    def __init__(self, input_ids):
        self.input_ids = input_ids
        
def get_c4(nsamples, model, seed, seqlen, tokenizer):
    traindata = load_dataset("json", data_files={"train": "./d_data/c4/en/c4-train-00000-of-00102.json.gz"})
    valdata = load_dataset("json", data_files={"train": "./d_data/c4/en/c4-validation-00000-of-00008.json.gz"})

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(traindata["train"])-1)
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
            if trainenc.input_ids.size(1) > seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen -1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))

    return trainloader, None

def get_loaders(name, model, nsamples=128, seed=0, seqlen=2048, tokenizer=None):
    if "c4" in name:
        return get_c4(nsamples, model,seed, seqlen, tokenizer)

def find_layers(module, layers=[nn.Linear], name=""):
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_layers(
            child, layers, name=name + "." + name1 if name != '' else name1
            ))
    return res

@torch.no_grad()
def prune_admm(args, model, tokenizer, dev, prune_n=0, prune_m=0):
    print("Starting pruning...")
    dataloader = []
    for cali in args.cali:
        dl, _ = get_loaders(name=cali, model=args.modeltype, nsamples=args.nsamples, seed=args.seed, seqlen=4096, tokenizer=tokenizer)
        print("Generate {cali} Calibration")
        dataloader += dl
    cali_nums = len(args.cali)
    print(f"Clibration nums: {cali_nums}")

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.layers

    if "model.embed_tokens" in model.hf_device_map:
        dev = model.hf_device_map["model.embed_tokens"]
    
    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (args.nsamples*cali_nums, 4096, model.config.hidden_size), dtype=dtype, device=dev
    )
    cache = {"i": 0, "attention_mask": None, "position_ids": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            cache["i"] += 1
            cache["attention_mask"] = kwargs["attention_mask"]
            cache["position_ids"] = kwargs["position_ids"]
            raise ValueError
    
    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module
    torch.npu.empty_cache()

    outs = torch.zeros_like(inps)
    attention_mask = cache["attention_mask"]
    position_ids = cache["position_ids"]

    print("Ready.")

    for i in range(len(layers)):
        layer = layers[i].to("npu")
        if f"model.layers.{i}" in model.hf_device_map:
            dev = model.hf_device_map[f"model.layers.{i}"]
            print(f"Layer {i} is on {dev}")
            inps, outs, position_ids = inps.to(dev), outs.to(dev), position_ids.to(dev)
        
        subset = find_layers(layer)

        gpts = {}
        for name in subset:
            gpts[name] = AdmmPruner(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                gpts[name].add_batch(inp[0].data, out.data)
            return tmp
    
        handles = []
        for name in gpts:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        # modify
        dev = "npu"
        inps, outs, position_ids = inps.to(dev), outs.to(dev), position_ids.to(dev)

        for j in range(args.nsamples*cali_nums):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
        for h in handles:
            h.remove()
        
        for name in gpts:
            print(i, name, datetime.now())
            if args.skip and any(layer in name for layer in args.skip_layer):
                print(f"Skip {name}")
                continue

            gpts[name].fasterprune(args, args.sparsity_ratio, prune_n=prune_n, prune_m=prune_m, percdamp=0.1)
            gpts[name].free()
        
        for j in range(args.nsamples*cali_nums):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]

        layers[i] = layer.to("cpu")
        torch.npu.empty_cache()

        inps, outs = outs, inps
        torch.npu.empty_cache()
        print(f"Reserve : {torch.npu.memory_reserved()/1e9} GB  Allocated : {torch.npu.memory_allocated()/1e9} GB")
    
    model.config.use_cache = use_cache
    torch.npu.empty_cache()

