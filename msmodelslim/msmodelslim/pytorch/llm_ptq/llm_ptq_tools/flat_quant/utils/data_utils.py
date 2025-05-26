import os
import pickle
import datasets
import random
import transformers
import torch

class TokenizerWrapper:
    def __init__(self, input_ids):
        self.input_ids = input_ids


def get_wikitext2(path, nsamples, seed, seqlen, tokenizer, eval_mode=False):
    if eval_mode:
        testdata = datasets.load_dataset(path, 'wikitext-2-raw-v1', split='test')
        testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')
        return testenc
    else:
        traindata = datasets.load_dataset(path, 'wikitext-2-raw-v1', split='train')
        traindata = traindata.filter(lambda x: len(x) > 0)
        traindata = traindata.map(lambda x : {'text': x['text'].strip()})
        trainenc = tokenizer("\n\n".join(traindata['text']), return_tensors='pt')    
        # random.seed(seed)
        trainloader = []
        for _ in range(nsamples):
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
        return trainloader


def get_ceval(nsamples, seed, seqlen, tokenizer, eval_mode=False):
    subjects = datasets.get_dataset_config_names('ceval/ceval-exam')
    data_str = ""
    for subject in subjects:
        traindata = datasets.load_dataset('ceval/ceval-exam', subject, split='val')
        traindata = traindata.filter(lambda x: len(x) > 0)
        traindata = traindata.map(lambda x : {'text': x['question'].strip()})
        data_str += "\n\n".join(traindata['text'])
    trainenc = tokenizer(data_str, return_tensors='pt')    
    # random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader


def get_c4_new(nsamples, seed, seqlen, tokenizer, eval_mode=False):
    if eval_mode:
        valdata = datasets.load_dataset(
        './datasets/allenai/c4', data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'}, split='validation')
        valenc = tokenizer(' '.join(valdata[:1100]['text']), return_tensors='pt')
        valenc = valenc.input_ids[:, :(256 * seqlen)]
        valenc = TokenizerWrapper(valenc)
        return valenc
    else:
        traindata = datasets.load_dataset(
            './datasets/allenai/c4', data_files={'train': 'en/c4-train.00000-of-01024.json.gz'}, split='train')
        # random.seed(seed)
        trainloader = []
        for _ in range(nsamples):
            while True:
                i = random.randint(0, len(traindata) - 1)
                trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
                if trainenc.input_ids.shape[1] >= seqlen:
                    break
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
        return trainloader


def get_ptb_new(nsamples, seed, seqlen, tokenizer, eval_mode=False):
    if eval_mode:
        testdata = datasets.load_dataset('./datasets/ptb_text_only', 'penn_treebank', split='test')
        testenc = tokenizer(" ".join(testdata['sentence']), return_tensors='pt')
        return testenc
    else:
        traindata = datasets.load_dataset('./datasets/ptb_text_only', 'penn_treebank', split='train')
        trainenc = tokenizer(" ".join(traindata['sentence']), return_tensors='pt')
        # random.seed(seed)
        trainloader = []
        for _ in range(nsamples):
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
        return trainloader


def get_pile(nsamples, seed, seqlen, tokenizer):
    traindata = datasets.load_dataset("./datasets/pile-val-backup", split="validation")
    trainenc = tokenizer("\n\n".join(traindata['text'][:1000]), return_tensors='pt')
    # random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader


def get_loaders(tokenizer,
    args, name, nsamples=128, seed=0, seqlen=2048, model='', hf_token=None, eval_mode=False
):
    cache_dir = os.path.join(args.cache_dir, name)
    os.makedirs(cache_dir, exist_ok=True)
    cached_dataset = os.path.join(cache_dir, "testset.pkl" if eval_mode else f"trainset-{nsamples}-{seed}.pkl")
    # if os.path.exists(cached_dataset):
    if False:
        print(f"Loading cached tokenized dataset at {cached_dataset}...")
        with open(cached_dataset, "rb") as f:
            dataset = pickle.load(f)
    else:
        if name == "ceval":
            dataset = get_ceval(nsamples, seed, seqlen, tokenizer, eval_mode)
        else:
            dataset = get_wikitext2(name, nsamples, seed, seqlen, tokenizer, eval_mode)

        # with open(cached_dataset, "wb") as f:
        #     print(f"Saving cached tokenized dataset at {cached_dataset}...")
        #     if 'c4' in name and eval_mode:
        #         dataset = dataset.input_ids
        #     pickle.dump(dataset, f)
    if 'c4' in name and eval_mode:
        dataset = dataset.input_ids
        dataset = TokenizerWrapper(dataset)
    return dataset


def process_item(item, device):
    """处理单个数据项，将其转移到指定设备上"""
    if isinstance(item, torch.Tensor):
        return item.to(device)
    elif isinstance(item, (list, tuple)):
        return type(item)([process_item(x, device) for x in item])
    elif isinstance(item, dict):
        return {k: process_item(v, device) for k, v in item.items()}
    else:
        return item

def to_device(data, device):
    """将数据转换为device上的数据，支持最大嵌套深度为3的各种数据类型"""
    device = torch.device(device)
    
    # 处理单个元素的情况
    if not isinstance(data, (list, tuple)):
        return process_item(data, device)
    
    # 处理列表或元组的情况
    prepared_data = []
    for batch in data:
        prepared_data.append(process_item(batch, device))
            
    # 保持和输入相同的类型
    return type(data)(prepared_data)
