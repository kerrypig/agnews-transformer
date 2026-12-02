import html
import re
from cProfile import label
# 用来统计词频
from collections import Counter
import torch
from torch.utils.data import DataLoader

# 把一句话 拆成一个个不同的词 分词

#第一种提取这样的英文词（有'因为英文有这个符号），第二种提取这样的数字（包含小数点），第三种提取符号
TOKENIZER = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?|[^\w\s]")

def tokenize(text):
    newtext = html.unescape(text).lower()
    return TOKENIZER.findall(newtext)

def build_vocab(texts):
    # TODO 建立词表，输出Token→ID的字典
    # <PAD> 编号0，<UNK>编号1
    # 长度共20000

    # 先统计整个训练的词频
    word_count = Counter()
    for text in texts:
        tokens = tokenize(text)
        word_count.update(tokens)

    # 然后把词频降序排列，相同词频按字典顺序排序
    sorted_words = sorted(word_count.items(), key=lambda x: (-x[1], x[0]))
    vocab = {"<PAD>": 0, "<UNK>": 1}

    for word, count in sorted_words[:19998]:
        vocab[word] = len(vocab)

    return vocab

def encode_text(text, vocab):
    # TODO 把一条文本转化为ID
    # 最多保留128个token
    tokens = tokenize(text)[:128]

    token_ids = []
    for token in tokens:
        token_ids.append(vocab.get(token, vocab["<UNK>"]))

    # 这里防止空序列进入attention
    if len(token_ids) == 0:
        token_ids.append(vocab["<UNK>"])

    return token_ids

# TODO @SHEN tokenID在另一个分支 data-inputs内实现，你来实现后提交pr合并到这个分支然后训练

def collatc_fn(eachBatch, vocab):
    # print(eachBatch)
    ids = []
    labels = eachBatch["label"]
    for text in eachBatch["text"]:
        # print(text[:20])
        token_ids = encode_text(text, vocab)
        ids.append(torch.LongTensor(token_ids))


    return torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=0), torch.tensor(labels,dtype=torch.long)



