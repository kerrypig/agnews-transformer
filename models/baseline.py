import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from data.agnews_tokenizer import tokenize

# 1. 把每条新闻切成词元，最多保留前128个
# 1.1 调用data/agnews_tokenizer.py的tokenize()
# 2. 用单个词元和相邻词对构建TF-IDF特征
# 3. 用logistic回归根据这些特征预测新闻类别

def token(text, max_len=128):
    new_text = tokenize(text)
    return new_text[:max_len]

tfidf = TfidfVectorizer(tokenizer=token, max_features=50000, ngram_range=(1,2), lowercase=False, token_pattern=None)

# TODO 从data.py里面读train test扔到这里来然后训练tfidf，然后做一个逻辑回归

