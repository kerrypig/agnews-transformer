import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from data.agnews_tokenizer import tokenize

from data.data import ds_train, ds_val, ds_test
from sklearn.metrics import accuracy_score, f1_score

# 1. 把每条新闻切成词元，最多保留前128个
# 1.1 调用data/agnews_tokenizer.py的tokenize()
# 2. 用单个词元和相邻词对构建TF-IDF特征
# 3. 用logistic回归根据这些特征预测新闻类别

def token(text, max_len=128):
    new_text = tokenize(text)
    return new_text[:max_len]

tfidf = TfidfVectorizer(tokenizer=token, max_features=50000, ngram_range=(1,2), lowercase=False, token_pattern=None)

# TODO 从data.py里面读train test扔到这里来然后训练tfidf，然后做一个逻辑回归

# 读training set，validation set, test set
train_text = list(ds_train["text"])
train_label = list(ds_train["label"])

val_text = list(ds_val["text"])
val_label = list(ds_val["label"])

test_text = list(ds_test["text"])
test_label = list(ds_test["label"])

# 创建tfidf特征
X_train = tfidf.fit_transform(train_text)
X_val = tfidf.transform(val_text)
X_test = tfidf.transform(test_text)

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Test shape:", X_test.shape)

#逻辑回归
model = LogisticRegression(
    C=1.0,
    solver="lbfgs",
    max_iter=1000,
    random_state=42
)
model.fit(X_train, train_label)

#用validation set去预测新闻类别
val_pred = model.predict(X_val)

val_acc = accuracy_score(val_label, val_pred)
val_f1 = f1_score(val_label, val_pred, average="macro")

print("Validation Accuracy:", val_acc)
print("Validation Macro-F1:", val_f1)
