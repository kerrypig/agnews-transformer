import csv
from datetime import datetime
from pathlib import Path
import joblib
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from data.agnews_tokenizer import tokenize

from data.data import getData
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import confusion_matrix


# 1. 把每条新闻切成词元，最多保留前128个
# 1.1 调用data/agnews_tokenizer.py的tokenize()
# 2. 用单个词元和相邻词对构建TF-IDF特征
# 3. 用logistic回归根据这些特征预测新闻类别

def token(text, max_len=128):
    new_text = tokenize(text)
    return new_text[:max_len]


def train_baseline():
    tfidf = TfidfVectorizer(tokenizer=token, max_features=50000, ngram_range=(1,2), lowercase=False, token_pattern=None)

# TODO 从data.py里面读train test扔到这里来然后训练tfidf，然后做一个逻辑回归

# 读training set，validation set, test set
    ds_train, ds_val, ds_test = getData()

    train_text = list(ds_train["text"])
    train_label = list(ds_train["label"])

    val_text = list(ds_val["text"])
    val_label = list(ds_val["label"])

# test_text = list(ds_test["text"])
# test_label = list(ds_test["label"])

# 创建tfidf特征
    X_train = tfidf.fit_transform(train_text)
    X_val = tfidf.transform(val_text)
# X_test = tfidf.transform(test_text)

# print("Training shape:", X_train.shape)
# print("Validation shape:", X_val.shape)
# print("Test shape:", X_test.shape)

#逻辑回归
# model = LogisticRegression(
#     C=1.0,
#     solver="lbfgs",
#     max_iter=1000,
#     random_state=42
# )
# model.fit(X_train, train_label)
#
# #用validation set去预测新闻类别
# val_pred = model.predict(X_val)
#
# val_acc = accuracy_score(val_label, val_pred)
# val_f1 = f1_score(val_label, val_pred, average="macro")
#
# print("Validation Accuracy:", val_acc)
# print("Validation Macro-F1:", val_f1)
    # best_acc = 0
    best_acc = -1
    best_model = None
    best_c = 0.1

    c_list = [0.1, 0.3, 1.0, 3.0, 10.0]
    for c in c_list:
        model = LogisticRegression(
            C=c,
            solver="lbfgs",
            max_iter=1000,
            random_state=42
        )
        model.fit(X_train, train_label)

        # 用validation set去预测新闻类别
        val_pred = model.predict(X_val)

        val_acc = accuracy_score(val_label, val_pred)
        val_f1 = f1_score(val_label, val_pred, average="macro")

        if val_acc > best_acc:
            best_acc = val_acc
            best_model = model
            best_c = c



        print(f"------------ C value: {c} ------------")
        print(f"Validation Accuracy: {val_acc}")
        print(f"Validation Macro-F1: {val_f1}")
        # print(f"Confusion Matrix:\n{cm}")



    print(f"----------------------------------\n Best C: {best_c}, acc = {best_acc}")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    model_path = Path(f"results/baseline_{timestamp}.joblib")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"tfidf": tfidf, "best_model": best_model, "best_c": best_c, "best_acc": best_acc}, model_path)
    print(f"Baseline run: {timestamp}")
    return timestamp


def test_baseline(timestamp):
    saved = joblib.load(Path(f"results/baseline_{timestamp}.joblib"))
    tfidf, best_model = saved["tfidf"], saved["best_model"]
    _, _, ds_test = getData()
    test_text = list(ds_test["text"])
    test_label = list(ds_test["label"])
    X_test = tfidf.transform(test_text)
    test_pred = best_model.predict(X_test)
    test_acc = accuracy_score(test_label, test_pred)
    test_f1 = f1_score(test_label, test_pred, average="macro")
    test_cm = confusion_matrix(test_label, test_pred)
    print(f"----------------------------------\n TEST ACC: {test_acc}, TEST F1: {test_f1}")
    print(f"TEST CM:\n{test_cm}")

    predictions_path = Path(f"results/test_predictions_baseline_{timestamp}.csv")
    with predictions_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["test_row_id", "true_label", "pred_label", "model", "train_seed"])
        for row_id, (true_label, pred_label) in enumerate(zip(test_label, test_pred)):
            writer.writerow([row_id, true_label, pred_label, "baseline", best_model.random_state])



# VALID:
# ----------------------------------
#  Best C: 3.0, acc = 0.9244700383909197
#
# TEST:
# ----------------------------------
#  TEST ACC: 0.9234210526315789, TEST F1: 0.9233103379044054
#  TEST CM:
# [[1750   40   65   45]
#  [  18 1860   10   12]
#  [  54   15 1693  138]
#  [  48   20  117 1715]]

# TODO 找出几个用同一下标 i 对齐 test_text[i]、`test_label[i]` 和 test_pred[i]，从混淆矩阵中常见的错误类别组合挑一条，再找一条同真实类别、预测正确的新闻作对照

    # 解释error
    class_names = ["World", "Sports", "Business", "Sci/Tech"]

    error_pairs = [(2, 3), (3, 2), (0, 2)]

    for true_label, pred_label in error_pairs:

        print("\n==============================")
        print("True:", class_names[true_label])
        print("Predicted:", class_names[pred_label])

        # 找一条预测错误的新闻
        for i in range(len(test_text)):
            if test_label[i] == true_label and test_pred[i] == pred_label:
                print("\nIncorrect Example:")
                print("Index:", i)
                print("Text:", test_text[i])
                print("True Label:", class_names[test_label[i]])
                print("Predicted Label:", class_names[test_pred[i]])
                break

        # 找一条同类别预测正确的新闻
        for i in range(len(test_text)):
            if test_label[i] == true_label and test_pred[i] == true_label:
                print("\nCorrect Example:")
                print("Index:", i)
                print("Text:", test_text[i])
                print("True Label:", class_names[test_label[i]])
                print("Predicted Label:", class_names[test_pred[i]])
                break
    return test_acc, test_f1, test_cm


if __name__ == "__main__":
    from models import baseline
    baseline.test_baseline(baseline.train_baseline())
