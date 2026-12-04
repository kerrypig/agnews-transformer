import argparse
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from models.transformer import classifier
from data.data import getData
from data.agnews_tokenizer import collatc_fn, build_vocab
import json
import csv


def test_transformer(timestamp):
    config_path = Path(f"results/config_{timestamp}.json")
    model_path = f'results/model_{timestamp}'
    predictions_path = Path(f"results/test_predictions_transformer_{timestamp}.csv")


    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    batch_size = config["batch_size"]
    train_seed = config["train_seed"]

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model = classifier().to(device)
    weights = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(weights)
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    correct, losssum, batch_n, sample_size = 0, 0, 0, 0



    ds_train, ds_val, ds_test = getData()
    vocab = build_vocab(ds_train["text"])
    test_loader = DataLoader(ds_test, batch_size=batch_size, shuffle=False)

    with predictions_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["test_row_id", "true_label", "pred_label", "model", "train_seed"])

        with torch.inference_mode():
            for batch in test_loader:
                token_ids, labels = collatc_fn(batch, vocab)
                token_ids = token_ids.to(device)
                labels = labels.to(device)
                pred = model(token_ids)
                correct += (pred.argmax(dim=1) == labels).sum().item()
                loss = loss_fn(pred, labels)
                losssum += loss.item() * labels.numel()
                pred_labels = pred.argmax(dim=1).tolist()
                true_labels = labels.tolist()
                for offset, (true_label, pred_label) in enumerate(zip(true_labels, pred_labels)):
                    row_id = sample_size + offset
                    writer.writerow([row_id, true_label, pred_label, "transformer", train_seed])
                batch_n += 1
                sample_size += labels.numel()
        avg_loss = losssum / sample_size
        acc = correct / sample_size
        return avg_loss, acc

if __name__ == "__main__":
    # test_transformer("")
    parser = argparse.ArgumentParser(description="Evaluate a saved model")
    parser.add_argument("--model", required=True, choices=["transformer", "baseline"])
    parser.add_argument("--timestamp", required=True, help="Timestamp printed after training")
    args = parser.parse_args()
    if args.model == "transformer":
        loss, acc = test_transformer(args.timestamp)
        print(f"Test loss: {loss}, test accuracy: {acc}")
    elif args.model == "baseline":
        from models.baseline import test_baseline
        test_baseline(args.timestamp)
    else:
        print("Invalid Model. Please use transformer or baseline")

    # TODO
    # 1. 训练集文本长度分布
    # 2. Transformer 前向传播架构图
    # 3. 最终 Transformer 训练曲线，固定seed=0,左边画 train_loss 和 val_loss，右边画 train_acc 和 val_acc，横轴都是 epoch
    # 4. 混淆矩阵热力图,一张图左边baseline右边Transformer，transformer是三个取平均
    # 列表：
    # 列用 模型 / seed / Test Accuracy / Test Macro-F1 行数有三个transformer和一个baseline
    # 如果要多一点可以上不同的c的baseline，不同lr和batch size的transformer之类的
    # 超参数设置：
    # transformer选择batchsize是因为硬件显存问题。lr是随便设置的，因为选择0.1的话模型训练效果不好就选择0.001了发现效果不错。
    #