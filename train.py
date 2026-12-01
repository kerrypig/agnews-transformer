from datetime import datetime

from torch.utils.data import DataLoader

import models.transformer
import data.data
import torch
from models.transformer import classifier
from torch import nn
from torch.optim import Adam
from torch.optim import lr_scheduler
from torch.optim import AdamW
import pytorch_warmup as warmup
from data.data import getData
from data.agnews_tokenizer import collatc_fn, build_vocab
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import json


def train_one_epoch(device, model, loss_fn, optimizer, loader, epoch, vocab):
    model.train()
    # vocab = build_vocab(ds_train["text"])
    batch_n = 0
    losssum = 0
    sample_size = 0
    correct = 0

    for batch in loader:
        batch_n += 1
        token_ids, labels = collatc_fn(batch, vocab)
        token_ids = token_ids.to(device)
        labels = labels.to(device)
        # print(f"epoch:{epoch}, batch_n: {batch_n}, id shape :{token_ids.shape}, labels shape :{labels.shape}")

        optimizer.zero_grad()
        pred = model(token_ids)
        correct += (pred.argmax(dim=1) == labels).sum().item()

        loss = loss_fn(pred, labels)
        loss.backward()
        optimizer.step()
        losssum += loss.item() * labels.numel()
        sample_size += labels.numel()
        if batch_n % 1000 == 0:
            print(f"epoch:{epoch}, step: {batch_n},loss:{loss}")
    return losssum / sample_size, correct / sample_size

def evaluate_one_epoch(device, model, loss_fn, valloader, epoch, vocab):
    model.eval()
    losssum = 0
    batch_n = 0
    correct = 0
    sample_size = 0
    with torch.no_grad():
        for batch in valloader:
            token_ids, labels = collatc_fn(batch, vocab)
            token_ids = token_ids.to(device)
            labels = labels.to(device)
            pred = model(token_ids)
            correct += (pred.argmax(dim=1) == labels).sum().item()
            # correct += 1 if pred.argmax(dim = 1) == labels
            loss = loss_fn(pred, labels)
            losssum += loss.item() * labels.numel()
            batch_n += 1
            sample_size += labels.numel()
    avg_loss = losssum / sample_size
    acc = correct / sample_size
    return avg_loss, acc



def transformer_train(lr=0.001):

    ds_train, ds_val, ds_test = getData()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Training device:", device)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = classifier().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr)

    train_loader = DataLoader(ds_train, batch_size=2048, shuffle=True)

    val_loader = DataLoader(ds_val, batch_size=2048, shuffle=False)

    vocab = build_vocab(ds_train["text"])
    best_acc = -1
    min_val_loss = 1000
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # lrs = lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=1)
    nolow_epoch = 0
    pre_val_loss = 100

    EPOCHS = 500

    settings = {
        "optimizer": type(optimizer).__name__,
        "learning_rate": optimizer.param_groups[0]["lr"],
        "batch_size": train_loader.batch_size,
        "dropout": model.dropout.p,
        "max_epochs": EPOCHS,
        "device": str(device),
        "split_seed": 42,
    }

    config_path = Path(f"results/config_{timestamp}.json")
    with config_path.open("w", encoding="utf-8") as file:
        json.dump(settings, file, indent=2)

    metrics_path = Path(f"results/metrics_{timestamp}.csv")
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerow(
            ["epoch", "train_loss", "val_loss", "train_acc", "val_acc"]
        )

    for epoch in range(EPOCHS):
        print(f"-------- Current EPOCH: {epoch} --------")


        model.train()
        trainloss, trainacc = train_one_epoch(device, model, loss_fn, optimizer, train_loader, epoch, vocab)
        # print(f"Epoch {epoch} overall loss: {loss}")
        # loss = 0.44338464736938477
        # -------- Current
        # EPOCH: 1 - -------
        # loss = 0.3091171979904175
        # -------- Current
        # EPOCH: 2 - -------
        # loss = 0.2536308765411377
        # -------- Current
        # EPOCH: 3 - -------
        # loss = 0.3003906011581421
        # -------- Current
        # EPOCH: 4 - -------
        # loss = 0.20502939820289612
        # -------- Current
        # EPOCH: 5 - -------
        # loss = 0.20463670790195465
        # -------- Current
        # EPOCH: 6 - -------
        # loss = 0.27475178241729736
        # -------- Current
        # EPOCH: 7 - -------
        # loss = 0.11253803968429565
        # -------- Current
        # EPOCH: 8 - -------
        # loss = 0.1805541068315506
        # -------- Current
        # EPOCH: 9 - -------
        # loss = 0.1606205403804779
        valloss, valacc = evaluate_one_epoch(device, model, loss_fn, val_loader, epoch, vocab)

        print(f"EPOCH {epoch} SUMMARY: train loss={trainloss} validation accuracy={valacc} validation loss={valloss} best acc={best_acc}")

        with metrics_path.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(
                [epoch, trainloss, valloss, trainacc, valacc]
            )

        if valacc > best_acc:
            best_acc = valacc
            model_path = f'results/model_{timestamp}'
            torch.save(model.state_dict(), model_path)

        # if abs(valloss - pre_val_loss) < 0.001:
        #     nolow_epoch += 1
        #     if epoch >=100 and nolow_epoch >= 10:
        #         print(f"Early Stopping------ epoch:{epoch} val_loss:{valloss}")
        #         break
        # else:
        #     nolow_epoch =0
        # pre_val_loss = valloss



if __name__ == '__main__':
    # $log = "logs/train-$(Get-Date -Format 'yyyyMMdd-HHmmss').log"
    # python -u train.py 2>&1 | Tee-Object -FilePath $log
    transformer_train()