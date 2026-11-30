from torch.utils.data import DataLoader

import models.transformer
import data.data
import torch
from models.transformer import classifier
from torch import nn
from torch.optim import Adam
from data.data import ds_train, ds_val, ds_test
from data.agnews_tokenizer import collatc_fn, build_vocab



def train_one_epoch(device, model, loss_fn, optimizer, loader, epoch):
    model.train()
    vocab = build_vocab(ds_train["text"])
    batch_n = 0
    losslast = 0
    for batch in loader:
        batch_n += 1
        token_ids, labels = collatc_fn(batch, vocab)
        token_ids = token_ids.to(device)
        labels = labels.to(device)
        # print(f"epoch:{epoch}, batch_n: {batch_n}, id shape :{token_ids.shape}, labels shape :{labels.shape}")

        optimizer.zero_grad()
        pred = model(token_ids)
        loss = loss_fn(pred, labels)
        loss.backward()
        optimizer.step()
        losslast = loss
    return losslast





def transformer_train(lr=0.1):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = classifier().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=lr)
    train_loader = DataLoader(ds_train, batch_size=512, shuffle=True)

    EPOCHS = 10
    for epoch in range(EPOCHS):
        print(f"-------- Current EPOCH: {epoch} --------")


        model.train()
        loss = train_one_epoch(device, model, loss_fn, optimizer, train_loader, epoch)
        print(f"loss = {loss}")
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
        model.eval()


if __name__ == '__main__':
    transformer_train()