import torch
from torch import nn



# 阅读https://zh.d2l.ai/chapter_attention-mechanisms/transformer.html#fig-transformer 照着写
#
# 整体流程如下：
# 1. 把每个token ID映射成128维向量，同时标记哪些位置是 PAD
# 2. 给向量加上固定正弦位置编码，再做输入dropout
# 3. 经过两层双向Transformer Encoder每层4个注意力头，ffn 128 → 512 → 128
# 4. 对每条新闻的有效位置取平均，再用线性层输出四类分数

# 我现在先写的是第三条 encoder block

class PositionWiseFFN(nn.Module):
    def __init__(self, input_size = 128, hidden_size = 512, output_size = 128):

        super(PositionWiseFFN, self).__init__()
        self.nn1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.nn2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        return self.nn2(self.relu(self.nn1(x)))

class AddNorm(nn.Module):
    def __init__(self, normalized_shape = 128, dropout = 0.1):
        super(AddNorm, self).__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(normalized_shape)
    def forward(self, x, y):
        return self.norm(x + self.dropout(y))

class EncoderBlock(nn.Module):

    # 这里改一下 改完了
    def __init__(self, input_size = 128, hidden_size = 512, output_size = 128, dropout = 0.1):
        super(EncoderBlock, self).__init__()
        self.attention = nn.MultiheadAttention(embed_dim = input_size, num_heads = 4, dropout = dropout, batch_first = True)
        self.add1 = AddNorm(normalized_shape = input_size, dropout = dropout)
        self.ffn = PositionWiseFFN(input_size = input_size, hidden_size = hidden_size, output_size = output_size)
        self.add2 = AddNorm(normalized_shape = output_size, dropout = dropout)
    def forward(self, x, valid_mask):
        attention_output, w = self.attention(x, x, x, ~valid_mask)
        h = self.add1(x, attention_output)
        h2 = self.add2(h, self.ffn(h))
        return h2

# TODO 创建两个EncoderBlock把第一层的输出传给第二层
# x, valid_mask = None, True
# encoder1 = EncoderBlock(input_size = 128, hidden_size = 512, output_size = 128)
# encoder2 = EncoderBlock(input_size = 128, hidden_size = 512, output_size = 128)
# out = encoder2.forward(encoder1.forward(x, valid_mask), valid_mask)


class classifier(nn.Module):
    def __init__(self, input_size = 128, hidden_size = 512, output_size = 128):
        super(classifier, self).__init__()
        self.encoder1 = EncoderBlock(input_size = input_size, hidden_size = hidden_size, output_size = output_size)
        self.encoder2 = EncoderBlock(input_size = input_size, hidden_size = hidden_size, output_size = output_size)
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size

        self.embb = nn.Embedding(num_embeddings=20000, embedding_dim=self.input_size, padding_idx=0)
        self.linear = nn.Linear(in_features= self.input_size, out_features= 4)
        self.dropout = nn.Dropout(0.1)

    def sin_PositionalEncoding(self):
        max_len = 128

        position = torch.arange(max_len,dtype=torch.float32)
        even_dims = torch.arange(0, self.input_size, 2, dtype=torch.float32)
        angles = position.unsqueeze(1) / (10000 ** (even_dims / self.input_size))

        pe = torch.zeros(max_len, self.input_size)
        pe[:, 0::2] = torch.sin(angles)
        pe[:, 1::2] = torch.cos(angles)
        return pe


    def forward(self, token_id):
        # token ID → 词嵌入 + 位置编码 → dropout → EncoderBlock 1 → EncoderBlock 2 → 有效词元取平均 → Linear(128, 4)
        # token_id: (B, T)
        # valid_mask = True
        valid_mask = token_id != 0
        token_id = self.embb(token_id)
        token_id = token_id + self.sin_PositionalEncoding()[:token_id.shape[1]]
        token_id = self.dropout(token_id)

        x = self.encoder1(token_id, valid_mask)
        x = self.encoder2(x, valid_mask)

#         有效token取平均
        x = x.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        token_sum = x.sum(dim=1)
        token_count = valid_mask.sum(dim=1,keepdim=True)
        pooled = token_sum / token_count

        pooled = self.linear(pooled)
        return pooled

# TODO 把新闻数据接进来，然后写训练入口开始训练





