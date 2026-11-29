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

    # 改完了
    def __init__(self, input_size = 128, hidden_size = 512, output_size = 128, dropout = 0.1):
        super(EncoderBlock, self).__init__()
        self.attention = nn.MultiheadAttention(embed_dim = input_size,
                                               num_heads = 4,
                                               dropout = dropout,
                                               batch_first = True)

        self.add1 = AddNorm(normalized_shape = input_size,
                            dropout = dropout)

        self.ffn = PositionWiseFFN(input_size = input_size,
                                   hidden_size = hidden_size,
                                   output_size = output_size)

        self.add2 = AddNorm(normalized_shape = output_size,
                            dropout = dropout)
    def forward(self, x, valid_mask):
        attention_output, w = self.attention(x, x, x, key_padding_mask=~valid_mask)

        h = self.add1(x, attention_output)
        h2 = self.add2(h, self.ffn(h))
        return h2

# x, valid_mask = None, True
# encoder1 = EncoderBlock(input_size = 128, hidden_size = 512, output_size = 128)
# encoder2 = EncoderBlock(input_size = 128, hidden_size = 512, output_size = 128)
# out = encoder2.forward(encoder1.forward(x, valid_mask), valid_mask)


class classifier(nn.Module):
    def __init__(self, input_size = 128, hidden_size = 512, output_size = 128):
        super(classifier, self).__init__()

        # 提前定义维度
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size

        self.encoder1 = EncoderBlock(input_size = input_size,
                                     hidden_size = hidden_size,
                                     output_size = output_size)

        # 将后面foward用到的参数提前声明，不用每次重新计算,减少冗余
        # 改了input size = output_size
        self.encoder2 = EncoderBlock(input_size = output_size,
                                     hidden_size = hidden_size,
                                     output_size = output_size)
        # 添加了Embedding
        self.embedding = nn.Embedding(num_embeddings=20000,
                                      embedding_dim=self.input_size,
                                      padding_idx=0)

        # 移动dropout定义位置减少冗余
        self.dropout = nn.Dropout(p=0.1)

        # 保存固定位置编码，不参与训练且随模型移动到GPU
        self.register_buffer("pe", self.sin_PositionalEncoding())
        # 添加最后的分类层
        self.linear = nn.Linear(self.output_size, 4)

        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size


    # TODO @SHEN 写一个不旋转的sin位置编码function，forward需要用 => 已完成
    def sin_PositionalEncoding(self):
        max_len = 128

        # 固定 sin/cos 位置编码
        position = torch.arange(max_len, dtype=torch.float32)
        # 增加一个维度，使运算成立(128,) -> (128, 1)
        position = position.unsqueeze(1)

        even_dims = torch.arange(0, self.input_size, 2, dtype=torch.float32)
        angles = position / (10000 ** (even_dims / self.input_size))

        # 生成固定的sin/cos位置编码
        pe = torch.zeros(max_len, self.input_size)
        pe[:, 0::2] = torch.sin(angles)
        pe[:, 1::2] = torch.cos(angles)

        return pe



    def forward(self, token_id):
        # TODO @SHEN token ID → 词嵌入 + 位置编码 → dropout → EncoderBlock 1 → EncoderBlock 2 → 有效词元取平均 → Linear(128, 4)
        # TODO ↑ 基本完成
        # token_id: (B, T)
        # shape[1] 是 T，shape[0] 是 batch size
        # valid_mask = True
        valid_mask = token_id != 0

        # 使用已经初始化的 embedding (B, T) -> (B, T, 128)
        token_id = self.embedding(token_id)

        # 使用前面保存的 self.pe
        token_id = token_id + self.pe[:token_id.shape[1]]

        # 使用已经初始化的 dropout
        token_id = self.dropout(token_id)

        x = self.encoder1(token_id, valid_mask)
        x = self.encoder2(x, valid_mask)

        # 清空无效token的特征
        mask = valid_mask.unsqueeze(-1)
        x = x * mask
        # 然后对有效token取平均
        token_sum = x.sum(dim=1)
        token_count = mask.sum(dim=1)
        x = token_sum / token_count.clamp(min=1)

        # 输出四个类别的分数
        x = self.linear(x)
        return x



# TODO @SHEN tokenID在另一个分支 data-inputs内实现，你来实现后提交pr合并到这个分支然后训练
# TODO @SHEN 把新闻数据接进来，然后写训练入口开始训练





