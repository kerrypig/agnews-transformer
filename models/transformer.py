import torch
from torch import nn



# 阅读https://zh.d2l.ai/chapter_attention-mechanisms/transformer.html#fig-transformer 照着写
#
# 整体流程如下：
# 1. 把每个token ID映射成128维向量，同时标记哪些位置是 PAD
# TODO @SHEN tokenID在另一个分支 data-inputs内实现，你来实现后提交pr合并到这个分支然后训练
# 2. 给向量加上固定正弦位置编码，再做输入dropout
# 3. 经过两层双向Transformer Encoder每层4个注意力头，ffn 128 → 512 → 128 bingo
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

# x, valid_mask = None, True
# encoder1 = EncoderBlock(input_size = 128, hidden_size = 512, output_size = 128)
# encoder2 = EncoderBlock(input_size = 128, hidden_size = 512, output_size = 128)
# out = encoder2.forward(encoder1.forward(x, valid_mask), valid_mask)


class classifier(nn.Module):
    def __init__(self, input_size = 128, hidden_size = 512, output_size = 128):
        super(classifier, self).__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size


    def sin_PositionalEncoding(self):

        # TODO @SHEN 写一个不旋转的sin位置编码function，forward需要用



    def forward(self, token_id):
        # TODO @SHEN token ID → 词嵌入 + 位置编码 → dropout → EncoderBlock 1 → EncoderBlock 2 → 有效词元取平均 → Linear(128, 4)
        # token_id: (B, T)
        # valid_mask = True
        valid_mask = token_id != 0


# TODO @SHEN 把新闻数据接进来，然后写训练入口开始训练





