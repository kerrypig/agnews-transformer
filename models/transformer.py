import torch
from torch import nn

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
    def __init__(self, input_size = 128, hidden_size = 512, output_size = 128, dropout = 0.1):
        super(EncoderBlock, self).__init__()
        self.attention = nn.MultiheadAttention(embed_dim = input_size, num_heads = 8, dropout = dropout, batch_first = True)
        self.add1 = AddNorm(normalized_shape = input_size, dropout = dropout)
        self.ffn = PositionWiseFFN(input_size = input_size, hidden_size = hidden_size, output_size = output_size)
        self.add2 = AddNorm(normalized_shape = hidden_size, dropout = dropout)
    def forward(self, x, valid_mask):
        attention_output = self.attention(x, x, x, valid_mask)
        return attention_output
