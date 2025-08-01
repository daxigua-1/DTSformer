import torch
from torch import nn
import torch.nn.functional as F
from layers.attention import Attention
from layers.mlp import FuseMixer


class Network(nn.Module):
    def __init__(self, seq_len, pred_len, d_model, d_core, d_ff, patch_len, stride, num_heads, dropout, padding_patch):
        super(Network, self).__init__()

        # Parameters
        self.pred_len = pred_len

        # Non-linear Stream
        # Patching
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch = padding_patch
        self.dim = patch_len * patch_len
        self.patch_num = (seq_len - patch_len) // stride + 1
        if padding_patch == 'end':  # can be modified to general case
            self.padding_patch_layer = nn.ReplicationPad1d((0, stride))
            self.patch_num += 1

        # Patch Embedding
        self.attention = Attention(self.patch_num, num_heads, dropout)

        # Flatten Head
        self.flatten1 = nn.Flatten(start_dim=-2)
        self.fc3 = nn.Linear(self.patch_num * patch_len, pred_len * 2)
        self.gelu4 = nn.GELU()
        self.fc4 = nn.Linear(pred_len * 2, pred_len)

        self.embedding = nn.Linear(seq_len, d_model)
        self.mlp = FuseMixer(d_model, d_core)
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.0)
        self.projection = nn.Linear(d_model, pred_len)

        # Streams Concatination
        self.fc6 = nn.Linear(pred_len * 2, pred_len)

    def forward(self, s, t):
        # x: [Batch, Input, Channel]
        # s - seasonality
        # t - trend
        s = s.permute(0, 2, 1)  # to [Batch, Channel, Input]
        t = t.permute(0, 2, 1)  # to [Batch, Channel, Input]
        t = self.embedding(t)  # (B,C,D)

        # Channel split for channel independence
        B = s.shape[0]  # Batch size
        C = s.shape[1]  # Channel size
        I = s.shape[2]  # Input size
        # t = torch.reshape(t, (B * C, I))  # [Batch and Channel, Input]

        # Non-linear Stream
        # Patching
        if self.padding_patch == 'end':
            s = self.padding_patch_layer(s)
        s = s.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        s = torch.reshape(s, (B * C, -1, self.patch_len))  # [Batch and Channel, d_model]
        # s: [Batch and Channel, Patch_num, Patch_len]
        s = self.attention(s)

        # Flatten Head
        s = self.flatten1(s)
        s = self.fc3(s)
        s = self.gelu4(s)
        s = self.fc4(s)  # (B*C,pred_len)
        s = torch.reshape(s, (B, C, self.pred_len))  # [Batch, Channel, Output]

        new_t, _ = self.mlp(t)  # (B,C,D)
        t = t + new_t
        # mlp分支:卷积形式的前馈网络
        y = t = self.norm1(t)
        y = self.dropout(F.gelu(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        y = self.norm2(t + y)  # (B,C,D)
        y = self.projection(y)  # (B,C,pred_len)

        # Streams Concatination
        x = torch.cat((s, y), dim=-1)
        x = self.fc6(x)
        x = x.permute(0, 2, 1)  # to [Batch, Output, Channel]

        return x


