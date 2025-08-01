import torch
import torch.nn as nn
import math

from layers.decomp import series_decomp_multi
from layers.net import Network
from layers.revin import RevIN


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()

        # Parameters
        seq_len = configs.seq_len   # lookback window L
        pred_len = configs.pred_len # prediction length (96, 192, 336, 720)
        c_in = configs.enc_in       # input channels
        d_model = configs.d_model
        d_score = configs.d_core
        d_ff = configs.d_ff
        decomp_kernel = configs.decomp_kernel
        num_heads = configs.heads
        dropout = configs.dropout

        # Patching
        patch_len = configs.patch_len
        stride = configs.stride
        padding_patch = configs.padding_patch

        # Normalization
        self.revin = configs.revin
        self.revin_layer = RevIN(c_in,affine=True,subtract_last=False)

        # Moving Average
        self.ma_type = configs.ma_type

        self.decomp = series_decomp_multi(decomp_kernel)
        self.net = Network(seq_len, pred_len, d_model, d_score, d_ff, patch_len, stride, num_heads, dropout, padding_patch)

    def forward(self, x):
        # x: [Batch, Input, Channel]

        # Normalization
        if self.revin:
            x = self.revin_layer(x, 'norm')

        if self.ma_type == 'reg':   # If no decomposition, directly pass the input to the network
            x = self.net(x, x)
        else:
            seasonal_init, trend_init = self.decomp(x)
            x = self.net(seasonal_init, trend_init)

        # Denormalization
        if self.revin:
            x = self.revin_layer(x, 'denorm')

        return x