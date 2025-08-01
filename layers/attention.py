import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class Attention(nn.Module):
    def __init__(self, dim, num_heads, dropout, bias=False):
        super(Attention, self).__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))  # 是可训练的缩放因子

        # 用 1x1 卷积生成 Query, Key, Value
        self.qkv = nn.Conv1d(dim, dim * 3, kernel_size=1, bias=bias)
        # 通过深度可分卷积进一步提取时序信息
        self.qkv_dwconv = nn.Conv1d(dim * 3, dim * 3, kernel_size=3, padding=1, groups=dim * 3, bias=bias)

        self.project_out = nn.Conv1d(dim, dim, kernel_size=1, bias=bias)
        self.fc = nn.Conv1d(3 * num_heads, 9, kernel_size=1, bias=True)
        self.dep_conv = nn.Conv1d(9 * dim // num_heads, dim, kernel_size=3, padding=1, groups=dim // num_heads, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, return_attn=False):
        # 输入x形状: (B*C, patch_num, patch_len)

        # 全局注意力分支
        qkv = self.qkv_dwconv(self.qkv(x))  # (B*C, 3*patch_num, patch_len)

        # global SA
        q, k, v = qkv.chunk(3, dim=1)  # 各(B*C, patch_num, patch_len)

        # 多头划分
        q = rearrange(q, 'b (head c) l -> b head c l', head=self.num_heads)
        k = rearrange(k, 'b (head c) l -> b head c l', head=self.num_heads)
        v = rearrange(v, 'b (head c) l -> b head c l', head=self.num_heads)

        # 注意力计算
        # scale = (q.shape[-1] ** -0.5)
        # attn = (q @ k.transpose(-2, -1)) * scale
        attn = (q @ k.transpose(-2, -1)) * self.temperature  # (B*C, head, patch_len, patch_len)
        attn = attn.softmax(dim=-1)

        out = (attn @ v)  # (B*C, head, patch_num, patch_len)
        out = rearrange(out, 'b head c l -> b (head c) l')  # (B*C, patch_num, patch_len)
        out = self.project_out(out)  # (B*C, patch_num, patch_len)
        out = self.dropout(out)

        # 局部卷积分支
        f_conv = qkv.permute(0, 2, 1)  # (B*C, patch_len, 3*patch_num)
        f_all = f_conv.reshape(f_conv.shape[0], -1, 3 * self.num_heads)  # (B*C, patch_len, 3*head)
        f_all = f_all.permute(0, 2, 1)  # (B*C, 3*head, patch_len)
        # 重新排列 qkv，用于卷积提取 patch 局部特征(fc 压缩为 9 个通道后，用可分卷积 dep_conv 抽取时序局部特征)
        f_all = self.fc(f_all)  # (B*C, 9, patch_len)
        f_all = f_all.reshape(f_conv.shape[0], 9 * self.dim // self.num_heads, -1)  # (B*C,9*patch_num//head,patch_len)
        out_conv = self.dep_conv(f_all)  # (B*C, patch_num, patch_len)
        out_conv = self.dropout(out_conv)

        # 合并分支(融合全局注意力和局部卷积信息)
        output = out + out_conv
        return output.permute(0, 2, 1)  # 恢复形状:(B*C, patch_num, patch_len)
