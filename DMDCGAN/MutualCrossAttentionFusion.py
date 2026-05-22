import torch
import torch.nn as nn
import torch.nn.functional as F


class MutualCrossAttentionFusion(nn.Module):
    def __init__(self, in_channels, d_model=128):
        super().__init__()
        self.d_model = d_model
        self.scale = self.d_model ** -0.5
        self.proj_qkv = nn.Conv1d(in_channels, 3 * d_model, kernel_size=1, bias=False)
        # 输出投影
        self.out_proj = nn.Conv1d(d_model, in_channels, kernel_size=1, bias=True)
        # 归一化层
        self.norm = nn.BatchNorm1d(d_model)
    def forward(self, t_feat, f_feat):
        # 输入形状: (batch, channel, length)
        batch, _, length = t_feat.shape
        t_qkv = self.proj_qkv(t_feat).chunk(3, dim=1)  # (batch, d_model, length) ×3
        f_qkv = self.proj_qkv(f_feat).chunk(3, dim=1)  # (batch, d_model, length) ×3
        def attn(q, k, v):
            # 调整维度为(batch, length, d_model)以适应bmm
            q = q.transpose(1, 2)  # (batch, length, d_model)
            k = k.transpose(1, 2)  # (batch, length, d_model)
            v = v.transpose(1, 2)  # (batch, length, d_model)
            # 计算注意力分数
            scores = torch.bmm(q, k.transpose(1, 2)) * self.scale  # (batch, length, length)
            attn_weights = F.softmax(scores, dim=-1)
            # 加权求和
            out = torch.bmm(attn_weights, v)  # (batch, length, d_model)
            out = out.transpose(1, 2)
            out = self.norm(out)
            return out
        # 双向注意力
        t_out = attn(t_qkv[0], f_qkv[1], f_qkv[2])
        f_out = attn(f_qkv[0], t_qkv[1], t_qkv[2])
        # 融合输出
        return self.out_proj(t_out + f_out)
# 测试代码
if __name__ == "__main__":
    import time

    # 测试配置
    batch, channel, length = 32, 32, 1024
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 随机输入特征
    t_feat = torch.randn(batch, channel, length, device=device)
    f_feat = torch.randn(batch, channel, length, device=device)

    # 初始化模型（单头注意力，不需要num_heads参数）
    model = MutualCrossAttentionFusion(in_channels=channel, d_model=32).to(device)

    start = time.time()
    for _ in range(157):
        with torch.no_grad():
            out = model(t_feat, f_feat)
    torch.cuda.synchronize() if device.type == 'cuda' else None
    print(f"耗时: {time.time() - start:.4f}s")
    print(out.shape)