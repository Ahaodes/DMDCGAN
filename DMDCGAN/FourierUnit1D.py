import torch
import torch.nn as nn

class FourierUnit1D(nn.Module):
    def __init__(self, in_channels, out_channels, groups=1):
        super(FourierUnit1D, self).__init__()
        self.groups = groups
        self.out_channels = out_channels  # 保存输出通道数，用于显式维度计算
        self.conv_layer = nn.Conv1d(
            in_channels=in_channels * 2,
            out_channels=out_channels * 2,
            kernel_size=1,
            stride=1,
            padding=0,
            groups=self.groups,
            bias=False
        )
        self.isn = nn.BatchNorm1d(out_channels * 2, affine=True)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        batch, c, seq_len = x.size()
        # 时间域转频率域
        ffted = torch.fft.rfft(x, dim=-1, norm='ortho')  # 形状: (batch, c, freq_len)
        freq_len = ffted.size(-1)  # 获取频率长度

        # 分离实部和虚部并拼接
        x_fft_real = torch.unsqueeze(torch.real(ffted), dim=-1)  # (batch, c, freq_len, 1)
        x_fft_imag = torch.unsqueeze(torch.imag(ffted), dim=-1)  # (batch, c, freq_len, 1)
        ffted = torch.cat((x_fft_real, x_fft_imag), dim=-1)  # (batch, c, freq_len, 2)

        # 调整维度适配1D卷积
        ffted = ffted.permute(0, 1, 3, 2).contiguous()  # (batch, c, 2, freq_len)
        ffted = ffted.view(batch, c * 2, freq_len)  # (batch, c*2, freq_len)

        # 频域特征处理
        ffted = self.conv_layer(ffted)  # (batch, out_channels*2, freq_len)
        ffted = self.relu(self.isn(ffted))

        # 频率域转时间域
        ffted = ffted.view(batch, self.out_channels, 2, freq_len)  # 用保存的out_channels显式拆分
        ffted = ffted.permute(0, 1, 3, 2).contiguous()  # (batch, out_channels, freq_len, 2)
        ffted = torch.view_as_complex(ffted)  # 转换为复数张量: (batch, out_channels, freq_len)
        # 逆傅里叶变换，确保输出长度与输入一致
        output = torch.fft.irfft(ffted, n=seq_len, dim=-1, norm='ortho')  # (batch, out_channels, seq_len)
        return output

if __name__ == "__main__":
    # 测试FourierUnit1D模块
    batch_size = 32
    in_channels = 1
    out_channels = 1
    seq_length = 1024

    model = FourierUnit1D(in_channels, out_channels)
    input_tensor = torch.randn(batch_size, in_channels, seq_length)
    output_tensor,_ = model(input_tensor)
    print("Model structure:\n", model)
    print("Input shape:", input_tensor.shape)  # 应该是 (4, 3, 16)
    print("Output shape:", output_tensor.shape)  # 应该是 (4, 5, 16)