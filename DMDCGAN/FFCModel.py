import torch
import torch.nn as nn
from FourierUnit1D import FourierUnit1D

class Freq_Fusion(nn.Module):
    def __init__(self,dim,kernel_size=[1,3,5,7],se_ratio=4,local_size=8,scale_ratio=2,spilt_num=4):
        super(Freq_Fusion, self).__init__()
        self.dim = dim
        self.c_down_ratio = se_ratio
        self.size = local_size
        self.dim_sp = dim*scale_ratio//spilt_num
        self.conv_init_1 = nn.Sequential(  # PW
            nn.Conv1d(dim, dim, 1),
            nn.GELU()
        )
        self.conv_init_2 = nn.Sequential(  # DW
            nn.Conv1d(dim, dim, 1),
            nn.GELU()
        )
        self.conv_mid = nn.Sequential(
            nn.Conv1d(dim*2, dim, 1),
            nn.GELU()
        )
        self.FFC = FourierUnit1D(self.dim*2, self.dim*2)

        self.bn = torch.nn.BatchNorm1d(dim*2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x_1, x_2 = torch.split(x, self.dim, dim=1)
        x_1 = self.conv_init_1(x_1)
        x_2 = self.conv_init_2(x_2)
        x0 = torch.cat([x_1, x_2], dim=1)
        x = self.FFC(x0) + x0
        x = self.relu(self.bn(x))

        return x
if __name__ == '__main__':
    x = torch.randn(32, 64, 128)
    model = Freq_Fusion(64)
    y = model(x)
    print(y.shape)
