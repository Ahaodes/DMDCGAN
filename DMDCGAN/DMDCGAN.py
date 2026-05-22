# DMDCGAN.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from configuration import get_config
from FourierUnit1D import FourierUnit1D
from MutualCrossAttentionFusion import MutualCrossAttentionFusion
from ECAAttention import ECAAttention
from TCNBlock import TCNBlock,FCNBlock
import time

class TransposeBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=4, stride=2, padding=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

############################### Generator ###################################
class Generator(nn.Module):
    def __init__(self, opts):
        super().__init__()
        self.num_classes = opts.num_classes
        self.embed_size = opts.embed_size
        self.nz_size = opts.nz + opts.embed_size
        # 标签嵌入以创建类别条件
        self.label_emb = nn.Embedding(self.num_classes, self.embed_size *2)
        self.linear = nn.Linear(self.embed_size * 2 , self.embed_size)
        self.sequence1 = nn.Sequential(
            TransposeBlock(self.nz_size,1024,32,1,0),
            TransposeBlock(1024, 512), # 输出：(batch_size, 512, 64)
            ECAAttention(3),
            TransposeBlock(512, 256),  # 输出：(batch_size, 256, 128)
            TransposeBlock(256, 128),  # 输出：(batch_size, 128, 256)
            ECAAttention(3),
            TransposeBlock(128, 64),  # 输出：(batch_size, 64, 512)
            TransposeBlock(64, 32), # 输出：(batch_size, 32, 1024)
            ECAAttention(3),
            nn.Conv1d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True)
        )
        self.fourier = nn.Sequential(
            FourierUnit1D(32, 32),
            nn.Conv1d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True)
        )
        self.sequence2 = nn.Sequential(
            nn.Conv1d(32, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.Conv1d(16, 1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Tanh()
        )
    def forward(self, z, labels):
        label_embed = self.linear(self.label_emb(labels))  # (batch_size, embed_size)
        noise = torch.cat([z,label_embed],1)  # (batch_size, nz + embed_size)
        x = self.sequence1(noise.unsqueeze(2))
        xf = self.fourier(x)
        x = self.sequence2(x+xf)
        return x
############################ DiscriminatorTCN ###############################
class Discriminator(nn.Module):
    def __init__(self, opts):
        super().__init__()
        self.opts = opts
        self.dropout = opts.dropout
        self.num_classes = opts.num_classes
        self.channels = opts.channels
        self.kernel_size = opts.kernel_size # 9

        self.initial_conv = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(0.2, inplace=True), # 输出(batch_size, channels, seq_len/2)
            nn.Conv1d(16, self.channels , kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(self.channels ),
            nn.LeakyReLU(0.2, inplace=True), # 输出(batch_size, channels*4, seq_len/4)
        )
        self.TCNBlocks = TCNBlock(self.channels , [self.channels ] * 9, self.kernel_size, self.dropout)
        self.FCNBlocks = FCNBlock(self.channels , [self.channels ] * 9, self.kernel_size, self.dropout)

        self.ECA = ECAAttention(kernel_size=3)
        self.MCAF = MutualCrossAttentionFusion(self.channels ,256)
        self.flatten = nn.AdaptiveAvgPool1d(9)

        # 投影头
        self.proj_head = nn.Sequential(
            nn.Linear(self.channels * 9, self.channels * 16),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(self.channels * 16, self.channels * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(self.channels * 8, self.channels * 4)
        )
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(self.channels * 4, self.channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(self.dropout),
            nn.Linear(self.channels * 2, self.num_classes)
        )
        # 判别头
        self.adv_output = nn.Sequential(
            nn.Linear(self.channels  * 9 , self.channels * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(self.dropout),
            nn.Linear(self.channels * 8, self.channels * 4),
            nn.LeakyReLU(0.2,inplace=True),
            nn.Dropout(self.dropout),
            nn.Linear(self.channels * 4, 1)
        )

    def forward(self, x):

        x_initial = self.initial_conv(x)

        x_t = self.TCNBlocks(x_initial)
        x_t = self.ECA(x_t)
        x_t_out = self.flatten(x_t).reshape(x_t.size(0), -1)

        x_f = self.FCNBlocks(x_initial)
        x_f = self.ECA(x_f)
        x_f_out = self.flatten(x_f).reshape(x_f.size(0), -1)

        x_fuse = self.MCAF(x_t,x_f)
        # x_fuse = x_f + x_t
        x_fuse_out = self.flatten(x_fuse).reshape(x_fuse.size(0), -1)

        # 投影输出
        proj_t = self.proj_head(x_t_out)
        proj_f = self.proj_head(x_f_out)
        proj_fuse = self.proj_head(x_fuse_out)
        # 对抗输出
        d_out = self.adv_output(x_fuse_out)
        # 分类输出
        cls_out = self.classifier(proj_fuse)

        return d_out, cls_out, proj_fuse, proj_t, proj_f

def count_parameters(model):
    params = [p.numel() for p in model.parameters() if p.requires_grad]
    for item in params:
        print(f'{item:>6}')
    print(f'______\n{sum(params):>6}')

if __name__ == "__main__":
    opts = get_config()
    # 测试Generator和Discriminator
    print(opts.device)
    netG = Generator(opts).to(opts.device)
    netD = Discriminator(opts).to(opts.device)

    noise = torch.randn(opts.batch_size, opts.nz).to(opts.device)
    labels = torch.randint(0, opts.num_classes, (opts.batch_size,)).to(opts.device)

    print("Noise shape:", noise.shape)
    print("Labels shape:", labels.shape)
    print(netG)
    print(netD)
    count_parameters(netD)
    start = time.time()

    fake_data = netG(noise, labels) # (batch_size, 1, seq_length)
    print("Generated data shape:", fake_data.shape)

    validity, label_pred, proj,_,_= netD(fake_data)
    print(f"耗时: {time.time() - start:.4f}s")
    print("Discriminator validity shape:", validity.shape)
    print("Discriminator label prediction shape:", label_pred.shape)
    print("Discriminator projection shape:", proj.shape)





