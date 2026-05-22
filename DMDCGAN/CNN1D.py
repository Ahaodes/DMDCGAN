import torch
import torch.nn as nn

# 定义CNN-1D模型
class CNN1D(nn.Module):
    def __init__(self, conv_archs, num_classes, batch_size, input_channels=1):
        super(CNN1D, self).__init__()
        self.batch_size = batch_size
        self.linearin =conv_archs[-1][1]
        # print(f"Linear input features: {self.linearin}")
        self.conv_arch = conv_archs
        self.input_channels = input_channels
        self.features = self.make_layers()
        self.avgpool = nn.AdaptiveAvgPool1d(9)
        self.classifier = nn.Sequential(
            nn.Linear(self.linearin * 9, 500),
            nn.ReLU(inplace=True),
            nn.Dropout()
        )
        self.out = nn.Linear(500, num_classes)
    # CNN卷积池化结构
    def make_layers(self):
        layers = []
        for (num_convs, out_channels) in self.conv_arch:
            for _ in range(num_convs):
                layers.append(nn.Conv1d(self.input_channels, out_channels, kernel_size=3, padding=1))
                layers.append(nn.ReLU(inplace=True))
                self.input_channels = out_channels
            layers.append(nn.MaxPool1d(kernel_size=2, stride=2))
        return nn.Sequential(*layers)

    def forward(self,input_seq): # torch.Size([32,1,1024])
        features = self.features(input_seq)
        x = self.avgpool(features)
        flatten = x.view(self.batch_size, -1)
        proj = self.classifier(flatten)
        output = self.out(proj)
        return output, proj

if __name__ == "__main__":
    # 定义模型参数
    batch_size = 32
    input_channels = 1
    num_classes = 10
    conv_arch = ((1, 64), (1, 128), (2, 256), (2, 512), (2, 512))  # vgg11
    # conv_arch = ((2, 64), (2, 128), (2 , 256), (2, 512), (2, 512))  # vgg13
    # conv_arch = ((2, 64), (2, 128), (3, 256), (3, 512), (3, 512))  # vgg16
    # conv_arch = ((2, 64), (2, 128), (4, 256), (4, 512), (4, 512))  # vgg19
    model = CNN1D(conv_arch, num_classes=num_classes, batch_size=batch_size, input_channels=input_channels)
    input_seq = torch.randn(32,1, 1024)
    output,proj = model(input_seq)
    print(output.shape,proj.shape)