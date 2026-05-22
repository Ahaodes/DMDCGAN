import torch
from torch.utils.data import DataLoader
from configuration import get_config
from data_utils import load_all_data
from trainer import FTACWGANTrainer
from visualization import plot_losses, save_training_time, save_losses
import matplotlib.pyplot as plt
import numpy as np
from DMDCGAN.DMDCGAN import Generator

#### Epoch 300, Batch size 32, lr 5e-5 to 1e-6 in 200 epochs ####

if __name__ == "__main__":
    torch.cuda.manual_seed(42)
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 14
    # 1. 加载配置
    opts = get_config()
    # 2. 加载数据
    train_data, test_data, valid_data = load_all_data(csv_folder=opts.data_path, opts=opts)
    print(f"Training samples: {len(train_data)}, Test samples: {len(test_data)}, Valid samples: {len(valid_data)}")

    train_loader = DataLoader(train_data, batch_size=opts.batch_size, shuffle=True, pin_memory=True)
    test_loader = DataLoader(test_data, batch_size=opts.batch_size, shuffle=False, pin_memory=True)
    print(f"DataLoaders created with batch size {opts.batch_size}")

    # 3. 初始化训练器并训练
    trainer = FTACWGANTrainer(opts, train_loader)
    results = trainer.train_model()  # 包含模型、损失、训练时间

    # 4. 可视化与结果保存
    save_training_time(results["training_time"], opts)
    plot_losses(results["losses"], opts)
    save_losses(results["losses"], opts)

    # 加载配置和模型
    netG = Generator(opts).to(opts.device)

    # 加载训练好的生成器权重
    model_load_path = (f"Model_Weights/GAN_Models/Generator/model_epoch_{opts.epoch_num}.pth")
    netG.load_state_dict(torch.load(model_load_path, map_location=opts.device))
    netG.eval()

    # 生成样本
    num_samples = 10
    noise = torch.randn(num_samples, opts.nz).to(opts.device)  # 随机噪声
    labels = torch.randint(0, opts.num_classes, (num_samples,)).to(opts.device)  # 随机标签
    with torch.no_grad():  # 关闭梯度计算，加快速度
        fake_data = netG(noise, labels)  # 输出形状：(batch_size, 1, 1024)

    # 转换为numpy并可视化
    fake_data = fake_data.cpu().numpy()
    seq_length = fake_data.shape[2]
    time_steps = np.arange(seq_length)  # 时间步

    # 绘制每个生成样本
    plt.figure(figsize=(12, 24))
    for i in range(num_samples):
        plt.subplot(num_samples, 1, i + 1)
        plt.plot(time_steps, fake_data[i, 0, :])  # 取第i个样本的第0个通道（唯一通道）
        plt.title(f"Generated Sample {i + 1} (Label: {labels[i].item()})")
        plt.xlabel("Time Step")
        plt.ylabel("Value")
    plt.tight_layout()
    plt.show()