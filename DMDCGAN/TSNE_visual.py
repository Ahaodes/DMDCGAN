import os
import torch
from DMDCGAN import Discriminator, Generator
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import numpy as np
from matplotlib.colors import ListedColormap
from configuration import get_config
from data_utils import load_all_data
from torch.utils.data import DataLoader

def extract_features(opts, netG, netD, dataloader):
    """提取真实样本和生成样本的特征用于可视化"""
    num_samples = opts.TSNE_num_samples
    netG.eval()
    netD.eval()

    real_features = []
    fake_features = []
    real_labels = []
    fake_labels = []

    with torch.no_grad():
        # 收集真实样本特征（保持不变）
        count = 0
        for real_data, labels in dataloader:
            if count >= num_samples:
                break
            batch_size = real_data.size(0)
            if count + batch_size > num_samples:
                batch_size = num_samples - count
                real_data = real_data[:batch_size]
                labels = labels[:batch_size]

            real_data = real_data.to(opts.device)
            _, _, proj_fuse_real,_,_ = netD(real_data)
            real_features.append(proj_fuse_real.cpu().numpy())
            real_labels.append(labels.numpy())
            count += batch_size

        # 生成均衡的假样本（按类别固定数量生成）
        num_classes = opts.num_classes
        # 计算每个类别需要生成的样本数（确保整除，总样本数调整为类别数的整数倍）
        samples_per_class = num_samples // num_classes
        total_fake_samples = samples_per_class * num_classes  # 实际生成的总样本数

        for cls in range(num_classes):  # 为每个类别生成固定数量样本
            count_cls = 0
            while count_cls < samples_per_class:
                # 计算当前批次大小（不超过剩余需要生成的数量）
                batch_size = min(samples_per_class - count_cls, opts.batch_size)
                # 生成噪声
                noise = torch.randn(batch_size, opts.nz, device=opts.device)
                # 固定标签为当前类别
                labels = torch.full((batch_size,), cls, device=opts.device, dtype=torch.long)
                # 生成对应类别的假样本
                fake_data = netG(noise, labels)
                # 提取特征
                _, _,  proj_fuse_fake,_,_ = netD(fake_data)
                # 收集特征和标签
                fake_features.append(proj_fuse_fake.cpu().numpy())
                fake_labels.append(labels.cpu().numpy())
                count_cls += batch_size

    # 拼接特征和标签
    real_features = np.concatenate(real_features, axis=0)
    fake_features = np.concatenate(fake_features, axis=0)
    real_labels = np.concatenate(real_labels, axis=0)
    fake_labels = np.concatenate(fake_labels, axis=0)

    return real_features, fake_features, real_labels, fake_labels


def plot_tsne1(opts, epoch, real_features, fake_features, real_labels, fake_labels):
    """绘制t-SNE可视化结果"""
    os.makedirs(opts.TSNE_save_path, exist_ok=True)

    # 合并特征用于t-SNE（加速计算）
    all_features = np.concatenate([real_features, fake_features], axis=0)
    all_labels = np.concatenate([real_labels, fake_labels], axis=0)
    is_real = np.concatenate([np.ones(len(real_features)), np.zeros(len(fake_features))])  # 区分真实/生成样本
    # pca = PCA(n_components=30).fit_transform(all_features)
    # 执行t-SNE降维
    tsne = TSNE(
        n_components=2,  # 降维到2D
        perplexity=30,  # 困惑度，可根据样本量调整（5-50）
        learning_rate=150,
        max_iter=2000,
        random_state=42
    )
    all_embeddings = tsne.fit_transform(all_features)

    # 分离真实和生成样本的嵌入结果
    real_embeds = all_embeddings[is_real == 1]
    fake_embeds = all_embeddings[is_real == 0]
    real_labels = all_labels[is_real == 1]
    fake_labels = all_labels[is_real == 0]

    # 绘图
    plt.figure(figsize=(10, 9))
    num_classes = opts.num_classes
    cmap = ListedColormap(plt.cm.tab10(np.linspace(0, 1, num_classes)))  # 10类颜色映射

    # 绘制真实样本
    for cls in range(num_classes):
        mask = real_labels == cls
        plt.scatter(
            real_embeds[mask, 0],
            real_embeds[mask, 1],
            c=[cmap(cls)],
            label=f"Real Class {cls}",
            alpha=0.6,
            s=30,
            marker='o'
        )

    # 绘制生成样本
    for cls in range(num_classes):
        mask = fake_labels == cls
        plt.scatter(
            fake_embeds[mask, 0],
            fake_embeds[mask, 1],
            c=[cmap(cls)],
            label=f"Fake Class {cls}",
            alpha=0.6,
            s=30,
            marker='x'
        )

    plt.title(f"t-SNE Visualization Proj (Epoch {epoch})", fontsize=14)
    plt.legend(bbox_to_anchor=(1, 1), loc='upper right', fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(f"{opts.TSNE_save_path}/tsne_epoch_proj_{epoch}.png", dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == '__main__':
    opts = get_config()
    train_data, test_data, valid_data = load_all_data(csv_folder=opts.data_path, opts=opts)
    train_loader = DataLoader(train_data, batch_size=opts.batch_size, shuffle=True, pin_memory=True)
    test_loader = DataLoader(test_data, batch_size=opts.batch_size, shuffle=False)
    print(f"DataLoaders created with batch size {opts.batch_size}")
    print(f"Training samples: {len(train_data)}, Test samples: {len(test_data)}, Valid samples: {len(valid_data)}")
    netG = Generator(opts).to(opts.device)
    netD = Discriminator(opts).to(opts.device)
    # 加载训练好的生成器权重
    Gmodel_load_path = (f"Model_Weights/GAN_Models/Generator/model_epoch_{opts.epoch_num}.pth")
    Dmodel_load_path = (f"Model_Weights/GAN_Models/Discriminator/model_epoch_{opts.epoch_num}.pth")

    netG.load_state_dict(torch.load(Gmodel_load_path, map_location=opts.device))
    netD.load_state_dict(torch.load(Dmodel_load_path, map_location=opts.device))

    print(f"Generating t-SNE visualization for epoch {opts.epoch_num}...")
    real_feat, fake_feat, real_lbl, fake_lbl = extract_features(opts,netG,netD,train_loader)  # 各取1000个样本
    plot_tsne1(opts, opts.epoch_num,real_feat, fake_feat, real_lbl, fake_lbl)
    print(f"Epoch {opts.epoch_num} t-SNE visualization completed.")