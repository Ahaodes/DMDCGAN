import os
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, ConcatDataset
from torch.utils.data import DataLoader
import glob
from configuration import get_config
import matplotlib.pyplot as plt

class SingleCSVDataset(Dataset):
    def __init__(self, file_path, opts, num_train_samples, num_test_samples, num_valid_samples):
        self.file_path = file_path
        self.opts = opts
        self.num_train_samples = num_train_samples
        self.num_test_samples = num_test_samples
        self.num_valid_samples = num_valid_samples

        # 获取文件名作为标签映射的键
        filename = os.path.splitext(os.path.basename(file_path))[0].replace("_Sensor1", "")
        # 映射文件名到标签
        label = opts.label_mapping.get(filename, -1)
        if label == -1:
            raise ValueError(f"Label not found for filename: {filename}")
        # 读取CSV文件并预处理数据
        df = pd.read_csv(file_path, header=None)
        values = df.to_numpy().flatten().astype(np.float32)
        # 归一化到[-1, 1]
        self.min_val = np.min(values)
        self.max_val = np.max(values)
        values = 2 * (values - self.min_val) / (self.max_val - self.min_val + 1e-8) - 1
        # 转换为PyTorch张量
        self.data = torch.tensor(values, dtype=torch.float32)
        # 创建序列，使用指定的序列长度和步幅
        sequences = self._create_sequences(self.data, opts.seq_len, stride=opts.seq_len // opts.stride_divisor)
        # print(f"Number of sequences in {file_path}: {len(sequences)}")
        # 设置随机种子，打乱序列顺序
        if torch.cuda.is_available():
            torch.cuda.manual_seed(42)
        random.seed(42)
        random.shuffle(sequences)
        # 确保有足够的样本用于训练和测试
        if len(sequences) < self.num_train_samples + self.num_test_samples + self.num_valid_samples:
            raise ValueError(
                f"Not enough samples in {file_path}. Required: {self.num_train_samples + self.num_test_samples + self.num_valid_samples}, Found: {len(sequences)}")
        # 划分训练、测试和验证集

        self.train_end_idx = self.num_train_samples
        self.test_end_idx = self.train_end_idx + self.num_test_samples
        self.valid_end_idx = self.test_end_idx + self.num_valid_samples

        self.train_sequences = sequences[:self.train_end_idx]
        self.test_sequences = sequences[self.train_end_idx:self.test_end_idx]
        self.valid_sequences = sequences[self.test_end_idx:self.valid_end_idx]
        self.label = torch.tensor(label, dtype=torch.long)

    def _create_sequences(self, data, seq_len, stride=None):
        if stride is None:
            stride = seq_len  # Non-overlapping by default
        sequences = [data[i: i + seq_len] for i in range(0, len(data) - seq_len, stride)]
        return sequences

    def __len__(self):
        return len(self.train_sequences) + len(self.test_sequences)

    def __getitem__(self, idx):
        if idx < self.train_end_idx:
            sequence = self.train_sequences[idx].unsqueeze(0)  # Training sample
        elif self.test_end_idx > idx >= self.train_end_idx:
            sequence = self.test_sequences[idx - self.train_end_idx].unsqueeze(0)  # Testing sample
        else:
            sequence = self.valid_sequences[idx - self.test_end_idx].unsqueeze(0)   # Validation sample
        return sequence, self.label

class CombinedDataset(Dataset):
    def __init__(self, real_dataset, generator, opts, fake_per_class):
        self.opts = opts
        self.generator = generator

        # 按标签分组真实样本
        label_to_samples = {i: [] for i in range(opts.num_classes)}

        for sample, label in real_dataset:
            label_to_samples[label.item()].append((sample, label))

        # 从每个类别中选择指定数量的真实样本
        self.real_data = []
        for label in range(opts.num_classes):
            if label == 0:
                real_per_class_adjusted = opts.normal_real_per_class
            else:
                real_per_class_adjusted = opts.faulty_real_per_class
            samples = label_to_samples[label][:real_per_class_adjusted]
            self.real_data.extend(samples)  #将样本存储到real_data列表中

        # 生成假样本
        self.fake_data = []
        if generator is not None and fake_per_class > 0:
            for label in range(opts.num_classes):
                if label == 0:
                    continue
                for _ in range(fake_per_class):
                    noise = torch.randn(1, opts.nz, device=opts.device)
                    label_tensor = torch.tensor([label], dtype=torch.long, device=opts.device)

                    with torch.no_grad():
                        generated = self.generator(noise, label_tensor).cpu().numpy().flatten()
                    sequence_tensor = torch.tensor(generated, dtype=torch.float32).unsqueeze(0)
                    self.fake_data.append((sequence_tensor, torch.tensor(label)))

        # 合并真实和生成的数据
        self.all_data = self.real_data + self.fake_data

    def __len__(self):
        return len(self.all_data)

    def __getitem__(self, idx):
        return self.all_data[idx]

# 加载所有数据集并划分训练、测试和验证集（用于训练）
def load_all_data(csv_folder, opts):
    csv_files = [os.path.join(csv_folder, f) for f in os.listdir(csv_folder) if f.endswith(".csv")]
    train_datasets = []
    test_datasets = []
    valid_datasets = []

    # 加载数据集
    for file_path in csv_files:
        filename = os.path.splitext(os.path.basename(file_path))[0]
        train_samples = opts.num_train_samples if filename[0] != 'N' else opts.normal_train_samples
        test_samples = opts.num_test_samples if filename[0] != 'N' else opts.normal_test_samples
        valid_samples = opts.num_valid_samples
        dataset = SingleCSVDataset(file_path, opts, train_samples, test_samples, valid_samples)

        train_datasets.append(torch.utils.data.Subset(dataset, range(train_samples)))
        test_datasets.append(torch.utils.data.Subset(dataset, range(train_samples, train_samples + test_samples)))
        valid_datasets.append(torch.utils.data.Subset(dataset, range(train_samples + test_samples, train_samples + 2 * test_samples)))

    train_data = ConcatDataset(train_datasets)
    test_data = ConcatDataset(test_datasets)
    valid_data = ConcatDataset(valid_datasets)

    return train_data, test_data, valid_data

# 加载所有数据集并划分训练、测试和验证集（用于分类）
def load_all_data_classifier(csv_folder, opts):
    num_train_samples = opts.faulty_real_per_class
    num_test_samples = opts.num_test_samples

    csv_files = [os.path.join(csv_folder, f) for f in os.listdir(csv_folder) if f.endswith(".csv")]
    train_datasets = []
    test_datasets = []
    valid_datasets = []

    for file_path in csv_files:
        filename = os.path.splitext(os.path.basename(file_path))[0]
        train_samples = num_train_samples if filename[0] != 'N' else opts.normal_real_per_class
        test_samples = num_test_samples if filename[0] != 'N' else opts.normal_test_samples
        valid_samples = opts.num_valid_samples
        dataset = SingleCSVDataset(file_path, opts, train_samples, test_samples, valid_samples)

        train_datasets.append(torch.utils.data.Subset(dataset, range(train_samples)))
        test_datasets.append(torch.utils.data.Subset(dataset, range(train_samples, train_samples + test_samples)))
        valid_datasets.append(torch.utils.data.Subset(dataset, range(train_samples + test_samples, train_samples + 2 * test_samples)))

    train_data = ConcatDataset(train_datasets)
    test_data = ConcatDataset(test_datasets)
    valid_data = ConcatDataset(valid_datasets)

    return train_data, test_data, valid_data

if __name__ == "__main__":

    opts = get_config()

    # Load CSV files
    csv_files = glob.glob(f'{opts.data_path}*.csv')
    dfs = [pd.read_csv(file) for file in csv_files]

    print(f"Configuration loaded:")
    print(f"  - Dataset path: {opts.data_path}")
    print(f"  - Training samples per faulty class: {opts.num_train_samples}")
    print(f"  - Device: {opts.device}")
    print(f"  - Number of CSV files found: {len(csv_files)}")

    csv_folder = f"{opts.data_path}"

    train_data, test_data, valid_data = load_all_data(csv_folder, opts)
    samples_per_class = {i: [] for i in range(opts.num_classes)}
    for data, label in train_data:
        label_val = label.item() if hasattr(label, 'item') else int(label)
        samples_per_class[label_val].append(data.squeeze().cpu().numpy())

    # 每类随机选一个样本
    first_samples = {}
    for label, samples in samples_per_class.items():
        if samples:
            first_samples[label] = random.choice(samples)
    # 绘制每类第一个样本
    plt.figure(figsize=(8, 8), dpi=200)
    for labels, sample in first_samples.items():
        plt.subplot(5, 2, labels+1 )
        plt.plot(sample)
        plt.title(f'Class {labels}',fontname='Times New Roman')
        plt.xlabel('Sample Point',fontname='Times New Roman')
        plt.ylabel('Amplitude',fontname='Times New Roman')
        plt.tight_layout()
    plt.show()
