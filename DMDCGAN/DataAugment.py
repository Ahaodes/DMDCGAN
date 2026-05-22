from data_utils import CombinedDataset, load_all_data_classifier
import os
from configuration import get_config
from DMDCGAN.DMDCGAN import Generator
from torch.utils.data import DataLoader
from model_utils import load_model,get_model_path
from collections import Counter
from joblib import dump
import torch
import random

if __name__ == "__main__":
    #配置参数
    torch.cuda.manual_seed(42)
    random.seed(42)
    opts = get_config()

    netG = Generator(opts).to(opts.device)
    net_model_path = get_model_path(opts, 'G')

    train_data, test_data, valid_data = load_all_data_classifier(opts.data_path,opts)
    train_loader = DataLoader(train_data, batch_size=opts.batch_size, shuffle=True, pin_memory=True)
    test_loader = DataLoader(test_data, batch_size=opts.batch_size, shuffle=False)
    val_loader = DataLoader(valid_data, batch_size=opts.batch_size, shuffle=False)
    print(f"Total training samples: {len(train_data)}")
    print(f"Total testing samples: {len(test_data)}")
    print(f"Total validation samples: {len(valid_data)}")

    generator = load_model(netG, opts, net_model_path)
    print(f"Generator loaded successfully from {net_model_path}")
    ######################### Augmentation ###########################
    custom_datasets = {}
    custom_loaders = {}

    for sample_config in opts.augmentation_configs:
        dataset_name = f"custom_dataset_{sample_config['name']}"
        loader_name = f"custom_loader_{sample_config['name']}"
        custom_datasets[sample_config['name']] = CombinedDataset(
            real_dataset=train_data,
            generator=generator,
            opts=opts,
            fake_per_class=sample_config['fake_per_class']
        )
        custom_loaders[sample_config['name']] = DataLoader(custom_datasets[sample_config['name']], batch_size=opts.batch_size, shuffle=True)

    for config_name, dataset in custom_datasets.items():
        os.makedirs(opts.augment_data_save_path, exist_ok=True)
        save_path = os.path.join(opts.augment_data_save_path, f"augmented_dataset_{config_name}")
        dump(dataset, save_path)
        print(f"增强数据集已保存到 {save_path}")

    for config_name, dataset in custom_datasets.items():
        label_counts = Counter()
        for _, label in dataset:
            label_counts[int(label)] += 1
        print(f"Label distribution for {config_name}:")
        print(label_counts)

