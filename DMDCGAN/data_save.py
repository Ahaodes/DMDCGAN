import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from configuration import get_config
from scipy.spatial.distance import euclidean, cityblock, chebyshev
from scipy.stats import pearsonr
from sklearn.metrics.pairwise import cosine_similarity
from data_utils import load_all_data
from typing import List, Dict, Any, Optional, Callable
import torch
from matplotlib.ticker import FormatStrFormatter
import random
import os

if __name__ == "__main__":
    torch.cuda.manual_seed(42)
    opts = get_config()
    train_data, test_data, valid_data = load_all_data(opts.data_path, opts)
    test_samples = {}  # 格式: {label: [样本1, 样本2, ...], ...}
    for data, label in valid_data:
        label_val = label.item()  # 获取标签值
        sample = data.squeeze().cpu().numpy()

        if label_val not in test_samples:
            test_samples[label_val] = []
        test_samples[label_val].append(sample)

    # 创建保存目录
    save_dir = "Datasets/valid_data"
    os.makedirs(save_dir, exist_ok=True)

    # 按标签保存为CSV（每列一个样本）
    for label, samples in test_samples.items():
        samples_array = np.array(samples).T
        # 保存为CSV
        save_path = os.path.join(save_dir, f"valid_data_label_{label}.csv")
        pd.DataFrame(samples_array).to_csv(save_path, index=False, header=False)
        print(f"Saved test data for label {label} to {save_path} (shape: {samples_array.shape})")
