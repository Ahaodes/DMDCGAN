import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, entropy, ttest_ind
from sklearn.metrics.pairwise import cosine_similarity
import csv
from configuration import get_config
from DMDCGAN.DMDCGAN import Generator
from data_utils import load_all_data
import os

# Load and normalize data
def load_data(csv_path):
    values = pd.read_csv(csv_path).values.flatten().astype(np.float32)
    values = 2 * (values - values.min()) / (values.max() - values.min() + 1e-8) - 1
    return values

# Compute FFT
def compute_fft(signal,fs):
    fft_vals = np.fft.fft(signal)
    freqs = np.fft.fftfreq(len(fft_vals), d=1 / fs)  # Sampling frequency
    pos_idx = freqs > 0
    return np.abs(fft_vals[pos_idx]), freqs[pos_idx]

# Load Generator Model
def load_generator(GeneratorModel, opts, weight_path):
    netG = GeneratorModel(opts).to(opts.device)
    netG.load_state_dict(torch.load(weight_path, map_location=opts.device))
    netG.eval()
    return netG

# Generate synthetic sequences
def generate_sequences(generator, label, n_samples, nz, device):
    noise = torch.randn(n_samples, nz, device=device)  # Generate n_samples random noise vectors
    label_tensor = torch.full((n_samples,), label, dtype=torch.long, device=device)  # Set class label for all
    with torch.no_grad():
        return generator(noise, label_tensor).cpu().numpy().squeeze()


# Compute MMD
def compute_mmd(x, y, sigma=1.0):
    x, y = torch.tensor(x).unsqueeze(1), torch.tensor(y).unsqueeze(1)
    kernel = lambda a, b: torch.exp(-((a - b.T) ** 2) / (2 * sigma ** 2))
    return kernel(x, x).mean() + kernel(y, y).mean() - 2 * kernel(x, y).mean()

# Compute all metrics
def compute_metrics(original, generated):
    pearson_corr, _ = pearsonr(original, generated)
    cosine_sim = cosine_similarity(original.reshape(1, -1), generated.reshape(1, -1))[0][0]
    kl_div = entropy(original / original.sum(), generated / generated.sum())
    mmd_val = compute_mmd(original, generated).item()
    t_stat, p_value = ttest_ind(original, generated)
    return pearson_corr, cosine_sim, kl_div, mmd_val, t_stat, p_value

# 绘制时域对比图
def plot_time_domain(original, generated, title, fs, label):
    plt.figure(figsize=(10, 4))
    time = np.arange(len(original)) / fs  # 计算时间轴
    plt.plot(time, original, label='Original Signal', color='blue')
    plt.plot(time, generated, label='Generated Signal', color='red', linestyle='--')
    plt.title(f'Time Domain - {title} (Highest Correlation)-{label}')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# 绘制频域对比图（针对最佳匹配样本）
def plot_best_freq_domain(original_freq, original_mag, generated_freq, generated_mag, title, fs,
                          fft_freq_limit_divisor,label):
    plt.figure(figsize=(10, 4))
    plt.plot(original_freq, original_mag, label='Original FFT', color='blue')
    plt.plot(generated_freq, generated_mag, label='Generated FFT', color='red', linestyle='--')
    plt.title(f'Frequency Domain - {title} (Highest Correlation)-{label}')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Magnitude')
    plt.xlim(0, fs // fft_freq_limit_divisor)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_ffts_all(original_freqs, original_mags, generated_freqs, generated_mags, titles):
    plt.figure(figsize=(12, 16))  # Adjust the figure size for better visibility
    for i in range(num_classes):
        plt.subplot(5, 2, i + 1)  # 5 rows, 2 columns
        plt.plot(original_freqs[i], original_mags[i], label="Original FFT", color='black')
        plt.plot(generated_freqs[i], generated_mags[i], label="Generated FFT", color='red', linestyle='--')
        plt.title(titles[i].replace("_Sensor", "").replace("30hz", ""))
        plt.xlabel("Frequency (in Hz)")
        plt.xlim(0, fs // fft_freq_limit_divisor)
        plt.ylabel("Magnitude (in m/s²)")
        plt.legend()
    plt.tight_layout()
    plt.show()

##################################################################################
if __name__ == "__main__":
    # 参数设置
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    opts = get_config()

    path = opts.data_path
    num_train_samples = opts.num_train_samples
    num_generated_samples = opts.num_generated_samples
    epoch_num = opts.epoch_num
    fs = opts.fs
    fft_freq_limit_divisor = opts.fft_freq_limit_divisor
    nz = opts.nz
    num_classes = opts.num_classes
    label_mapping = opts.label_mapping
    batch_size = opts.batch_size
    faulty_test_samples = opts.num_test_samples

    # 加载数据
    csv_folder = f'{path}'
    train_data, test_data, valid_data = load_all_data(csv_folder, opts)

    print(f"Total training samples: {len(train_data)}")
    print(f"Total testing samples: {len(test_data)}")
    print(f"Total validation samples: {len(valid_data)}")

    # 主要执行部分
    weight_path = f'Model_Weights/GAN_Models/Generator/model_epoch_{opts.epoch_num}.pth'
    print(f"Loading generator weights from: {weight_path}")

    GeneratorModel = Generator

    # 定义结果存储路径
    results_csv_path = f"Results/GenDataValid/{num_train_samples}_generation_results.csv"
    os.makedirs(os.path.dirname(results_csv_path), exist_ok=True)

    original_freqs_all, original_mags_all, generated_freqs_all, generated_mags_all = [], [], [], []

    # 打开CSV文件进行写入
    with open(results_csv_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Test Name", "Avg Pearson", "Avg Cosine", "Avg KL", "Avg MMD", "Avg GAN-Test P-value"])

        for file_name, label_value in label_mapping.items():
            pearson_corrs, cosine_sims, kl_divs, mmd_vals, p_values = [], [], [], [], []
            generated_samples = []
            sample_pairs = []

            # 每次使用不同的噪声以确保生成不同的样本
            generator = load_generator(GeneratorModel, opts, weight_path)
            for i in range(num_generated_samples):
                indexes = [idx for idx, (_, label) in enumerate(test_data) if label == label_value]
                random_index = np.random.choice(indexes)
                original_signal = test_data[random_index][0].numpy().flatten()
                original_mag, original_freq = compute_fft(original_signal,fs)

                # 每次使用不同的噪声生成不同的样本
                generated_signal = generate_sequences(generator, label_value, n_samples=1, nz=nz, device=device)
                if generated_signal.ndim > 1:
                    generated_signal = generated_signal[0]
                generated_samples.append(generated_signal)
                # 计算FFT
                generated_mag, generated_freq = compute_fft(generated_signal,fs)
                # 计算指标
                pearson_corr, cosine_sim, kl_div, mmd_val, _, p_value = compute_metrics(original_mag, generated_mag)
                # print(
                #     f'样本{i}指标: Pearson={pearson_corr}, '
                #     f'Cosine={cosine_sim}, KL={kl_div}, '
                #     f'MMD={mmd_val}, P-value={p_value}')
                sample_pairs.append({
                    'original_signal': original_signal,
                    'generated_signal': generated_signal,
                    'original_freq': original_freq,
                    'original_mag': original_mag,
                    'generated_freq': generated_freq,
                    'generated_mag': generated_mag,
                    'pearson': pearson_corr,
                    'cosine': cosine_sim,
                    'kl': kl_div,
                    'mmd': mmd_val,
                })
                pearson_corrs.append(pearson_corr)
                cosine_sims.append(cosine_sim)
                kl_divs.append(kl_div)
                mmd_vals.append(mmd_val)
                p_values.append(p_value)


            # 计算平均指标
            avg_pearson = np.mean(pearson_corrs)
            max_pearson = np.max(pearson_corrs)
            min_pearson = np.min(pearson_corrs)
            avg_cosine = np.mean(cosine_sims)
            max_cosine = np.max(cosine_sims)
            min_cosine = np.min(cosine_sims)
            avg_kl = np.mean(kl_divs)
            max_kl = np.max(kl_divs)
            avg_mmd = np.mean(mmd_vals)
            max_mmd = np.max(mmd_vals)
            avg_p_value = np.mean(p_values)


            writer.writerow([file_name, avg_pearson, avg_cosine, avg_kl, avg_mmd, avg_p_value])

            print(
                f"{file_name}: Pearson={avg_pearson},max_pearson={max_pearson}, min_pearson={min_pearson}; "
                f" Cosine={avg_cosine},max_cosine={max_cosine}, min_cosine={min_cosine}; "
                f"KL={avg_kl}, MMD={avg_mmd}, P-value={avg_p_value}")
            original_freqs_all.append(original_freq)
            original_mags_all.append(original_mag)
            generated_freqs_all.append(generated_freq)
            generated_mags_all.append(generated_mag)

            # 保存生成的样本到CSV文件（每列是一个样本）
            generated_samples_arr = np.stack(generated_samples, axis=1)
            gen_csv_path = f"Generated_Data/{num_train_samples}_generated_{file_name}.csv"
            os.makedirs(os.path.dirname(gen_csv_path), exist_ok=True)
            np.savetxt(gen_csv_path, generated_samples_arr, delimiter=",")
            print(f"Generated samples for {file_name} saved to {gen_csv_path}")

            # 按Pearson相关性排序，取最高的
            # pearson_best_sample = max(sample_pairs, key=lambda x: x['pearson'])
            # print(f"最高相关性样本的Pearson系数: {pearson_best_sample['pearson']:.4f}")
            # 绘制时域图
            # plot_time_domain(pearson_best_sample['original_signal'],pearson_best_sample['generated_signal'], file_name,fs,'Pearson')
            # 绘制频域图
            # plot_best_freq_domain(pearson_best_sample['original_freq'],pearson_best_sample['original_mag'],pearson_best_sample['generated_freq'],pearson_best_sample['generated_mag'],file_name,fs,fft_freq_limit_divisor,'Pearson')
            # 按cosine相关性排序，取最高的
            # cosine_best_sample = max(sample_pairs, key=lambda x: x['cosine'])
            # print(f"最高相关性样本的cosine系数: {cosine_best_sample['cosine']:.4f}")
            # 绘制时域图
            # plot_time_domain(cosine_best_sample['original_signal'], cosine_best_sample['generated_signal'], file_name,
            #                  fs, 'cosine')
            # 绘制频域图
            # plot_best_freq_domain(cosine_best_sample['original_freq'], cosine_best_sample['original_mag'],
            #                       cosine_best_sample['generated_freq'], cosine_best_sample['generated_mag'],
            #                       file_name, fs, fft_freq_limit_divisor, 'cosine')
            # # 按MMD相关性排序，取最高的
            # mmd_best_sample = min(sample_pairs, key=lambda x: x['mmd'])
            # print(f"最高相关性样本的mmd系数: {mmd_best_sample['mmd']:.4f}")
            # # 绘制时域图
            # plot_time_domain(mmd_best_sample['original_signal'], mmd_best_sample['generated_signal'], file_name,
            #                  fs, 'mmd')
            # # 绘制频域图
            # plot_best_freq_domain(mmd_best_sample['original_freq'], mmd_best_sample['original_mag'],
            #                       mmd_best_sample['generated_freq'], mmd_best_sample['generated_mag'],
            #                       file_name, fs, fft_freq_limit_divisor, 'mmd')

    plot_ffts_all(original_freqs_all, original_mags_all, generated_freqs_all, generated_mags_all,
                  list(label_mapping.keys()))
    print(f"Results stored in {results_csv_path}")