import os
import torch
import matplotlib.pyplot as plt
import glob
import pandas as pd

class Options:
    """模型配置参数类"""
    def __init__(self):

        self.data_path = 'Datasets/CWRU/DE/'  # 数据集路径
        self.model_save_path = 'Model_Weights/GAN_Models/'  # 模型保存路径
        self.classifier_model_save_path = 'Model_Weights/Classifier/'  # 模型保存路径
        self.loss_save_path = 'Results/Losses/'  # 训练损失保存路径
        self.loss_img_save_path = 'Results/Loss_img/'  # 损失曲线保存路径
        self.time_save_path = 'Results/Training_Time/'  # 训练时间保存路径
        self.TSNE_save_path = 'Results/TSNE_visualizations/'

        self.augment_data_save_path = "Augmented_Data/"

        self.classifier_loss_save_path = "Results/Classifier/"
        self.classifier_TSNE_save_path = "Results/Classifier/TSNE_visualizations/"


        self.num_classes = 10   # 故障类别数量
        self.fs = 12000  # 采样频率
        self.TSNE_num_samples = 3000

        # 数据参数
        self.seq_len = 1024  # Sequence length
        self.stride_divisor = 16  # Stride = seq_len // stride_divisor = 64

        self.normal_train_samples = 1000  # 正常训练样本数量
        self.normal_test_samples = 200  # 正常测试样本数量
        self.num_test_samples = 200  # 测试样本数量
        self.num_valid_samples = 200  # 验证样本数量
        self.percentage = 10  # 训练样本使用比例
        self.num_train_samples = self.normal_train_samples * self.percentage // 100  # 故障训练样本

        # 模型结构参数
        self.nz = 256  # Noise vector length for generator
        self.noise_level = 0.1 # 高斯噪声方差
        self.embed_size = 10  # Label embedding size for generator
        self.channels = 32  # TCN channels

        self.num_temporal_TCN_blocks = 4  # Number of TCN blocks
        self.num_freq_TCN_blocks = 4  # Number of FourierUnit1D layers

        self.kernel_size = 3  # TCN kernel size
        self.dropout = 0.2  # Dropout rate for TCN

        # 训练参数 - GAN
        self.epoch_num = 2000  # 训练轮数
        self.batch_size = 32
        self.n_critic = 3  # 每训练n_critic次判别器后训练一次生成器
        self.G_steps_n = 2
        self.D_steps_m = 3

        self.g_lr = 1e-4  # 生成器学习率
        self.d_lr = 5e-5  # 判别器学习率

        self.use_wgan_gp = True

        self.p_coeff = 20  # 梯度惩罚权重
        self.clip_value = 0.01  # Weight clipping value for WGAN
        self.adv_coeff = 1
        self.cls_coeff = 1

        # 对比损失各特征权重
        self.contrastive_t_coeff = 0.3  # 时域权重
        self.contrastive_f_coeff = 0.3  # 频域权重
        self.contrastive_fuse_coeff = 0.4  # 融合特征权重
        self.D_real_fake_coeff = 0.3
        self.D_real_real_coeff = 1.1
        self.D_fake_fake_coeff = 1

        self.G_real_fake_coeff = 1.2
        self.G_fake_fake_coeff = 1

        self.D_contrastive_coeff = 1  # 判别器对比损失权重
        self.G_contrastive_coeff = 1  # 生成器对比损失权重
        self.contrastive_temp = 0.07  # 对比损失温度系数

        # 分类训练参数
        # self.classifier_conv_archs = ((1, 64), (1, 128), (2, 256), (2, 512), (2, 512))  # vgg11
        # self.classifier_conv_archs = ((2, 64), (2, 128), (2 , 256), (2, 512), (2, 512))  # vgg13
        # self.classifier_conv_archs = ((2, 64), (2, 128), (3, 256), (3, 512), (3, 512))  # vgg16
        self.classifier_conv_archs = ((2, 64), (2, 128), (4, 256), (4, 512), (4, 512))  # vgg19
        self.classifier_epochs = 500
        self.classifier_lr = 1e-4
        self.load_discriminator_weights = True



        # 生成与评估参数
        self.num_generated_samples = 200  # Number of samples to generate for evaluation
        self.plot_column = 10  # Column to plot in generated data visualization
        self.fft_freq_limit_divisor = 4  # FFT frequency limit = fs // fft_freq_limit_divisor

        # 数据增强参数
        self.faulty_real_per_class = 50  # 真实故障样本数量
        self.normal_real_per_class = 1000  # 真实正常样本数量
        self.augmentation_configs = [
            {'name': '50', 'fake_per_class': 0},
            {'name': '100', 'fake_per_class': 50},
            {'name': '200', 'fake_per_class': 150},
            {'name': '500', 'fake_per_class': 450},
            {'name': '1000', 'fake_per_class': 950}
        ]

        # 模型选择
        self.evaluation_sample_configs = [50, 100, 500, 1000]

        # 标签映射 - 除非数据集更改，否则不要更改
        self.label_mapping = {
            "N": 0, "7BA": 1, "7IR": 2, "7OR1": 3, "14BA": 4,
            "14IR": 5, "14OR1": 6, "21BA": 7, "21IR": 8, "21OR1": 9
        }

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def get_config():
    """获取配置实例"""
    return Options()

if __name__ == "__main__":
    opts = get_config()
    # Load CSV files
    csv_files = glob.glob(f'{opts.data_path}*.csv')
    dfs = [pd.read_csv(file) for file in csv_files]
    fig, axes = plt.subplots(nrows=5, ncols=2, figsize=(15, 20))

    axes = axes.flatten()

    for i, (df, ax, file) in enumerate(zip(dfs, axes,opts.data_path)):
        df.plot(ax=ax, legend=False)
        file_name = file.split('\\')[-1].split('.')[0]
        ax.set_title(f'{file_name}')

    plt.tight_layout()
    plt.show()