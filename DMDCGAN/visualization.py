# plotting.py
import os
import numpy as np
import matplotlib.pyplot as plt

def plot_losses(losses, opts):
    """绘制损失曲线"""
    plt.figure(figsize=(16, 9))
    plt.subplot(2, 4, 1)
    plt.plot(losses['D']["total"], label="Discriminator Loss")
    plt.xlabel("Steps")
    plt.ylabel("Loss")
    plt.title('Discriminator Total Loss')
    plt.legend()

    plt.subplot(2, 4, 2)
    plt.plot(losses['D']["cls"], label="D Classifier Loss")
    plt.xlabel("Steps")
    plt.ylabel("Loss")
    plt.title('Classifier Losses')
    plt.legend()

    plt.subplot(2, 4, 3)
    plt.plot(losses['D']["w"], label="D Wasserstein Loss")
    if "gp" in losses and len(losses['D']["gp"]) > 0:
        plt.plot(losses['D']["gp"], label="Gradient Penalty")
    plt.xlabel("Steps")
    plt.ylabel("Loss")
    plt.title('Wasserstein Losses')
    plt.legend()

    plt.subplot(2, 4, 4)
    plt.plot(losses['D']["Contrast"], label="D Contrast Loss")
    plt.xlabel("Steps")
    plt.ylabel("Loss")
    plt.title('Contrast Losses')
    plt.legend()

    plt.subplot(2, 4, 5)
    plt.plot(losses['D']["total_epoch_avg"], label="Discriminator Loss ")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title('Discriminator Total Loss Epoch')
    plt.legend()

    plt.subplot(2, 4, 6)
    plt.plot(losses['D']["cls_epoch_avg"], label="D Classifier Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title('Classifier Losses Epoch')
    plt.legend()

    plt.subplot(2, 4, 7)
    plt.plot(losses['D']["w_epoch_avg"], label="D Wasserstein Loss")
    if "gp" in losses and len(losses['D']["gp_epoch_avg"]) > 0:
        plt.plot(losses['D']["gp_epoch_avg"], label="Gradient Penalty")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title('Wasserstein Losses Epoch')
    plt.legend()

    plt.subplot(2, 4, 8)
    plt.plot(losses['D']["Contrast_epoch_avg"], label="D Contrast Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title('Contrast Losses Epoch')
    plt.legend()
    plt.tight_layout ()

    if opts.loss_img_save_path is not None:
        os.makedirs(opts.loss_img_save_path, exist_ok=True)
        save_path = os.path.join(opts.loss_img_save_path, f"{opts.num_train_samples}_training_losses_D.png")
        plt.savefig(save_path)
        print(f"D Loss plot saved to {save_path}")
    plt.show()

    plt.figure(figsize=(16, 9))
    plt.subplot(2, 4, 1)
    plt.plot(losses['G']["total"], label="Generator Loss")
    plt.xlabel("Steps")
    plt.ylabel("Loss")
    plt.title('Generator Total Loss')
    plt.legend()

    plt.subplot(2, 4, 2)
    plt.plot(losses['G']["cls"], label="G Classifier Loss")
    plt.xlabel("Steps")
    plt.ylabel("Loss")
    plt.title('Classifier Losses')
    plt.legend()

    plt.subplot(2, 4, 3)
    plt.plot(losses['G']["w"], label="G Wasserstein Loss")
    plt.xlabel("Steps")
    plt.ylabel("Loss")
    plt.title('Wasserstein Losses')
    plt.legend()

    plt.subplot(2, 4, 4)
    plt.plot(losses['G']["Contrast"], label="G Contrast Loss")
    plt.xlabel("Steps")
    plt.ylabel("Loss")
    plt.title('Contrast Losses')
    plt.legend()

    plt.subplot(2, 4, 5)
    plt.plot(losses['G']["total_epoch_avg"], label="Generator Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title('Generator Total Loss')
    plt.legend()

    plt.subplot(2, 4, 6)
    plt.plot(losses['G']["cls_epoch_avg"], label="G Classifier Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title('Classifier Losses')
    plt.legend()

    plt.subplot(2, 4, 7)
    plt.plot(losses['G']["w_epoch_avg"], label="G Wasserstein Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title('Wasserstein Losses')
    plt.legend()

    plt.subplot(2, 4, 8)
    plt.plot(losses['G']["Contrast_epoch_avg"], label="G Contrast Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title('Contrast Losses')
    plt.legend()

    plt.tight_layout()
    if opts.loss_img_save_path is not None:
        os.makedirs(opts.loss_img_save_path, exist_ok=True)
        save_path = os.path.join(opts.loss_img_save_path, f"{opts.num_train_samples}_training_losses_G.png")
        plt.savefig(save_path)
        print(f"G Loss plot saved to {save_path}")

    plt.show()

def save_training_time(training_time, opts):
    """保存训练时间"""
    os.makedirs(opts.time_save_path, exist_ok=True)
    save_path = os.path.join(opts.time_save_path, f"{opts.num_train_samples}_training_time.npy")
    np.save(save_path, training_time)
    print(f"Training time saved to {save_path}")

def save_losses(losses, opts):
    """保存所有损失数据到npz文件"""
    os.makedirs(opts.loss_save_path, exist_ok=True)
    save_path = os.path.join(opts.loss_save_path, f"{opts.num_train_samples}_losses.npz")

    # 保存所有损失数组
    np.savez(
        save_path,
        loss_D=losses['D'],
        loss_G=losses['G']
    )
    print(f"All losses saved to {save_path}")





