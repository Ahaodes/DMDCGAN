# FT_AC_WGAN/trainer.py
import time
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from DMDCGAN.DMDCGAN import Discriminator, Generator
from model_utils import weights_init, get_model_path, save_model
from losses import compute_discriminator_loss, compute_generator_loss
from TSNE_visual import extract_features, plot_tsne1

def add_random_noise(x, noise_level=0.1):
    """添加高斯噪声"""
    noise = torch.randn_like(x) * noise_level
    return x + noise
# ##### Training
class FTACWGANTrainer:
    def __init__(self, opts, dataloader):
        self.opts = opts
        self.dataloader = dataloader
        self.device = opts.device

        # 1.初始化模型
        self.netD = Discriminator(opts=opts).to(self.device)
        self.netG = Generator(opts=opts).to(self.device)

        # 2.初始化权重
        self.netD.apply(weights_init)
        self.netG.apply(weights_init)

        # 3.初始化优化器
        self.optimizerD = optim.AdamW(self.netD.parameters(), lr=opts.d_lr, betas=(0.05, 0.999), weight_decay=1e-4)
        self.optimizerG = optim.AdamW(self.netG.parameters(), lr=opts.g_lr, betas=(0.05, 0.999), weight_decay=1e-4)
        self.schedulerD = CosineAnnealingLR(self.optimizerD, T_max=200, eta_min=2e-5)
        self.schedulerG = CosineAnnealingLR(self.optimizerG, T_max=200, eta_min=1e-5)
        # 4.初始化损失记录
        # 判别器损失
        self.D_losses = {
            "total": [],
            "w": [],
            "gp": [],
            "cls": [],
            "Contrast": [],
            "total_epoch_avg": [],  # 每epoch总损失平均值
            "w_epoch_avg": [],  # 每epochWasserstein损失平均值
            "gp_epoch_avg": [],  # 每epoch梯度惩罚平均值
            "cls_epoch_avg": [],  # 每epoch分类损失平均值
            "Contrast_epoch_avg": []  # 每epoch对比损失平均值
        }

        # 生成器损失
        self.G_losses = {
            "total": [],
            "w": [],
            "cls": [],
            "Contrast": [],
            "total_epoch_avg": [],  # 每epoch总损失平均值
            "w_epoch_avg": [],  # 每epochWasserstein损失平均值
            "cls_epoch_avg": [],    # 每epoch分类损失平均值
            "Contrast_epoch_avg": []  # 每epoch对比损失平均值
        }

    # 单个epoch训练
    def train_epoch(self, epoch):
        epoch_D_losses = {
            "total": 0.0,
            "w": 0.0,
            "gp": 0.0,
            "cls": 0.0,
            "Contrast": 0.0,
            "count": 0  # 记录步数
        }

        epoch_G_losses = {
            "total": 0.0,
            "w": 0.0,
            "cls": 0.0,
            "Contrast": 0.0,
            "count": 0  # 记录生成器训练步数
        }
        for step, (real_data, labels) in enumerate(self.dataloader):
            real_data, labels = real_data.to(self.device), labels.to(self.device)
            batch_size = real_data.size(0)
            ### 判别器训练 ###
            # 1.梯度清零
            self.netD.zero_grad()
            # 2.生成假样本
            z = torch.randn(batch_size, self.opts.nz, device=self.device)
            noise = add_random_noise(z)
            fake_data = self.netG(noise, labels).detach()  # detach避免更新生成器参数
            # 3.计算判别器损失
            total_loss_D, loss_D_w, gp, loss_D_cls, loss_D_Contrast = compute_discriminator_loss(
                self.netD, real_data, fake_data, labels, self.opts)
            # 4.反向传播与优化
            total_loss_D.backward()
            self.optimizerD.step()
            # 累计判别器损失
            epoch_D_losses["total"] += total_loss_D.item()
            epoch_D_losses["w"] += loss_D_w.item()
            if gp is not None:
                epoch_D_losses["gp"] += gp.item()
            epoch_D_losses["cls"] += loss_D_cls.item()
            epoch_D_losses["Contrast"] += loss_D_Contrast.item()
            epoch_D_losses["count"] += 1

            # 记录每步判别器损失
            self.D_losses["total"].append(total_loss_D.item())
            self.D_losses["w"].append(loss_D_w.item())
            if gp is not None:
                self.D_losses["gp"].append(gp.item())
            self.D_losses["cls"].append(loss_D_cls.item())
            self.D_losses["Contrast"].append(loss_D_Contrast.item())

            ### 生成器训练（每n_critic步） ###
            if step % self.opts.n_critic == 0 or step == len(self.dataloader)-1:
                # 1.梯度清零
                self.netG.zero_grad()
                # 2.生成假样本
                noise = torch.randn(batch_size, self.opts.nz, device=self.device)
                fake_data = self.netG(noise, labels)
                # 3.计算生成器损失
                total_loss_G, loss_G_w, loss_G_cls, loss_G_Contrast = compute_generator_loss(
                    self.netD, fake_data, real_data, labels, self.opts)
                # 4.反向传播与优化
                total_loss_G.backward()

                self.optimizerG.step()

                # 累计生成器损失
                epoch_G_losses["total"] += total_loss_G.item()
                epoch_G_losses["w"] += loss_G_w.item()
                epoch_G_losses["cls"] += loss_G_cls.item()
                epoch_G_losses["Contrast"] += loss_G_Contrast.item()
                epoch_G_losses["count"] += 1

                # 记录每步生成器损失
                self.G_losses["total"].append(total_loss_G.item())
                self.G_losses["w"].append(loss_G_w.item())
                self.G_losses["cls"].append(loss_G_cls.item())
                self.G_losses["Contrast"].append(loss_G_Contrast.item())

            # 打印日志
            if step % self.opts.n_critic == 0  or step == len(self.dataloader)-1:
                if self.opts.use_wgan_gp:
                    print(f"[Epoch {epoch}/{self.opts.epoch_num}][Step {step}/{len(self.dataloader)}] "
                          f"Loss_D: {total_loss_D.item():.4f} (W: {loss_D_w.item():.4f}, GP: {gp.item():.4f}, Cls: {loss_D_cls.item():.4f},Contrast: {loss_D_Contrast.item():.4f}) | "
                          f"Loss_G: {total_loss_G.item():.4f} (W: {loss_G_w.item():.4f}, Cls: {loss_G_cls.item():.4f}, Contrast: {loss_G_Contrast.item():.4f})")
                else:
                    print(f"[Epoch {epoch}/{self.opts.epoch_num}][Step {step}/{len(self.dataloader)}] "
                          f"Loss_D: {total_loss_D.item():.4f} (W: {loss_D_w.item():.4f}, Cls: {loss_D_cls.item():.4f},Contrast: {loss_G_Contrast.item():.4f}) | "
                          f"Loss_G: {total_loss_G.item():.4f} (W: {loss_G_w.item():.4f}, Cls: {loss_G_cls.item():.4f}, Contrast: {loss_G_Contrast.item():.4f})")

        # 计算并记录当前epoch的损失平均值
        # 判别器 epoch 平均
        self.D_losses["total_epoch_avg"].append(epoch_D_losses["total"] / epoch_D_losses["count"])
        self.D_losses["w_epoch_avg"].append(epoch_D_losses["w"] / epoch_D_losses["count"])
        self.D_losses["gp_epoch_avg"].append(epoch_D_losses["gp"] / epoch_D_losses["count"] )
        self.D_losses["cls_epoch_avg"].append(epoch_D_losses["cls"] / epoch_D_losses["count"])
        self.D_losses["Contrast_epoch_avg"].append(epoch_D_losses["Contrast"] / epoch_D_losses["count"])

        # 生成器 epoch 平均
        g_count = max(epoch_G_losses["count"], 1)  # 避免除零
        self.G_losses["total_epoch_avg"].append(epoch_G_losses["total"] / g_count)
        self.G_losses["w_epoch_avg"].append(epoch_G_losses["w"] / g_count)
        self.G_losses["cls_epoch_avg"].append(epoch_G_losses["cls"] / g_count)
        self.G_losses["Contrast_epoch_avg"].append(epoch_G_losses["Contrast"] / g_count)

        # 打印当前epoch的平均损失
        print(f"[Epoch {epoch} Average] "
              f"Loss_D_avg: {self.D_losses['total_epoch_avg'][-1]:.4f} | "
              f"Loss_G_avg: {self.G_losses['total_epoch_avg'][-1]:.4f}")

    # 整体训练过程
    def train_model(self):
        print("Starting Training...")
        start_time = time.time()
        for epoch in range(1, self.opts.epoch_num + 1):
            self.train_epoch(epoch)
            self.schedulerG.step()
            self.schedulerD.step()
            # 每指定epoch执行一次t-SNE可视化
            if epoch % 50 == 0 or epoch == self.opts.epoch_num:
                print(f"Generating t-SNE visualization for epoch {epoch}...")
                real_feat, fake_feat, real_lbl, fake_lbl = extract_features(self.opts, self.netG, self.netD,self.dataloader)
                plot_tsne1(self.opts, epoch, real_feat, fake_feat, real_lbl, fake_lbl)
                print(f"Epoch {epoch} t-SNE visualization completed.")
                # 每50个epoch保存模型
                save_model(self.netG, get_model_path(self.opts, 'G'), epoch)
                save_model(self.netD, get_model_path(self.opts, 'D'), epoch)
                print(f"Models saved at epoch {epoch}.")
            print(f'Epoch {epoch} completed. ')
        print(f"Training completed. Models saved.")

        training_time = time.time() - start_time
        print(f"Training finished in {training_time / 60:.2f} minutes.")
        return {"models": (self.netG, self.netD),
                "losses": {
                    "D": self.D_losses,
                    "G": self.G_losses,
                    },
                "training_time": training_time
                }