# FT_AC_WGAN/losses.py
import torch
import torch.nn as nn
from torch import autograd
import numpy as np
import torch.nn.functional as F

def l2_normalize(x: torch.Tensor, dim: int = 1) -> torch.Tensor:

    norm = torch.norm(x, p=2, dim=dim, keepdim=True)
    return x / (norm + 1e-8)
def real_fake_contrastive_loss(proj_real, proj_fake, labels, opts):
    # L2归一化
    real_features = l2_normalize(proj_real)
    fake_features = l2_normalize(proj_fake)

    # 计算真实样本与生成样本的相似度
    sim_real_fake = torch.matmul(real_features, fake_features.t()) / opts.contrastive_temp  # (B, B)
    exp_sim_real_fake = torch.exp(sim_real_fake)

    # 正样本掩码：生成样本中与真实锚点同类的
    pos_mask = (labels.unsqueeze(1) == labels.unsqueeze(0)).float()  # (B, B)
    pos_mask.fill_diagonal_(0)  # 排除自身
    # 负样本掩码：不同类且不是自身
    neg_mask = (labels.unsqueeze(1) != labels.unsqueeze(0)).float()  # (B, B)
    neg_mask.fill_diagonal_(0)  # 排除自身

    # 计算正样本和负样本的exp相似度和
    pos_exp = (exp_sim_real_fake * pos_mask).sum(dim=1) + 1e-8  # (B,)
    neg_exp = (exp_sim_real_fake * neg_mask).sum(dim=1) + 1e-8  # (B,)

    # 计算每个锚点的损失
    loss = -torch.log(pos_exp / (pos_exp + neg_exp))  # (B,)

    # 正样本计数及有效掩码
    pos_count = pos_mask.sum(dim=1)  # (B,)
    valid_mask = pos_count > 0  # 只考虑有正样本的锚点

    if valid_mask.sum() == 0:
        return torch.tensor(0.0, device=proj_real.device)
    return (loss[valid_mask] / pos_count[valid_mask]).mean()

def class_contrastive_loss(proj, labels, opts):
    # 特征归一化
    real_features = l2_normalize(proj)

    # 计算样本间的 pairwise 余弦相似度
    similarity_matrix = torch.matmul(real_features, real_features.T) / opts.contrastive_temp
    exp_sim = torch.exp(similarity_matrix)

    # 构造样本掩码
    same_label_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
    same_label_mask.fill_diagonal_(0)  # 排除自身
    pos_mask = same_label_mask
    neg_mask = 1 - same_label_mask
    same_label_mask.fill_diagonal_(0)  # 排除自身

    # 计算正样本和负样本的exp相似度
    pos_exp = (exp_sim * pos_mask).sum(dim=1) + 1e-8
    neg_exp = (exp_sim * neg_mask).sum(dim=1) + 1e-8

    loss = -torch.log(pos_exp / (pos_exp + neg_exp))

    pos_count = pos_mask.sum(dim=1)
    valid_mask = pos_count > 0

    if valid_mask.sum() == 0:
        return torch.tensor(0.0, device=proj.device)

    return (loss[valid_mask]/pos_count[valid_mask]).mean()

def multi_class_contrastive_loss(proj_t, proj_f, proj_fuse, labels, opts):
    # 时域特征对比损失
    loss_t = class_contrastive_loss(proj_t, labels, opts)
    # # 频域特征对比损失
    loss_f = class_contrastive_loss(proj_f, labels, opts)
    # 融合特征对比损失
    loss_fuse = class_contrastive_loss(proj_fuse, labels, opts)
    # 加权求和
    total_loss = (
            opts.contrastive_t_coeff * loss_t +
            opts.contrastive_f_coeff * loss_f +
            opts.contrastive_fuse_coeff * loss_fuse
    )
    return total_loss
def multi_real_fake_contrastive_loss(
        proj_t_real, proj_t_fake,proj_f_real, proj_f_fake,
        proj_fuse_real, proj_fuse_fake,labels, opts ):

    # 时域特征对比损失
    loss_t = real_fake_contrastive_loss(proj_t_real, proj_t_fake, labels, opts)
    # # 频域特征对比损失
    loss_f = real_fake_contrastive_loss(proj_f_real, proj_f_fake, labels, opts)
    # 融合特征对比损失
    loss_fuse = real_fake_contrastive_loss(proj_fuse_real, proj_fuse_fake, labels, opts)

    # 加权求和（通过opts配置各特征权重）
    total_loss = (
            opts.contrastive_t_coeff * loss_t +
            opts.contrastive_f_coeff * loss_f +
            opts.contrastive_fuse_coeff * loss_fuse
    )
    return total_loss

# ##### GP 损失函数
def compute_gradient_penalty(netD, real_data, fake_data, opts):
    b_size = real_data.size(0)
    # 生成真实样本和假样本之间的随机插值
    eps = torch.rand(b_size, 1, 1, device=opts.device)
    interpolates = eps * real_data + (1 - eps) * fake_data
    interpolates = interpolates.detach().requires_grad_(True)
    # 获取判别器对插值数据的预测
    d_interpolates, _, _,_,_ = netD(interpolates)
    d_interpolates = d_interpolates.view(-1)  # 展平以匹配批量大小

    # 计算梯度惩罚
    grad_outputs = torch.ones(d_interpolates.shape, device=opts.device)
    gradients = autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=grad_outputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    if gradients is None:
        return torch.tensor(0.0, device=opts.device)  # 处理梯度为None的异常情况

    gradients = gradients.view(b_size, -1)  # 展平梯度
    grad_norm = gradients.norm(2, dim=1)  # 计算L2范数
    gp = opts.p_coeff * torch.mean((grad_norm - 1.0) ** 2)  # 应用惩罚
    return gp

# ##### 计算判别器总损失（Wasserstein + 分类损失 + 梯度惩罚）
def compute_discriminator_loss(netD, real_data, fake_data, labels, opts):
    # 通过判别器获取真实样本和生成样本的判别分数及分类结果
    d_real, cls_real, proj_fuse_real,proj_t_real,proj_f_real = netD(real_data)
    d_fake, _, proj_fuse_fake,proj_t_fake,proj_f_fake = netD(fake_data)

    # Wasserstein对抗损失
    loss_D_w = (torch.mean(d_fake) - torch.mean(d_real)) * opts.adv_coeff

    # 分类损失
    class_criterion = nn.CrossEntropyLoss()
    loss_D_cls = class_criterion(cls_real, labels) * opts.cls_coeff

    # 对比损失
    loss_D_contrastive_real_real = multi_class_contrastive_loss(
        proj_t_real,proj_f_real,proj_fuse_real, labels, opts
    )
    loss_D_contrastive_fake_fake = multi_class_contrastive_loss(
        proj_t_fake, proj_f_fake, proj_fuse_fake, labels, opts
    )
    loss_D_contrastive_real_fake = multi_real_fake_contrastive_loss(
        proj_t_real, proj_t_fake, proj_f_real, proj_f_fake,
        proj_fuse_real, proj_fuse_fake,labels, opts
    )
    loss_D_contrastive = (
        loss_D_contrastive_real_real * opts.D_real_real_coeff
        +
        loss_D_contrastive_fake_fake * opts.D_fake_fake_coeff
        +
        loss_D_contrastive_real_fake * opts.D_real_fake_coeff
    )

    # GP损失
    gp = compute_gradient_penalty(netD, real_data, fake_data, opts)

    total_loss_D = loss_D_w + gp + loss_D_cls + loss_D_contrastive
    return total_loss_D, loss_D_w, gp, loss_D_cls, loss_D_contrastive

### 计算生成器总损失（Wasserstein + 分类损失）
def compute_generator_loss(netD, fake_data, real_data, labels, opts):
    # 通过判别器获取生成样本的判别分数和分类结果
    d_fake, cls_fake, proj_fuse_fake,proj_t_fake,proj_f_fake = netD(fake_data)
    d_real, cls_real, proj_fuse_real,proj_t_real,proj_f_real = netD(real_data)

    # Wasserstein损失
    loss_G_w = -torch.mean(d_fake) * opts.adv_coeff

    # 分类损失
    class_criterion = nn.CrossEntropyLoss()
    loss_G_cls = class_criterion(cls_fake, labels) * opts.cls_coeff

    # 对比损失
    loss_G_contrastive_real_fake = multi_real_fake_contrastive_loss(
        proj_t_real, proj_t_fake, proj_f_real, proj_f_fake,
        proj_fuse_real, proj_fuse_fake, labels, opts
    )
    loss_G_contrastive_fake_fake = multi_class_contrastive_loss(
        proj_t_fake, proj_f_fake, proj_fuse_fake, labels, opts
    )

    loss_G_contrastive = (
            loss_G_contrastive_real_fake * opts.G_real_fake_coeff
             +
             loss_G_contrastive_fake_fake * opts.G_fake_fake_coeff
    )
    # 总生成器损失
    total_loss_G = loss_G_w + loss_G_cls + loss_G_contrastive

    return total_loss_G, loss_G_w, loss_G_cls, loss_G_contrastive