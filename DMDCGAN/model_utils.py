import os
import torch
import torch.nn as nn
def weights_init(m):
    """ Custom weights initialization """
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)
    elif classname.find('InstanceNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)
def get_model_path(opts, model_type):
    """生成模型保存路径（model_type: 'G'或'D'）"""
    if model_type == 'G':
        net_name = "Generator"
    elif model_type == 'D':
        net_name = "Discriminator"
    else:
        raise ValueError("Invalid model type")
    filename = f"{net_name}"
    path = os.path.join(opts.model_save_path, filename)
    return path

def load_model(net, opts, path):
    """加载模型权重"""
    if os.path.exists(path):
        model_path = os.path.join(path, f'model_epoch_{opts.epoch_num}.pth')
        net.load_state_dict(torch.load(model_path,map_location=opts.device))
        print(f"Loaded model from {model_path}")
    else:
        print(f"No model found at {path}, initializing from scratch")
    return net

def save_model(net, path, epoch):
    """保存模型权重"""
    os.makedirs(path, exist_ok=True)
    model_path = os.path.join(path, f'model_epoch_{epoch}.pth')
    torch.save(net.state_dict(), model_path)
    print(f"Model saved to {model_path}")
