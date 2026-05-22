import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import csv
from joblib import load
from torch.utils.data import DataLoader
from configuration import get_config
from data_utils import load_all_data_classifier
import os
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import numpy as np
from CNN1D import CNN1D
from ResNet1D import resnet152,resnet101,resnet50,resnet34,resnet18
from Discriminator import Discriminator

def visualize_with_tsne(classifier, data_loader, device, epoch, augument_samples, save_path):
    classifier.eval()
    features = []
    labels = []
    with torch.no_grad():
        for data, label in data_loader:
            data = data.to(device)
            _, feature = classifier(data)
            features.append(feature.cpu().numpy())
            labels.append(label.numpy())

    # 合并所有批次的数据
    features = np.concatenate(features, axis=0)
    labels = np.concatenate(labels, axis=0)

    # 应用t-SNE降维
    tsne = TSNE(n_components=2, perplexity=20, learning_rate=150, random_state=42)
    features_2d = tsne.fit_transform(features)

    # 绘制t-SNE图
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], c=labels, cmap='tab10', alpha=0.7)
    plt.colorbar(scatter)
    plt.title(f't-SNE Visualization - Epoch {epoch}, Samples {augument_samples}')
    plt.xlabel('Dimension 1')
    plt.ylabel('Dimension 2')

    os.makedirs(save_path, exist_ok=True)
    plt.savefig(os.path.join(save_path, f'tsne_epoch_{epoch}_samples_{augument_samples}.png'))
    plt.show()
def build_and_train_discriminator(classifier, train_loader, val_loader, opts, augument_samples):
    criterion = nn.CrossEntropyLoss()
    initialize_weights(classifier)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=opts.classifier_lr, betas=(0.5, 0.9))
    return train_discriminator(classifier, train_loader, val_loader, optimizer, criterion, opts, augument_samples)

def initialize_weights(model):
    for layer in model.modules():
        if isinstance(layer, (nn.Conv1d, nn.Linear)):
            nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0)

def evaluate_model(classifier, val_loader, criterion, device):
    classifier.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for data, labels in val_loader:
            data, labels = data.to(device), labels.to(device)
            cls_out,_ = classifier(data)
            loss = criterion(cls_out, labels)
            val_loss += loss.item()
            probabilities = F.softmax(cls_out, dim=1)
            predictions = torch.argmax(probabilities, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    accuracy = correct / total * 100
    return val_loss, accuracy

def train_discriminator(classifier, train_loader, val_loader, optimizer, criterion, opts, augument_samples):
    classifier_epochs = opts.classifier_epochs
    device = opts.device
    classifier.train()
    train_losses = []
    train_accuracies = []
    val_losses = []
    val_accuracies = []
    best_val_accuracy = 0.0
    best_model_state = None

    for epoch in range(1,classifier_epochs+1):
        total_loss = 0.0
        correct = 0
        total = 0
        classifier.train()
        for data, labels in train_loader:
            data, labels = data.to(device), labels.to(device)

            optimizer.zero_grad()
            cls_out,_ = classifier(data)
            loss = criterion(cls_out, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            probabilities = F.softmax(cls_out, dim=1)
            predictions = torch.argmax(probabilities, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        train_accuracy = correct / total * 100
        train_losses.append(total_loss)
        train_accuracies.append(train_accuracy)
        # 验证集评估
        val_loss, val_accuracy = evaluate_model(classifier, val_loader, criterion, device)
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)
        print(
            f"Epoch [{epoch}/{classifier_epochs}] - Train Loss: {total_loss:.4f}, Train Acc: {train_accuracy:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.2f}%")
        # 基于验证集的准确率进行模型保存
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_model_state = classifier.state_dict()
        if epoch % 50 == 0 or epoch == classifier_epochs:
            print("t-SNE visualizing...")
            visualize_with_tsne(
                classifier,
                val_loader,
                device,
                epoch,
                augument_samples,
                opts.classifier_TSNE_save_path
            )
            print("t-SNE visualize complete!")
    classifier_save_path = opts.classifier_model_save_path
    os.makedirs(classifier_save_path, exist_ok=True)
    model_path = os.path.join(classifier_save_path, f'discriminator_{augument_samples}_{classifier_epochs}.pth')
    torch.save(best_model_state, model_path)

    os.makedirs(opts.classifier_loss_save_path, exist_ok=True)
    csv_save_path = os.path.join(opts.classifier_loss_save_path, f"discriminator_{augument_samples}.csv")
    # 保存训练指标
    with open(csv_save_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Epoch", "Train Loss","Train Accuracy","Val Loss", "Val Accuracy"])
        for epoch, (t_loss,t_acc,v_loss, v_acc) in enumerate(zip(train_losses,train_accuracies,val_losses, val_accuracies), 1):
            writer.writerow([epoch, t_loss, t_acc, v_loss, v_acc])

    return train_losses,train_accuracies,val_losses, val_accuracies

if __name__ == "__main__":
    torch.cuda.manual_seed(42)
    random.seed(42)
    opts = get_config()
    print(f"device:{opts.device}")
    train_data, test_data, valid_data = load_all_data_classifier(opts.data_path, opts)

    test_loader = DataLoader(test_data, batch_size=opts.batch_size, shuffle=False, pin_memory=True,drop_last=True)
    val_loader = DataLoader(valid_data, batch_size=opts.batch_size, shuffle=False,pin_memory=True,drop_last=True)
    print("Data 加载成功")

    # classifier = CNN1D(opts.classifier_conv_archs,num_classes=opts.num_classes,batch_size=opts.batch_size).to(opts.device)
    # classifier = resnet101().to(opts.device)
    # classifier = resnet34().to(opts.device)
    classifier = Discriminator(opts).to(opts.device)
    custom_datasets = {}
    custom_loaders = {}
    for sample_config in opts.augmentation_configs:
        custom_datasets[sample_config['name']] = load(f'Augmented_Data/augmented_dataset_{sample_config["name"]}')
        custom_loaders[sample_config['name']] = DataLoader(custom_datasets[sample_config['name']],batch_size=opts.batch_size, shuffle=True, pin_memory=True,drop_last=True)

    ############################## Train classifiers ####################################
    results = {}
    for config in opts.augmentation_configs:
        if config['name'] in ['50','100', '200' ] and config['name'] in custom_loaders:
            config_name = config['name']
            print(f"\nTraining classifier for {config_name} samples...")
            train_losses,train_accuracies,val_losses, val_accuracies = build_and_train_discriminator(classifier,custom_loaders[config_name],val_loader,opts,int(config_name))
            plt.figure(figsize=(12, 6))
            plt.subplot(1, 2, 1)
            plt.plot(train_losses, label=f"Classifier train_losses", color='blue')
            plt.plot(val_losses, label=f"Classifier val_losses", color='red')
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.title('Classifier losses')
            plt.legend()
            plt.subplot(1, 2, 2)
            plt.plot(train_accuracies, label=f"Classifier train_accuracies", color='blue')
            plt.plot(val_accuracies, label=f"Classifier val_accuracies", color='red')
            plt.xlabel("Epoch")
            plt.ylabel("Accuracy")
            plt.title('Classifier accuracies')
            plt.legend()
            plt.tight_layout ()
            plt.savefig(os.path.join(opts.classifier_loss_save_path, f"classifier_{config_name}_loss_accuracy.png"))
            plt.show()
            results[config_name] = {'train losses':train_losses,"train_accuracies":train_accuracies,"val_losses":val_losses,"val_accuracies":val_accuracies}
            print(f"Training classifier for {config_name} samples complete!")