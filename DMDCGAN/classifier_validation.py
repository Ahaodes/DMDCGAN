import matplotlib.pyplot as plt
import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, precision_score, recall_score, f1_score

from configuration import get_config
from CNN1D import CNN1D
from ResNet1D import resnet50,resnet34
from DMDCGAN.DMDCGAN import Discriminator
from Discriminator import PrunedClassifier
from data_utils import load_all_data_classifier

# 从数据加载器中提取特定类别的样本，方便进行针对性的模型评估
def filter_data_loader(data_loader, target_labels, device='cpu'):
    filtered_data = []
    for data, labels in data_loader:
        mask = torch.tensor([label in target_labels for label in labels], dtype=torch.bool, device=device)
        filtered_data.extend([(data[i], labels[i]) for i in range(len(labels)) if mask[i]])
    return DataLoader(filtered_data, batch_size=data_loader.batch_size, shuffle=False)

def calculate_metrics_for_labels(classifier, data_loader, target_labels, label_mapping, device='cpu'):
    filtered_loader = filter_data_loader(data_loader, target_labels, device)
    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for data, labels in filtered_loader:
            data = data.to(device)
            class_logits,_ = classifier(data)
            predictions = torch.argmax(class_logits, dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    precision = precision_score(all_labels, all_predictions, labels=target_labels, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_predictions, labels=target_labels, average='weighted', zero_division=0)
    f1 = f1_score(all_labels, all_predictions, labels=target_labels, average='weighted', zero_division=0)
    sensitivity = recall
    cm = confusion_matrix(all_labels, all_predictions, labels=target_labels)
    specificity = np.mean([cm[i, i] / (cm[:, i].sum() + 1e-8) for i in range(len(cm))])

    reverse_label_mapping = {v: k for k, v in label_mapping.items()}
    label_names = [reverse_label_mapping[i] for i in target_labels]

    return precision, recall, f1, sensitivity, specificity, cm, label_names

def calculate_accuracy(classifier, data_loader, device='cpu'):
    correct = 0
    total = 0

    with torch.no_grad():
        for data, labels in data_loader:
            data, labels = data.to(device), labels.to(device)
            class_logits,_ = classifier(data)
            predictions = torch.argmax(class_logits, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total * 100
    return accuracy

def calculate_metrics(classifier, data_loader, label_mapping, device='cpu', epoch=None):
    all_labels = []
    all_predictions = []
    label_counts = {}

    # Count occurrences of each label in the dataset
    for _, labels in data_loader:
        for label in labels:
            label = label.item()
            label_counts[label] = label_counts.get(label, 0) + 1
    print(f"Label counts: {label_counts}")

    with torch.no_grad():
        for data, labels in data_loader:
            data, labels = data.to(device), labels.to(device)
            class_logits,_ = classifier(data)
            predictions = torch.argmax(class_logits, dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    precision = precision_score(all_labels, all_predictions, average='weighted')
    recall = recall_score(all_labels, all_predictions, average='weighted')
    f1 = f1_score(all_labels, all_predictions, average='weighted')
    sensitivity = recall
    cm = confusion_matrix(all_labels, all_predictions)
    sorted_labels = sorted(label_counts.keys())
    # reverse_label_mapping = {v: k for k, v in label_mapping.items()}
    print(label_counts.keys())
    print(sorted_labels)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=sorted_labels)
    specificity = np.mean([cm[i, i] / (cm[:, i].sum() + 1e-8) for i in range(len(cm))])
    disp.plot(cmap='Blues', colorbar=True)
    plt.title("Confusion Matrix", fontsize=12)
    plt.savefig(f'Confusion_Matrix_{epoch}.png', dpi=800)
    plt.show()

    return precision, recall, f1, sensitivity, specificity

if __name__ == "__main__":
    plt.rcParams['font.family']='Times New Roman'
    plt.rcParams['font.size'] = 12
    torch.cuda.manual_seed(42)
    opts = get_config()
    device = opts.device
    train_data, test_data, valid_data = load_all_data_classifier(opts.data_path, opts)
    test_loader = DataLoader(test_data, batch_size=opts.batch_size, shuffle=False, pin_memory=True, drop_last=True)
    val_loader = DataLoader(valid_data, batch_size=opts.batch_size, shuffle=False, pin_memory=True, drop_last=False)
    # for num_samples in [50,100,200,500,1000]: #opts.evaluation_sample_configs
    print(f"\n{'='*50}")
    print(f"Evaluating model trained on 50 samples:")
    print(f"{'='*50}")
    epoch = 550
    weight_path = f'Model_Weights/GAN_Models/Discriminator/model_epoch_{epoch}.pth'

    # classifier = resnet34().to(opts.device)
    # classifier.load_state_dict(torch.load('Model_Weights/Classifier/resnet34_50_200.pth', map_location=opts.device))
    netD = Discriminator(opts).to(opts.device)
    netD.load_state_dict(torch.load(weight_path, map_location=opts.device))
    classifier = PrunedClassifier(netD).to(opts.device)
    classifier.eval()

    accuracy = calculate_accuracy(classifier, val_loader, device=device)
    precision, recall, f1, sensitivity, specificity = calculate_metrics(classifier,val_loader,opts.label_mapping,device=device,epoch= epoch)

    print(f"Classification Accuracy: {accuracy:.2f}%")
    print(f"Precision: {precision:.2f}")
    print(f"Recall (Sensitivity): {recall:.2f}")
    print(f"F1-Score: {f1:.2f}")
    print(f"Specificity: {specificity:.2f}")