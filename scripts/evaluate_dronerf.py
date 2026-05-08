"""
DroneRF评估脚本
评估指标：accuracy, per-class F1, confusion matrix, t-SNE可视化, RF参数估计
"""
import os
import sys
import argparse
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'IQFORMER'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from dataset.dataset_dronerf import DroneRFDataset, DRONE_CLASSES
from model.IQFormerDroneRF import IQFormerDroneRF
from utils.rf_parameter_estimation import extract_rf_params


def extract_all_features(model, loader, device):
    """提取所有样本的64维特征和预测"""
    model.eval()
    features, preds, labels = [], [], []
    with torch.no_grad():
        for iq, stft, label in loader:
            iq, stft = iq.to(device), stft.to(device)
            feat = model.extract_features(iq, stft)
            cls_out = model.forward_cls(iq, stft)
            features.append(feat.cpu().numpy())
            preds.append(cls_out.argmax(1).cpu().numpy())
            labels.append(label.numpy() if isinstance(label, torch.Tensor) else np.array(label))
    return np.concatenate(features), np.concatenate(preds), np.concatenate(labels)


def plot_tsne(features, labels, class_names, save_path):
    """t-SNE可视化"""
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    emb = tsne.fit_transform(features)
    plt.figure(figsize=(12, 10))
    colors = plt.cm.tab20(np.linspace(0, 1, len(class_names)))
    for i, name in enumerate(class_names):
        mask = labels == i
        plt.scatter(emb[mask, 0], emb[mask, 1], c=[colors[i]], label=name, s=10, alpha=0.6)
    plt.legend(markerscale=3)
    plt.title('t-SNE of DroneRF Features')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_confusion_matrix(cm, classes, title, save_path):
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def evaluate_rf_params(data_dir, label_path, is_train_label, n_samples=100):
    """评估RF参数估计"""
    from dataset.dataset_dronerf import parse_train_labels, parse_test_labels
    import h5py

    if is_train_label:
        file_labels = parse_train_labels(label_path)
    else:
        file_labels = parse_test_labels(label_path)

    files = sorted([f for f in os.listdir(data_dir) if f.endswith('.mat')])
    files = [f for f in files if f in file_labels][:n_samples]

    cfo_list, bw_list, snr_list = [], [], []
    for fname in files:
        fpath = os.path.join(data_dir, fname)
        with h5py.File(fpath, 'r') as f:
            I = f['I'][:].flatten()
            Q = f['Q'][:].flatten()
        iq = np.stack([I, Q], axis=0)
        # 取前128样本估算
        seg = iq[:, :128]
        power = np.sqrt(np.mean(seg[0]**2 + seg[1]**2))
        if power > 0:
            seg = seg / power
        params = extract_rf_params(seg)
        cfo_list.append(params[0])
        bw_list.append(params[1])
        snr_list.append(params[2])

    return np.array(cfo_list), np.array(bw_list), np.array(snr_list)


def main():
    parser = argparse.ArgumentParser(description='DroneRF Evaluation')
    parser.add_argument('--data_root', type=str,
                        default=r'E:\基于听觉注意力的电磁信号处理方法\droneRFb\twin_droneRFa\twin_droneRF')
    parser.add_argument('--model_path', type=str,
                        default=r'E:\基于听觉注意力的电磁信号处理方法\IQFORMER\save_models\model_dronerf\weight.pt')
    parser.add_argument('--save_dir', type=str,
                        default=r'E:\基于听觉注意力的电磁信号处理方法\IQFORMER\save_models\model_dronerf')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--seg_len', type=int, default=128)
    parser.add_argument('--n_seg_per_file', type=int, default=50)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    # === 加载模型 ===
    model = IQFormerDroneRF(num_classes=13, num_rf_params=3)
    model.load_state_dict(torch.load(args.model_path, map_location=args.device))
    model = model.to(args.device)
    print(f'Loaded model from {args.model_path}')

    # === 加载测试数据 ===
    test_dir = os.path.join(args.data_root, 'test')
    test_label = os.path.join(args.data_root, 'test_labels.txt')
    test_ds = DroneRFDataset(test_dir, test_label, args.seg_len,
                             args.n_seg_per_file, is_train_label=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # === 分类评估 ===
    features, preds, labels = extract_all_features(model, test_loader, args.device)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average='macro')
    print(f'Test Accuracy: {acc:.4f}')
    print(f'Test F1 (macro): {f1:.4f}')
    print('\nClassification Report:')
    print(classification_report(labels, preds, target_names=DRONE_CLASSES, digits=4))

    # 混淆矩阵
    cm = confusion_matrix(labels, preds, normalize='true')
    plot_confusion_matrix(cm, DRONE_CLASSES, 'DroneRF Test Confusion Matrix',
                          os.path.join(args.save_dir, 'eval_confusion_matrix.png'))
    print('Confusion matrix saved.')

    # === t-SNE可视化 ===
    plot_tsne(features, labels, DRONE_CLASSES,
              os.path.join(args.save_dir, 'tsne_features.png'))
    print('t-SNE visualization saved.')

    # === RF参数估计 ===
    print('\n=== RF Parameter Estimation ===')
    cfo, bw, snr = evaluate_rf_params(test_dir, test_label, False, n_samples=50)
    print(f'CFO: mean={np.mean(cfo):.2f} Hz, std={np.std(cfo):.2f} Hz')
    print(f'Bandwidth: mean={np.mean(bw):.2f} Hz, std={np.std(bw):.2f} Hz')
    print(f'SNR: mean={np.mean(snr):.2f} dB, std={np.std(snr):.2f} dB')

    # 保存评估结果
    with open(os.path.join(args.save_dir, 'eval_results.txt'), 'w', encoding='utf-8') as f:
        f.write(f'Test Accuracy: {acc:.4f}\n')
        f.write(f'Test F1 (macro): {f1:.4f}\n\n')
        f.write('Classification Report:\n')
        f.write(classification_report(labels, preds, target_names=DRONE_CLASSES, digits=4))
        f.write(f'\nRF Parameters:\n')
        f.write(f'CFO: mean={np.mean(cfo):.2f} Hz, std={np.std(cfo):.2f} Hz\n')
        f.write(f'Bandwidth: mean={np.mean(bw):.2f} Hz, std={np.std(bw):.2f} Hz\n')
        f.write(f'SNR: mean={np.mean(snr):.2f} dB, std={np.std(snr):.2f} dB\n')
    print(f'Results saved to {os.path.join(args.save_dir, "eval_results.txt")}')


if __name__ == '__main__':
    main()
