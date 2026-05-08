"""
DroneRF迁移学习训练脚本
基于预训练IQFormer权重，在DroneRF数据集上进行三阶段微调
支持断点续训：--resume 自动加载checkpoint继续
"""
import os
import sys
import json
import argparse
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'IQFORMER'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from dataset.dataset_dronerf import DroneRFDataset, DRONE_CLASSES
from model.IQFormerDroneRF import IQFormerDroneRF

# GPU优化
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('high')


def train_one_epoch(model, loader, optimizer, criterion_cls, device, phase='train', scaler=None, use_amp=False):
    model.train() if phase == 'train' else model.eval()
    total_loss = 0
    all_pred, all_true = [], []
    n = 0

    for iq, stft, label in tqdm(loader, desc=f'{phase}', leave=False):
        iq = iq.to(device, non_blocking=True)
        stft = stft.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)
        bs = iq.size(0)

        if phase == 'train':
            optimizer.zero_grad()

        if use_amp and device.startswith('cuda'):
            with torch.amp.autocast('cuda'):
                cls_out, _ = model(iq, stft)
                loss = criterion_cls(cls_out, label)
            if phase == 'train':
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        else:
            cls_out, _ = model(iq, stft)
            loss = criterion_cls(cls_out, label)
            if phase == 'train':
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * bs
        n += bs
        pred = cls_out.argmax(1).cpu().numpy()
        all_pred.extend(pred)
        all_true.extend(label.cpu().numpy())

    avg_loss = total_loss / n if n > 0 else 0
    acc = accuracy_score(all_true, all_pred) if all_true else 0
    f1 = f1_score(all_true, all_pred, average='macro') if all_true else 0
    return avg_loss, acc, f1, all_true, all_pred


def freeze_backbone(model):
    for name, param in model.named_parameters():
        if not name.startswith('backbone.head') and not name.startswith('rf_head'):
            param.requires_grad = False


def unfreeze_last_stage(model):
    for name, param in model.named_parameters():
        if 'backbone.network.2' in name or 'backbone.head' in name or 'rf_head' in name:
            param.requires_grad = True


def unfreeze_all(model):
    for param in model.parameters():
        param.requires_grad = True


def get_trainable_params(model):
    return [p for p in model.parameters() if p.requires_grad]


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


def save_checkpoint(model, optimizer, scheduler, scaler, phase, epoch, best_val_acc, patience_counter, path):
    """保存完整训练状态"""
    ckpt = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict() if scheduler else None,
        'scaler': scaler.state_dict() if scaler else None,
        'phase': phase,
        'epoch': epoch,
        'best_val_acc': best_val_acc,
        'patience_counter': patience_counter,
    }
    torch.save(ckpt, path)


def load_checkpoint(path, model, device):
    """加载训练状态，返回 (phase, epoch, best_val_acc, patience_counter, optimizer_state, scheduler_state, scaler_state)"""
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt['model'])
    return {
        'phase': ckpt.get('phase', 1),
        'epoch': ckpt.get('epoch', 0),
        'best_val_acc': ckpt.get('best_val_acc', 0),
        'patience_counter': ckpt.get('patience_counter', 0),
        'optimizer_state': ckpt.get('optimizer', None),
        'scheduler_state': ckpt.get('scheduler', None),
        'scaler_state': ckpt.get('scaler', None),
    }


def main():
    parser = argparse.ArgumentParser(description='DroneRF Transfer Learning')
    parser.add_argument('--data_root', type=str,
                        default=r'E:\基于听觉注意力的电磁信号处理方法\droneRFb\twin_droneRFa\twin_droneRF')
    parser.add_argument('--pretrained', type=str,
                        default=r'E:\基于听觉注意力的电磁信号处理方法\IQFORMER\save_models\model_2016.10a_60_256_0.001_IQFormer\weight.pt')
    parser.add_argument('--save_dir', type=str,
                        default=r'E:\基于听觉注意力的电磁信号处理方法\IQFORMER\save_models\model_dronerf')
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--seg_len', type=int, default=128)
    parser.add_argument('--n_seg_per_file', type=int, default=20)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--phase1_epochs', type=int, default=15)
    parser.add_argument('--phase2_epochs', type=int, default=25)
    parser.add_argument('--phase3_epochs', type=int, default=15)
    parser.add_argument('--lr1', type=float, default=1e-3)
    parser.add_argument('--lr2', type=float, default=1e-4)
    parser.add_argument('--lr3', type=float, default=1e-5)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--use_amp', action='store_true', default=True)
    parser.add_argument('--resume', action='store_true', default=False, help='Resume from checkpoint')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    log_path = os.path.join(args.save_dir, 'training_log.txt')
    log_f = open(log_path, 'a' if args.resume else 'w', encoding='utf-8')

    def log(msg):
        print(msg)
        log_f.write(msg + '\n')
        log_f.flush()

    log(f'\n{"="*60}')
    log(f'Device: {args.device}')
    log(f'Batch size: {args.batch_size}, Num workers: {args.num_workers}, Seg/file: {args.n_seg_per_file}')

    # === 数据加载 ===
    train_dir = os.path.join(args.data_root, 'train')
    test_dir = os.path.join(args.data_root, 'test')
    train_label = os.path.join(args.data_root, 'train_labels.txt')
    test_label = os.path.join(args.data_root, 'test_labels.txt')

    train_ds = DroneRFDataset(train_dir, train_label, args.seg_len,
                              args.n_seg_per_file, is_train_label=True)
    test_ds = DroneRFDataset(test_dir, test_label, args.seg_len,
                             args.n_seg_per_file, is_train_label=False)

    n_train = int(0.8 * len(train_ds))
    n_val = len(train_ds) - n_train
    train_subset, val_subset = torch.utils.data.random_split(train_ds, [n_train, n_val])

    use_pin = args.device.startswith('cuda')
    nw = args.num_workers
    pf = 4 if nw > 0 else 2  # prefetch_factor: 预取batch数
    train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True,
                              num_workers=nw, pin_memory=use_pin, persistent_workers=nw > 0,
                              prefetch_factor=pf, drop_last=True)
    val_loader = DataLoader(val_subset, batch_size=args.batch_size, shuffle=False,
                            num_workers=nw, pin_memory=use_pin, persistent_workers=nw > 0,
                            prefetch_factor=pf)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=nw, pin_memory=use_pin, persistent_workers=nw > 0,
                             prefetch_factor=pf)
    log(f'Train: {n_train}, Val: {n_val}, Test: {len(test_ds)}')

    # === 模型 ===
    model = IQFormerDroneRF(num_classes=13, num_rf_params=3)
    use_amp = args.use_amp and args.device.startswith('cuda')
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    criterion_cls = nn.CrossEntropyLoss()
    scheduler = None

    # === 断点续训 or 从头开始 ===
    ckpt_path = os.path.join(args.save_dir, 'checkpoint.pt')
    start_phase, start_epoch, best_val_acc, patience_counter = 1, 0, 0, 0

    if args.resume and os.path.exists(ckpt_path):
        log(f'Resuming from {ckpt_path}')
        state = load_checkpoint(ckpt_path, model, args.device)
        start_phase = state['phase']
        start_epoch = state['epoch'] + 1  # 从下一个epoch开始
        best_val_acc = state['best_val_acc']
        patience_counter = state['patience_counter']
        log(f'Resumed: phase={start_phase}, epoch={start_epoch}, best_val_acc={best_val_acc:.4f}')
    else:
        loaded, skipped = model.load_pretrained(args.pretrained, device=args.device)
        log(f'Pretrained loaded: {loaded} keys, skipped: {skipped} keys')

    model = model.to(args.device)
    if use_amp:
        log(f'AMP enabled, GPU: {torch.cuda.get_device_name(0)}')

    # === Phase 1: Linear Probe ===
    if start_phase <= 1:
        log('\n=== Phase 1: Linear Probe ===')
        freeze_backbone(model)
        optimizer = torch.optim.AdamW(get_trainable_params(model), lr=args.lr1)
        if start_phase == 1 and start_epoch > 0 and state.get('optimizer_state'):
            optimizer.load_state_dict(state['optimizer_state'])

        ep_start = start_epoch if start_phase == 1 else 0
        for epoch in range(ep_start, args.phase1_epochs):
            t_loss, t_acc, t_f1, _, _ = train_one_epoch(
                model, train_loader, optimizer, criterion_cls, args.device, 'train', scaler, use_amp)
            v_loss, v_acc, v_f1, _, _ = train_one_epoch(
                model, val_loader, optimizer, criterion_cls, args.device, 'val', scaler, use_amp)
            log(f'[P1] Epoch {epoch+1}/{args.phase1_epochs} | '
                f'Train Loss={t_loss:.4f} Acc={t_acc:.4f} F1={t_f1:.4f} | '
                f'Val Loss={v_loss:.4f} Acc={v_acc:.4f} F1={v_f1:.4f}')

            if v_acc > best_val_acc:
                best_val_acc = v_acc
                patience_counter = 0
                torch.save(model.state_dict(), os.path.join(args.save_dir, 'weight.pt'))
                log(f'  -> Saved best model (val_acc={v_acc:.4f})')
            else:
                patience_counter += 1

            save_checkpoint(model, optimizer, None, scaler, 1, epoch, best_val_acc, patience_counter, ckpt_path)
            log(f'  -> Checkpoint saved (phase=1, epoch={epoch})')

        start_phase = 2
        start_epoch = 0

    # === Phase 2: Fine-tune top layers ===
    if start_phase <= 2:
        log('\n=== Phase 2: Fine-tune Top Layers ===')
        unfreeze_last_stage(model)
        optimizer = torch.optim.AdamW(get_trainable_params(model), lr=args.lr2)
        scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=3, min_lr=5e-6)
        patience_counter = 0

        ep_start = start_epoch if start_phase == 2 else 0
        for epoch in range(ep_start, args.phase2_epochs):
            t_loss, t_acc, t_f1, _, _ = train_one_epoch(
                model, train_loader, optimizer, criterion_cls, args.device, 'train', scaler, use_amp)
            v_loss, v_acc, v_f1, _, _ = train_one_epoch(
                model, val_loader, optimizer, criterion_cls, args.device, 'val', scaler, use_amp)
            scheduler.step(v_loss)
            log(f'[P2] Epoch {epoch+1}/{args.phase2_epochs} | '
                f'Train Loss={t_loss:.4f} Acc={t_acc:.4f} F1={t_f1:.4f} | '
                f'Val Loss={v_loss:.4f} Acc={v_acc:.4f} F1={v_f1:.4f}')

            if v_acc > best_val_acc:
                best_val_acc = v_acc
                patience_counter = 0
                torch.save(model.state_dict(), os.path.join(args.save_dir, 'weight.pt'))
                log(f'  -> Saved best model (val_acc={v_acc:.4f})')
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    log(f'  -> Early stopping at epoch {epoch+1}')
                    break

            save_checkpoint(model, optimizer, scheduler, scaler, 2, epoch, best_val_acc, patience_counter, ckpt_path)

        start_phase = 3
        start_epoch = 0

    # === Phase 3: Full fine-tuning ===
    if start_phase <= 3:
        log('\n=== Phase 3: Full Fine-tuning ===')
        unfreeze_all(model)
        optimizer = torch.optim.AdamW(get_trainable_params(model), lr=args.lr3, weight_decay=1e-4)
        scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=3, min_lr=1e-6)
        patience_counter = 0

        ep_start = start_epoch if start_phase == 3 else 0
        for epoch in range(ep_start, args.phase3_epochs):
            t_loss, t_acc, t_f1, _, _ = train_one_epoch(
                model, train_loader, optimizer, criterion_cls, args.device, 'train', scaler, use_amp)
            v_loss, v_acc, v_f1, _, _ = train_one_epoch(
                model, val_loader, optimizer, criterion_cls, args.device, 'val', scaler, use_amp)
            scheduler.step(v_loss)
            log(f'[P3] Epoch {epoch+1}/{args.phase3_epochs} | '
                f'Train Loss={t_loss:.4f} Acc={t_acc:.4f} F1={t_f1:.4f} | '
                f'Val Loss={v_loss:.4f} Acc={v_acc:.4f} F1={v_f1:.4f}')

            if v_acc > best_val_acc:
                best_val_acc = v_acc
                patience_counter = 0
                torch.save(model.state_dict(), os.path.join(args.save_dir, 'weight.pt'))
                log(f'  -> Saved best model (val_acc={v_acc:.4f})')
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    log(f'  -> Early stopping at epoch {epoch+1}')
                    break

            save_checkpoint(model, optimizer, scheduler, scaler, 3, epoch, best_val_acc, patience_counter, ckpt_path)

    # === 测试 ===
    log('\n=== Test Evaluation ===')
    model.load_state_dict(torch.load(os.path.join(args.save_dir, 'weight.pt'), map_location=args.device))
    test_loss, test_acc, test_f1, y_true, y_pred = train_one_epoch(
        model, test_loader, criterion_cls, args.device, 'test', scaler, use_amp)
    log(f'Test Loss={test_loss:.4f} Acc={test_acc:.4f} F1={test_f1:.4f}')

    cm = confusion_matrix(y_true, y_pred, normalize='true')
    plot_confusion_matrix(cm, DRONE_CLASSES, 'DroneRF Confusion Matrix',
                          os.path.join(args.save_dir, 'confusion_matrix.png'))

    log(f'\nBest Val Accuracy: {best_val_acc:.4f}')
    log(f'Test Accuracy: {test_acc:.4f}')
    log(f'Test F1 (macro): {test_f1:.4f}')
    log_f.close()
    print(f'Training complete. Log: {log_path}')


if __name__ == '__main__':
    main()
