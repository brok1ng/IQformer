import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from torch import Tensor
from scipy.signal import stft
from tqdm import tqdm


DRONE_CLASSES = ['A1', 'A2', 'B', 'C1', 'C2', 'D1', 'D2', 'E1', 'E2', 'F1', 'F2', 'G1', 'G2']
CLASS_TO_IDX = {c: i for i, c in enumerate(DRONE_CLASSES)}


def parse_train_labels(label_path):
    labels = {}
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                labels[parts[0]] = CLASS_TO_IDX.get(parts[1], -1)
    return labels


def parse_test_labels(label_path, num_classes=13):
    entries = []
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                entries.append((parts[0], int(parts[1])))
    entries.sort(key=lambda x: x[1])
    total = len(entries)
    per_class = total // num_classes
    labels = {}
    for i, (fname, _) in enumerate(entries):
        labels[fname] = min(i // per_class, num_classes - 1)
    return labels


class DroneRFDataset(Dataset):
    """
    DroneRF数据集：初始化时预加载所有分段到内存，直接存储为torch.Tensor
    避免__getitem__中的numpy copy和Tensor转换开销
    返回: (IQ [2,128], STFT [1,32,128], label)
    """
    def __init__(self, data_dir, label_path, seg_len=128, n_seg_per_file=20,
                 is_train_label=True, transform=None):
        self.seg_len = seg_len
        self.n_seg = n_seg_per_file
        self.transform = transform

        # 解析标签
        if is_train_label:
            file_labels = parse_train_labels(label_path)
        else:
            file_labels = parse_test_labels(label_path)

        # 收集有效文件
        files = []
        labels = []
        for fname in sorted(os.listdir(data_dir)):
            if fname.endswith('.mat') and fname in file_labels and file_labels[fname] >= 0:
                files.append(os.path.join(data_dir, fname))
                labels.append(file_labels[fname])

        print(f'Loading {len(files)} files x {n_seg_per_file} segments...')

        # 预加载所有分段到内存，直接存为Tensor
        iq_list = []
        stft_list = []
        label_list = []

        for file_idx in tqdm(range(len(files)), desc='Preloading'):
            filepath = files[file_idx]
            label = labels[file_idx]
            with h5py.File(filepath, 'r') as f:
                I = f['I'][:].flatten()
                Q = f['Q'][:].flatten()

            total_len = len(I)
            for _ in range(self.n_seg):
                if total_len <= self.seg_len:
                    iq_seg = np.zeros((2, self.seg_len), dtype=np.float32)
                    iq_seg[0, :total_len] = I
                    iq_seg[1, :total_len] = Q
                else:
                    start = np.random.randint(0, total_len - self.seg_len)
                    iq_seg = np.stack([I[start:start+seg_len], Q[start:start+seg_len]], axis=0)

                # 功率归一化
                power = np.sqrt(np.mean(iq_seg[0]**2 + iq_seg[1]**2))
                if power > 0:
                    iq_seg = iq_seg / power

                # STFT
                _, _, stp = stft(iq_seg[0, :], 200000, 'blackman', 31, 30, 128)
                stft_tensor = np.expand_dims(np.abs(stp[:32, :]), 0).astype(np.float32)

                iq_list.append(iq_seg)
                stft_list.append(stft_tensor)
                label_list.append(label)

        # 一次性转为Tensor，__getitem__直接切片无需copy
        self.iq_segments = torch.from_numpy(np.array(iq_list, dtype=np.float32))
        self.stft_segments = torch.from_numpy(np.array(stft_list, dtype=np.float32))
        self.labels = torch.tensor(label_list, dtype=torch.long)

        print(f'DroneRFDataset: {len(self.labels)} samples, '
              f'iq={self.iq_segments.shape}, stft={self.stft_segments.shape}, '
              f'memory={self.iq_segments.nelement() * 4 / 1024**2:.1f} MB')

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # 直接返回tensor切片（view，零拷贝），不走numpy
        iq = self.iq_segments[idx]
        stft_t = self.stft_segments[idx]
        if self.transform:
            iq = self.transform(iq)
        return iq, stft_t, self.labels[idx]
