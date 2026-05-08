import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

dataset_path = './dataset/RML2016.10a_dict.pkl'

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

print("正在加载数据集...")
with open(dataset_path, 'rb') as f:
    data = pickle.load(f, encoding='latin1')

snr_list = [18, 6, 0]
qam_mods = ['QAM16', 'QAM64']
num_samples = 50  # 依然取 50 个样本拼接

plt.figure(figsize=(15, 10))

# 【核心修改1：大幅缩小坐标系范围】
# 将极限值从 0.035 缩小至 0.018，相当于把“镜头”拉近了 1 倍
# 落在 0.018 之外的零星边缘噪声点会被直接剔除，不参与绘图
axis_limit = 0.018

for row, mod in enumerate(qam_mods):
    for col, snr in enumerate(snr_list):
        I_all, Q_all = [], []
        for i in range(num_samples):
            iq = data[(mod, snr)][i]
            I_all.extend(iq[0])
            Q_all.extend(iq[1])

        plt.subplot(2, 3, row * 3 + col + 1)

        # 【核心修改2：增加 bins 精度】
        # 由于画面被放大了，我们将网格数提升到 80，让“荷包蛋”内部的纹理更细腻
        plt.hist2d(I_all, Q_all, bins=80, range=[[-axis_limit, axis_limit], [-axis_limit, axis_limit]], cmap='jet')

        # 强制锁死放大后的坐标轴
        plt.xlim([-axis_limit, axis_limit])
        plt.ylim([-axis_limit, axis_limit])

        plt.axhline(0, color='white', linewidth=1, alpha=0.5, linestyle='--')
        plt.axvline(0, color='white', linewidth=1, alpha=0.5, linestyle='--')

        plt.title(f'{mod} (SNR = {snr}dB)', fontsize=14)
        if col == 0: plt.ylabel('Q路 (正交分量)', fontsize=12)
        if row == 1: plt.xlabel('I路 (同相分量)', fontsize=12)

plt.tight_layout()
plt.savefig('Focus3_QAM_Heatmap_Zoomed.png', dpi=300)
print("【镜头放大版】热力星座图已保存: Focus3_QAM_Heatmap_Zoomed.png")
plt.show()