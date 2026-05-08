import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. 基础设置与数据加载
# ==========================================
dataset_path = './dataset/RML2016.10a_dict.pkl'

plt.rcParams['font.sans-serif'] = ['SimHei']  # 支持中文
plt.rcParams['axes.unicode_minus'] = False

print("正在加载数据集...")
with open(dataset_path, 'rb') as f:
    data = pickle.load(f, encoding='latin1')

# ==========================================
# 2. 绘制 QAM 星座图对比 (不同信噪比下的拓扑弥散)
# ==========================================
# 我们选取 18dB(极清晰), 6dB(中等), 0dB(模糊) 三个信噪比来观察退化过程
snr_list = [18, 6, 0]
qam_mods = ['QAM16', 'QAM64']

plt.figure(figsize=(15, 10))
print("正在绘制 QAM16 vs QAM64 星座图退化对比...")

# 因为每个切片只有 128 个点，点太少看不出完整的星座图矩阵
# 所以我们把前 20 个样本（20 * 128 = 2560 个点）拼接在一起画，让星座图更饱满
num_samples_to_concat = 20

for row, mod in enumerate(qam_mods):
    for col, snr in enumerate(snr_list):

        # 提取并拼接 I 和 Q 数据
        I_all = []
        Q_all = []
        for i in range(num_samples_to_concat):
            iq = data[(mod, snr)][i]
            I_all.extend(iq[0])
            Q_all.extend(iq[1])

        plt.subplot(2, 3, row * 3 + col + 1)

        # 绘制星座图散点 (alpha=0.3 增加透明度以显示密度)
        color = 'blue' if mod == 'QAM16' else 'red'
        plt.scatter(I_all, Q_all, s=5, alpha=0.3, c=color)

        # 设置固定的坐标轴范围，确保两者的对比是在同一尺度下
        plt.xlim([-2, 2])
        plt.ylim([-2, 2])

        # 画出十字坐标轴辅助线
        plt.axhline(0, color='black', linewidth=0.5, alpha=0.5)
        plt.axvline(0, color='black', linewidth=0.5, alpha=0.5)

        plt.title(f'{mod} (SNR = {snr}dB)', fontsize=14)
        if col == 0:
            plt.ylabel('Q路 (正交分量)', fontsize=12)
        if row == 1:
            plt.xlabel('I路 (同相分量)', fontsize=12)

        plt.grid(True, linestyle=':', alpha=0.6)

plt.tight_layout()
plt.savefig('Focus3_QAM_Constellation.png', dpi=300)
print("图三已保存: Focus3_QAM_Constellation.png")
plt.show()