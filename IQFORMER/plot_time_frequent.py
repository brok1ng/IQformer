import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

# 1. 基础设置
dataset_path = './dataset/RML2016.10a_dict.pkl'  # 确保路径正确
target_snr = 18  # 选择 +18dB 高信噪比
sample_idx = 10  # 选第 10 个样本，和之前 STFT 保持一致，方便对比分析

classes = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'AM-DSB', 'AM-SSB', 'WBFM']

# 设置中文字体，防止图表标题乱码 (Windows一般用 SimHei)
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 2. 加载数据集
print("正在加载数据集...")
with open(dataset_path, 'rb') as f:
    data = pickle.load(f, encoding='latin1')

# ==========================================
# 第一部分：绘制【时域波形图】 (Time Domain)
# ==========================================
plt.figure(figsize=(16, 12))
print("正在绘制 时域波形图...")

for i, mod_type in enumerate(classes):
    # 取出 I 路和 Q 路数据
    iq_data = data[(mod_type, target_snr)][sample_idx]
    I_channel = iq_data[0]
    Q_channel = iq_data[1]

    plt.subplot(4, 3, i + 1)
    # 画 I 路 (实线) 和 Q 路 (虚线)
    plt.plot(I_channel, label='I路 (同相)', color='blue', linewidth=1.5)
    plt.plot(Q_channel, label='Q路 (正交)', color='red', linestyle='--', linewidth=1.5)

    plt.title(f'{mod_type} - 时域波形 (SNR={target_snr}dB)')
    plt.xlabel('时间 (采样点)')
    plt.ylabel('幅度')
    plt.grid(True, linestyle=':', alpha=0.6)
    if i == 0:  # 只在第一个图显示图例，避免太乱
        plt.legend(loc='upper right')

plt.tight_layout()
plt.savefig('Time_Domain_Modulations.png', dpi=300, bbox_inches='tight')
print("时域图保存成功：Time_Domain_Modulations.png")

# ==========================================
# 第二部分：绘制【频域频谱图】 (Frequency Domain)
# ==========================================
plt.figure(figsize=(16, 12))
print("正在绘制 频域功率谱图...")

for i, mod_type in enumerate(classes):
    iq_data = data[(mod_type, target_snr)][sample_idx]

    # 将 I/Q 融合成复数信号
    complex_signal = iq_data[0] + 1j * iq_data[1]

    # 计算 FFT (快速傅里叶变换)
    fft_val = np.fft.fft(complex_signal)
    # 将 0 频率移到坐标轴中心
    fft_shifted = np.fft.fftshift(fft_val)
    # 计算功率谱 (转为 dB 标度，加 1e-10 防止 log(0) 报错)
    power_spectrum = 20 * np.log10(np.abs(fft_shifted) + 1e-10)

    # 生成归一化频率轴 (-0.5 到 0.5)
    freqs = np.fft.fftshift(np.fft.fftfreq(128))

    plt.subplot(4, 3, i + 1)
    plt.plot(freqs, power_spectrum, color='green', linewidth=1.5)

    plt.title(f'{mod_type} - 频域频谱 (SNR={target_snr}dB)')
    plt.xlabel('归一化频率')
    plt.ylabel('幅度 (dB)')
    plt.grid(True, linestyle=':', alpha=0.6)

    # 限制 y 轴范围，让不同图之间看起来比例一致
    plt.ylim([-40, np.max(power_spectrum) + 10])

plt.tight_layout()
plt.savefig('Freq_Domain_Modulations.png', dpi=300, bbox_inches='tight')
print("频域图保存成功：Freq_Domain_Modulations.png")

plt.show()