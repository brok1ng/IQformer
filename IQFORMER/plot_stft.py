import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# 1. 基础设置
dataset_path = './dataset/RML2016.10a_dict.pkl'  # 确保路径正确
target_snr = 18  # 选择 +18dB 的高信噪比数据，这样能看清信号本来的面貌，不受噪声干扰

classes = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'AM-DSB', 'AM-SSB', 'WBFM']

# 2. 加载数据集 (处理 Python2/3 编码问题)
print("正在加载数据集...")
with open(dataset_path, 'rb') as f:
    data = pickle.load(f, encoding='latin1')

# 3. 准备画图 (画一个 4行3列 的大图)
plt.figure(figsize=(15, 12))
plt.rcParams['font.sans-serif'] = ['SimHei']  # 尝试支持中文标题
plt.rcParams['axes.unicode_minus'] = False

print(f"正在绘制 SNR={target_snr}dB 的信号 STFT 时频图...")

for i, mod_type in enumerate(classes):
    # 取出该调制方式在 18dB 下的所有样本
    samples = data[(mod_type, target_snr)]

    # 我们随便挑第 10 个样本来画图 (有些样本碰巧是静音，可以换着挑)
    iq_data = samples[10]

    # 【核心步骤】将 I 路和 Q 路融合成复数信号 (Complex Signal): x = I + jQ
    complex_signal = iq_data[0] + 1j * iq_data[1]

    # 【核心步骤】计算 STFT (短时傅里叶变换)
    # 因为总长只有 128 点，窗长 nperseg 设为 32，重叠设为 28，让图平滑一点
    # return_onesided=False 是因为复数信号有负频率
    f, t, Zxx = signal.stft(complex_signal, fs=1.0, window='hann',
                            nperseg=32, noverlap=28, return_onesided=False)

    # 将零频率移到中心 (符合射频观测习惯)
    Zxx = np.fft.fftshift(Zxx, axes=0)
    f = np.fft.fftshift(f)

    # 开始画子图
    plt.subplot(4, 3, i + 1)

    # 画出时频图 (语谱图)，颜色越红/亮代表能量越强
    plt.pcolormesh(t, f, np.abs(Zxx), shading='gouraud', cmap='jet')

    plt.title(f'{mod_type} (SNR={target_snr}dB)')
    plt.ylabel('归一化频率')
    plt.xlabel('时间 (采样点)')

plt.tight_layout()
# 保存图片到本地
plt.savefig('STFT_Modulations.png', dpi=300, bbox_inches='tight')
print("绘制完成！图片已保存为 STFT_Modulations.png")
plt.show()