import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# ==========================================
# 1. 基础设置与字体
# ==========================================
dataset_path = './dataset/RML2016.10a_dict.pkl'
target_snr = 18

classes = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'AM-DSB', 'AM-SSB', 'WBFM']

plt.rcParams['font.sans-serif'] = ['SimHei']  # 支持中文
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 2. 加载数据集
# ==========================================
print(f"正在加载数据集 ({target_snr}dB)...")
with open(dataset_path, 'rb') as f:
    data = pickle.load(f, encoding='latin1')

# ==========================================
# 3. 智能寻找“非静音”的活跃样本 (Active Frame)
# ==========================================
best_indices = {}
print("正在为每种调制方式寻找特征最明显的样本...")

for mod in classes:
    samples = data[(mod, target_snr)]

    if mod in ['AM-DSB', 'AM-SSB']:
        # 寻找幅度起伏最大（方差最大）的样本，即声音最大的片段
        vars_amp = [np.var(np.abs(s[0] + 1j * s[1])) for s in samples]
        best_indices[mod] = np.argmax(vars_amp)

    elif mod == 'WBFM':
        # 寻找瞬时频率变化最剧烈的样本（对相位求导求方差）
        vars_freq = []
        for s in samples:
            comp = s[0] + 1j * s[1]
            inst_freq = np.diff(np.unwrap(np.angle(comp)))
            vars_freq.append(np.var(inst_freq))
        best_indices[mod] = np.argmax(vars_freq)

    else:
        # 数字信号时刻活跃，���定取第 123 个样本（你也可以改成其他固定数字）
        best_indices[mod] = 123

print("选定的样本索引为:", best_indices)

# ==========================================
# 4. 绘制【时域波形图】
# ==========================================
print("正在绘制时域图...")
plt.figure(figsize=(16, 12))
for i, mod in enumerate(classes):
    idx = best_indices[mod]
    I_channel = data[(mod, target_snr)][idx][0]
    Q_channel = data[(mod, target_snr)][idx][1]

    plt.subplot(4, 3, i + 1)
    plt.plot(I_channel, label='I路', color='blue', linewidth=1.5)
    plt.plot(Q_channel, label='Q路', color='red', linestyle='--', linewidth=1.5)
    plt.title(f'{mod} 时域 (样本 {idx})')
    plt.grid(True, linestyle=':', alpha=0.6)
    if i == 0: plt.legend(loc='upper right')
plt.tight_layout()
plt.savefig('1_Unified_Time.png', dpi=300)
plt.close()

# ==========================================
# 5. 绘制【频域功率谱图】 (FFT)
# ==========================================
print("正在绘制频域图...")
plt.figure(figsize=(16, 12))
for i, mod in enumerate(classes):
    idx = best_indices[mod]
    iq_data = data[(mod, target_snr)][idx]
    comp_sig = iq_data[0] + 1j * iq_data[1]

    fft_val = np.fft.fftshift(np.fft.fft(comp_sig))
    power_spectrum = 20 * np.log10(np.abs(fft_val) + 1e-10)
    freqs = np.fft.fftshift(np.fft.fftfreq(128))

    plt.subplot(4, 3, i + 1)
    plt.plot(freqs, power_spectrum, color='green', linewidth=1.5)
    plt.title(f'{mod} 频域 (样本 {idx})')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.ylim([-40, np.max(power_spectrum) + 10])
plt.tight_layout()
plt.savefig('2_Unified_Freq.png', dpi=300)
plt.close()

# ==========================================
# 6. 绘制【时频语谱图】 (STFT)
# ==========================================
print("正在绘制时频图...")
plt.figure(figsize=(16, 12))
for i, mod in enumerate(classes):
    idx = best_indices[mod]
    iq_data = data[(mod, target_snr)][idx]
    comp_sig = iq_data[0] + 1j * iq_data[1]

    f, t, Zxx = signal.stft(comp_sig, fs=1.0, window='hann',
                            nperseg=32, noverlap=28, return_onesided=False)
    Zxx = np.fft.fftshift(Zxx, axes=0)
    f = np.fft.fftshift(f)

    plt.subplot(4, 3, i + 1)
    plt.pcolormesh(t, f, np.abs(Zxx), shading='gouraud', cmap='jet')
    plt.title(f'{mod} 时频域 (样本 {idx})')
plt.tight_layout()
plt.savefig('3_Unified_STFT.png', dpi=300)
plt.close()

print("全部绘制完成！请查看文件夹中的三张图片。")