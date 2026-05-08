import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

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
# 2. 图一：AM-DSB 与 WBFM 的 活跃 vs 静默 (18dB)
# ==========================================
print("正在寻找 AM-DSB 和 WBFM 的活跃/静默极值点...")
snr_high = 18
dsb_samples = data[('AM-DSB', snr_high)]
wbfm_samples = data[('WBFM', snr_high)]

# AM-DSB 靠幅度方差找极值
vars_amp = [np.var(np.abs(s[0] + 1j * s[1])) for s in dsb_samples]
dsb_active_idx, dsb_silence_idx = np.argmax(vars_amp), np.argmin(vars_amp)

# WBFM 靠瞬时频率方差找极值
vars_freq = []
for s in wbfm_samples:
    comp = s[0] + 1j * s[1]
    vars_freq.append(np.var(np.diff(np.unwrap(np.angle(comp)))))
wbfm_active_idx, wbfm_silence_idx = np.argmax(vars_freq), np.argmin(vars_freq)

cases_fig1 = [
    ('AM-DSB', dsb_active_idx, '活跃期 (语音输入)'),
    ('AM-DSB', dsb_silence_idx, '静默期 (纯载波)'),
    ('WBFM', wbfm_active_idx, '活跃期 (语音输入)'),
    ('WBFM', wbfm_silence_idx, '静默期 (纯载波)')
]

plt.figure(figsize=(15, 12))
for i, (mod, idx, desc) in enumerate(cases_fig1):
    iq = data[(mod, snr_high)][idx]
    comp = iq[0] + 1j * iq[1]

    # 时域
    plt.subplot(4, 3, i * 3 + 1)
    plt.plot(iq[0], label='I', color='blue');
    plt.plot(iq[1], label='Q', color='red', linestyle='--')
    plt.title(f'{mod} {desc} - 时域', fontsize=12)

    # 频域 (FFT)
    plt.subplot(4, 3, i * 3 + 2)
    fft_v = np.fft.fftshift(np.fft.fft(comp))
    plt.plot(np.fft.fftshift(np.fft.fftfreq(128)), 20 * np.log10(np.abs(fft_v) + 1e-10), color='green')
    plt.title(f'{mod} {desc} - 频域', fontsize=12)

    # 时频域 (STFT)
    plt.subplot(4, 3, i * 3 + 3)
    f, t, Zxx = signal.stft(comp, fs=1.0, window='hann', nperseg=32, noverlap=28, return_onesided=False)
    plt.pcolormesh(t, np.fft.fftshift(f), np.abs(np.fft.fftshift(Zxx, axes=0)), shading='gouraud', cmap='jet')
    plt.title(f'{mod} {desc} - 时频域', fontsize=12)

plt.tight_layout()
plt.savefig('Focus1_AM_WBFM_Confusion.png', dpi=300)
print("图一已保存: Focus1_AM_WBFM_Confusion.png")
plt.close()

# ==========================================
# 3. 图二：极低信噪比 (-20dB) 下的“纯噪声偏置” (误判为 AM-SSB)
# ==========================================
print("正在绘制极低信噪比 (-20dB) 噪声掩盖图...")
snr_low = -20
idx_low = 15  # 随便取一个切片，反正都是噪声
mods_fig2 = ['BPSK', 'QPSK', 'CPFSK', 'AM-SSB']

plt.figure(figsize=(15, 12))
for i, mod in enumerate(mods_fig2):
    iq = data[(mod, snr_low)][idx_low]
    comp = iq[0] + 1j * iq[1]

    # 时域
    plt.subplot(4, 3, i * 3 + 1)
    plt.plot(iq[0], color='blue');
    plt.plot(iq[1], color='red', linestyle='--')
    plt.title(f'{mod} (-20dB) - 时域全是噪声', fontsize=12)

    # 频域 (FFT)
    plt.subplot(4, 3, i * 3 + 2)
    fft_v = np.fft.fftshift(np.fft.fft(comp))
    plt.plot(np.fft.fftshift(np.fft.fftfreq(128)), 20 * np.log10(np.abs(fft_v) + 1e-10), color='green')
    plt.title(f'{mod} (-20dB) - 频域特征淹没', fontsize=12)

    # 时频域 (STFT)
    plt.subplot(4, 3, i * 3 + 3)
    f, t, Zxx = signal.stft(comp, fs=1.0, window='hann', nperseg=32, noverlap=28, return_onesided=False)
    plt.pcolormesh(t, np.fft.fftshift(f), np.abs(np.fft.fftshift(Zxx, axes=0)), shading='gouraud', cmap='jet')
    plt.title(f'{mod} (-20dB) - STFT 斑块化', fontsize=12)

plt.tight_layout()
plt.savefig('Focus2_LowSNR_AMSSB_Bias.png', dpi=300)
print("图二已保存: Focus2_LowSNR_AMSSB_Bias.png")
plt.close()