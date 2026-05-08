import numpy as np


def estimate_cfo_kay(iq_signal, fs=200000):
    """
    Kay估计器：基于相邻样本自相关的频偏估计
    iq_signal: (2, L) numpy array, [I, Q]
    返回: 频偏估计值 (Hz)
    """
    x = iq_signal[0] + 1j * iq_signal[1]
    R = np.mean(x[1:] * np.conj(x[:-1]))
    return np.angle(R) / (2 * np.pi) * fs


def estimate_cfo_fft(iq_signal, fs=200000):
    """
    FFT法：对信号平方后取FFT峰值，适用于BPSK/QPSK等
    iq_signal: (2, L) numpy array, [I, Q]
    返回: 频偏估计值 (Hz)
    """
    x = iq_signal[0] + 1j * iq_signal[1]
    x_sq = x ** 2
    X_sq = np.fft.fft(x_sq)
    freqs = np.fft.fftfreq(len(x_sq), d=1.0 / fs)
    peak_idx = np.argmax(np.abs(X_sq))
    return freqs[peak_idx] / 2.0


def estimate_bandwidth(iq_signal, fs=200000, threshold_db=-3):
    """
    估计信号带宽（-3dB带宽）
    iq_signal: (2, L) numpy array
    返回: 带宽 (Hz)
    """
    x = iq_signal[0] + 1j * iq_signal[1]
    psd = np.abs(np.fft.fft(x)) ** 2
    psd_db = 10 * np.log10(psd / np.max(psd) + 1e-12)
    freqs = np.fft.fftfreq(len(x), d=1.0 / fs)
    above = np.where(psd_db >= threshold_db)[0]
    if len(above) == 0:
        return 0.0
    bw = freqs[above[-1]] - freqs[above[0]]
    return abs(bw)


def estimate_snr(iq_signal):
    """
    粗略估计SNR：基于信号功率与高阶统计量
    iq_signal: (2, L) numpy array
    返回: SNR估计值 (dB)
    """
    x = iq_signal[0] + 1j * iq_signal[1]
    power = np.mean(np.abs(x) ** 2)
    # 使用四阶中心矩估计噪声
    mu4 = np.mean(np.abs(x) ** 4)
    var = np.var(np.abs(x) ** 2)
    # 峰度法：高斯噪声峰度=2，信号峰度偏离2
    kurtosis = mu4 / (power ** 2) - 2
    # 粗略SNR估计
    if kurtosis > 0:
        snr_linear = np.sqrt(kurtosis)
        snr_db = 10 * np.log10(snr_linear + 1e-12)
    else:
        snr_db = 0.0
    return snr_db


def extract_rf_params(iq_signal, fs=200000):
    """
    提取RF参数：频偏、带宽、SNR
    iq_signal: (2, L) numpy array
    返回: (cfo, bandwidth, snr)
    """
    cfo = estimate_cfo_kay(iq_signal, fs)
    bw = estimate_bandwidth(iq_signal, fs)
    snr = estimate_snr(iq_signal)
    return np.array([cfo, bw, snr], dtype=np.float32)
