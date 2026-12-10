"""Inspect a CWRU drive-end recording; no model or diagnosis is produced."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.signal import welch


def load_drive_end(path):
    data = loadmat(path)
    keys = [key for key in data if key.endswith('_DE_time')]
    if len(keys) != 1:
        raise ValueError(f'Expected one drive-end signal, found: {keys}')
    raw = np.asarray(data[keys[0]])
    if raw.ndim > 2 or (raw.ndim == 2 and 1 not in raw.shape):
        raise ValueError('Expected a signal vector')
    signal = raw.astype(float).reshape(-1)
    if signal.size < 2 or not np.isfinite(signal).all():
        raise ValueError('Signal is too short or contains non-finite values')
    return signal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path)
    parser.add_argument('--sample-rate', type=int, required=True,
                        help='Verified source sample rate in Hz; never inferred from filename')
    parser.add_argument('--output', type=Path, default=Path('reports/signal.png'))
    args = parser.parse_args()
    if args.sample_rate <= 0:
        parser.error('--sample-rate must be positive')
    x = load_drive_end(args.file)
    fs = args.sample_rate
    n = min(len(x), max(2, int(0.1 * fs)))
    frequency, power = welch(x, fs=fs, nperseg=min(2048, len(x)))
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
    axes[0].plot(np.arange(n) / fs, x[:n], linewidth=0.8)
    axes[0].set(xlabel='Time [s]', ylabel='Amplitude [source units]',
                title=f'{args.file.name}: first {n / fs:.3f} seconds')
    axes[1].semilogy(frequency, np.maximum(power, np.finfo(float).tiny))
    axes[1].set(xlabel='Frequency [Hz]', ylabel='PSD [source units squared / Hz]',
                title='Welch power spectral density — full recording')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    print(f'Samples: {len(x)} | Duration: {len(x)/fs:.2f} s | RMS: {np.sqrt(np.mean(x*x)):.5f}')
    print(f'Saved: {args.output}')


if __name__ == '__main__':
    main()
