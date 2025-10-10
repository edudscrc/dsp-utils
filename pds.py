import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as ss


def delta(n):
    return 1. * (n == 0)


def mse(x1, x2):
    return np.mean(np.abs(x1 - x2) ** 2)


def u(n):
    return 1. * (n >= 0)


def diffeq(b, a, x):
    y = np.zeros_like(x)
    N = len(x)

    b = np.array(b).astype(float)
    a = np.array(a).astype(float)

    if a[0] == 0:
        raise ValueError("a[0] cannot be zero.")
    
    a /= a[0]

    for n in range(N):
        for k in range(min(n, len(b))):
            y[n] += b[k] * x[n - k]
        for k in range(1, min(n, len(a))):
            y[n] -= a[k] * y[n - k]
    return y


def sinc2(n, wc):
    return np.piecewise(n.astype(float), [n == 0, n != 0], [wc / np.pi, lambda x: np.sin(wc * x) / (np.pi * x)])


def dtft(x, n, w=np.linspace(-np.pi, np.pi, 1024)):
    N = len(x)
    M = len(w)
    X = np.zeros(M, dtype=complex)
    for w_idx in range(M):
        X[w_idx] = np.sum(x * np.exp(-1j * w[w_idx] * n))
    return w, X


def dftmtx(N):
    k = np.arange(N)
    n = np.arange(N)
    kn = k[:, np.newaxis] @ n[np.newaxis, :]
    W = np.exp(-1j * 2. * np.pi / N)
    return W ** kn


def dft(x):
    N = len(x)
    X = np.zeros(N, dtype=complex)
    # for k in range(N):
    #     for n in range(N):
    #         X[k] += x[n] * np.exp(-1j * 2 * np.pi * k * n / N)

    for k in range(N):
        X[k] = np.sum(x * np.exp(-1j * 2 * np.pi * k * np.arange(N) / N))




    return X