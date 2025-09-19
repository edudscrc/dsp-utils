import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as ss


def diffeq(b, a, x):
    y = None
    n = None

    for k in range(min(n, len(b))):
        y[n] += b[k] * x[n - k]
    for k in range(1, min(n, len(a))):
        y[n] -= a[k] * y[n - k]
    return y


def sinc2(n, wc):
    return np.sin(wc * n) / (np.pi * n)


def delta(n):
    out = np.zeros_like(n)
    out[n == 0] = 1
    return out.astype(np.float32)

def mse(x1, x2):
    return np.mean(np.abs(x1 - x2) ** 2)

def u(n):
    out = np.zeros_like(n)
    out[n >= 0] = 1
    return out.astype(np.float32)


n = np.arange(-10, 120)

w0 = np.pi / 20
x1 = np.sin(w0 * n) * u(n)  # Método direto

b = [0, np.sin(w0)]
a = [1, -2 * np.cos(w0), 1]
# a = np.zeros_like(n)
# a[0] = 1
# a[1] = -2 * np.cos(w0)
# a[2] = 1

x2 = ss.lfilter(b, a, delta(n))

print(mse(x1, x2))

plt.figure()
plt.stem(n, x1)
plt.title('Método direto')

plt.figure()
plt.stem(n, x2)
plt.title('Recursivo')

plt.show()
