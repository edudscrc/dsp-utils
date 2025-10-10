import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import dsp
import numpy as np
import matplotlib.pyplot as plt

# n = np.arange(-20, 21)
# wc = np.pi / 4

# x = pds.sinc2(n, wc)

# plt.figure()
# plt.stem(n, x)
# plt.show()


n = np.arange(-10, 21)
L = 11
x1 = 1. * ((n >= 0) & (n <= L - 1))

w = np.linspace(-np.pi, np.pi, 1024)
phi = -w * (L - 1) / 2
A = np.sin(w * L / 2) / np.sin(w / 2)

x1_an = np.exp(1j * phi) * A

a = .6
x2 = a ** n * dsp.u(n)

w, x1_ = dsp.dtft(x1, n)
w, x2_ = dsp.dtft(x2, n)

x2_an = 1 / (1 - a * np.exp(-1j * w))

print(f'MSE x1: {dsp.mse(x1_an, x1_)}')
print(f'MSE x2: {dsp.mse(x2_an, x2_)}')

fig, ax = plt.subplots(1, 2)
ax[0].stem(n, x1)
ax[1].plot(w, x1_)
ax[1].plot(w, x1_an)
plt.title(f'MSE: {dsp.mse(x1_an, x1_)}')

fig2, ax2 = plt.subplots(1, 2)
ax2[0].stem(n, x2)
ax2[1].plot(w, x2_)
ax2[1].plot(w, x2_an)
plt.title(f'MSE: {dsp.mse(x2_an, x2_)}')

plt.show()
