import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as ss
from utils import dsp

n = np.arange(-10, 120)

w0 = np.pi / 20
x1 = np.sin(w0 * n) * dsp.u(n)  # Método direto

b = [0, np.sin(w0)]
a = [1, -2 * np.cos(w0), 1]
# a = np.zeros_like(n)
# a[0] = 1
# a[1] = -2 * np.cos(w0)
# a[2] = 1

x2 = ss.lfilter(b, a, dsp.delta(n))

print(dsp.mse(x1, x2))

plt.figure()
plt.stem(n, x1)
plt.title('Método direto')

plt.figure()
plt.stem(n, x2)
plt.title('Recursivo')

plt.show()
