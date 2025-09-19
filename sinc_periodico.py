import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as ss

L = 11
w = np.linspace(-5 * np.pi, 5 * np.pi, 1024)

phi = -w * (L - 1) / 2
A = np.sin(w * L / 2) / np.sin(w / 2)

fig, ax = plt.subplots(1, 2)
ax[0].plot(w, A)
ax[1].plot(w, phi)
plt.show()
