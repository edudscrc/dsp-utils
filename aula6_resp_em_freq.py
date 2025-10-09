# import psd
import numpy as np
import scipy.signal as ss
import matplotlib.pyplot as plt

n = np.arange(101)

alpha = 0.8
beta = 0.2

w0 = 0.1 * np.pi

H = lambda w: beta / (1 - alpha * np.exp(-1j * w))

xa = np.cos(w0 * n)
ya = np.abs(H(w0)) * np.cos(w0 * n + np.angle(H(w0)))

b = [beta]
a = [1, -alpha]
yn = ss.lfilter(b, a, xa)

plt.figure()
plt.plot(n, xa, 'b.')
plt.plot(n, ya, 'k.')
plt.plot(n, yn, 'r.')
plt.show()

ne = np.arange(-10, 101)
xne = np.cos(w0 * ne)
yne = ss.lfilter(b, a, xne)

# print(len(yne[10:]))

plt.figure()
plt.plot(n, xa, 'b.')
plt.plot(n, ya, 'k.')
plt.plot(n, yne[10:], 'r.')
plt.show()
