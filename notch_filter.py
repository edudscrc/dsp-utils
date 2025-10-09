import pds
import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as ss

# Projetar filtro Notch para eliminar w2 e w3

n = np.arange(100)

w1 = np.pi / 10
w2 = 0 * np.pi / 4
w3 = np.pi / 2

r = 1.0

for r in [0.95, 0.96, 0.97, 0.98, 0.99, 1.0]:
    # c_w2 = (1 - (1 + r ** 2) * np.cos(w2) + r ** 2) / (2 - 2 * np.cos(w2))
    b_w2 = np.array([1, -2 * np.cos(w2), 1])
    a_w2 = [1, -(1 + r ** 2) * np.cos(w2), r ** 2]


    c_w3 = (1 - (1 + r ** 2) * np.cos(w3) + r ** 2) / (2 - 2 * np.cos(w3))
    b_w3 = c_w3 * np.array([1, -2 * np.cos(w3), 1])
    a_w3 = [1, -(1 + r ** 2) * np.cos(w3), r ** 2]

    w, H_w2 = ss.freqz(b_w2, a_w2)
    w, H_w3 = ss.freqz(b_w3, a_w3)

    plt.figure()
    plt.plot(w, np.abs(H_w2))
    plt.title(f'Resposta em frequência para w2 = {w2} e w3 = {w3}')
    plt.grid(True)
    plt.savefig(f'resp_freq_r_{r * 100}.png')
    plt.close('all')

    x = np.cos(n * w1) + np.cos(n * w2) + np.cos(n * w3)

    y_w2 = ss.lfilter(b_w2, a_w2, x)
    y_w2_w3 = ss.lfilter(b_w3, a_w3, y_w2)

    fix, ax = plt.subplots(2, 1)
    ax[0].stem(n, x)
    ax[0].set_title('Sinal original')
    ax[1].stem(n, y_w2_w3)
    ax[1].set_title(f'Sinal filtrado r = {r}')
    plt.savefig(f'r_{r * 100}.png')
    plt.close('all')
