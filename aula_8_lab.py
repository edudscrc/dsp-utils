import pds
import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as ss

np.set_printoptions(precision=0, suppress=True)

## Implementar DFT sem matriz

# Sinal 1:
print('Sinal 1:\n')

N1 = 4
x1 = np.array([0, 1, 2, 3])
W1 = pds.dftmtx(N1)
# X1 com matriz
X1_matrix = W1 @ x1
# X1 sem matriz
X1 = pds.dft(x1)

print(pds.mse(X1_matrix, X1))
print(np.real(X1), np.imag(X1))
print(np.real(X1_matrix), np.imag(X1_matrix))

# Sinal 2:
print('\nSinal 2:\n')

N2 = 8
n2 = np.arange(N2)
W2 = pds.dftmtx(N2)
x2 = 5 + 2 * np.cos(np.pi / 2 * n2)
X2_matrix = W2 @ x2
X2 = pds.dft(x2)

print(pds.mse(X2_matrix, X2))
print(np.real(X2), np.imag(X2))
print(np.real(X2_matrix), np.imag(X2_matrix))

# Sinal 3:
print('\nSinal 3:\n')

N3 = 12
n3 = np.arange(N3)
W3 = pds.dftmtx(N3)
x3 = 1 + 3 * np.cos(np.pi / 3 * n3) + np.sin(5 * np.pi / 6 * n3)
X3_matrix = W3 @ x3
X3 = pds.dft(x3)

print(pds.mse(X3_matrix, X3))
print(np.real(X3), np.imag(X3))
print(np.real(X3_matrix), np.imag(X3_matrix))
print()