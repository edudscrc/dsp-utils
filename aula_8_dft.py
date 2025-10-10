import pds
import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as ss

np.set_printoptions(precision=0, suppress=True)

## Exemplo - Slide 7
N = 4
W = pds.dftmtx(N)
x = np.array([0, 1, 2, 3])
X = W @ x

print(f'{X = }')

Wi = (1 / N) * np.conj(W)
x2 = Wi @ X

print(f'{x2 = }')

plt.figure()
plt.imshow(abs(W @ Wi))
plt.title('Matriz Identidade (Matrix Direta multiplicada pela sua Inversa)')
plt.show()

## Exemplo - Slide 13
N = 8
n = np.arange(N)
W = pds.dftmtx(N)
x = 5 + 2 * np.cos((np.pi / 2) * n)
X = W @ x
print(np.real(X), np.imag(X))
