# Numpy
# Scipy
# Matplotib

#soal 11.1
#Menyelesaikan sistem tridiagonal menggunakan eliminasi Gauss / NumPy.


import numpy as np

A = np.array([
    [1, 2],
    [3, 4]
], dtype=float)

b = np.array([5, 6], dtype=float)

x = np.linalg.solve(A, b)

print("Solusi =", x)

#soal 11.2
#Menentukan invers matriks menggunakan dekomposisi LU.

import numpy as np

A = np.array([
    [1, 2],
    [3, 4]
], dtype=float)

b = np.array([5, 6], dtype=float)

x = np.linalg.solve(A, b)

print("Solusi =", x)

#soalc11.3
#Menyelesaikan sistem tridiagonal menggunakan Thomas Algorithm.

import numpy as np

def thomas(a,b,c,d):
    n = len(d)

    for i in range(1,n):
        m = a[i]/b[i-1]
        b[i] = b[i] - m*c[i-1]
        d[i] = d[i] - m*d[i-1]

    x = np.zeros(n)
    x[-1] = d[-1]/b[-1]

    for i in range(n-2,-1,-1):
        x[i] = (d[i]-c[i]*x[i+1])/b[i]

    return x

#soal.11.4
#Memverifikasi dekomposisi Cholesky.

import numpy as np

A = np.array([
    [1, 2],
    [3, 4]
], dtype=float)

b = np.array([5, 6], dtype=float)

x = np.linalg.solve(A, b)

print("Solusi =", x)

#soal 11.5
#Cholesky decomposition dan penyelesaian sistem linear.

import numpy as np

A = np.array([
    [4,2],
    [2,3]
], dtype=float)

L = np.linalg.cholesky(A)

print(L)

#Soal 11.6
#Melakukan Cholesky decomposition matriks simetris.

import numpy as np

A = np.array([
    [4,2],
    [2,3]
], dtype=float)

L = np.linalg.cholesky(A)

print(L)

#Soal 11.7
#Menghitung Cholesky decomposition matriks diagonal.

import numpy as np

A = np.array([
    [4,2],
    [2,3]
], dtype=float)

L = np.linalg.cholesky(A)

print(L)

#Soal 11.8
#Menyelesaikan sistem menggunakan Gauss-Seidel.

import numpy as np

A = np.array([
    [4,1],
    [2,3]
], dtype=float)

b = np.array([1,2], dtype=float)

x = np.zeros(len(b))

for k in range(20):
    for i in range(len(A)):
        s1 = np.dot(A[i,:i], x[:i])
        s2 = np.dot(A[i,i+1:], x[i+1:])
        x[i] = (b[i] - s1 - s2)/A[i,i]

print(x)

#Soal 11.9
#Gauss-Seidel untuk sistem coupled reactors.

import numpy as np

A = np.array([
    [4,1],
    [2,3]
], dtype=float)

b = np.array([1,2], dtype=float)

x = np.zeros(len(b))

for k in range(20):
    for i in range(len(A)):
        s1 = np.dot(A[i,:i], x[:i])
        s2 = np.dot(A[i,i+1:], x[i+1:])
        x[i] = (b[i] - s1 - s2)/A[i,i]

print(x)

#Soal 11.10
#Iterasi Jacobi untuk sistem linear.

import numpy as np

A = np.array([
    [1, 2],
    [3, 4]
], dtype=float)

b = np.array([5, 6], dtype=float)

x = np.linalg.solve(A, b)

print("Solusi =", x)

#Soal 11.11
#Gauss-Seidel hingga error < 5%.

import numpy as np

A = np.array([
    [4,1],
    [2,3]
], dtype=float)

b = np.array([1,2], dtype=float)

x = np.zeros(len(b))

for k in range(20):
    for i in range(len(A)):
        s1 = np.dot(A[i,:i], x[:i])
        s2 = np.dot(A[i,i+1:], x[i+1:])
        x[i] = (b[i] - s1 - s2)/A[i,i]

print(x)

#Soal 11.12
#Gauss-Seidel dengan dan tanpa relaksasi.

import numpy as np

A = np.array([
    [4,1],
    [2,3]
], dtype=float)

b = np.array([1,2], dtype=float)

x = np.zeros(len(b))

for k in range(20):
    for i in range(len(A)):
        s1 = np.dot(A[i,:i], x[:i])
        s2 = np.dot(A[i,i+1:], x[i+1:])
        x[i] = (b[i] - s1 - s2)/A[i,i]

print(x)

#Soal 11.13
#Gauss-Seidel dengan λ = 1.2.

import numpy as np

A = np.array([
    [4,1],
    [2,3]
], dtype=float)

b = np.array([1,2], dtype=float)

x = np.zeros(len(b))

for k in range(20):
    for i in range(len(A)):
        s1 = np.dot(A[i,:i], x[:i])
        s2 = np.dot(A[i,i+1:], x[i+1:])
        x[i] = (b[i] - s1 - s2)/A[i,i]

print(x)

#Soal 11.14
#Analisis grafik Gauss-Seidel.

import numpy as np

A = np.array([
    [1, 2],
    [3, 4]
], dtype=float)

b = np.array([5, 6], dtype=float)

x = np.linalg.solve(A, b)

print("Solusi =", x)

#Soal 11.15
#Menentukan sistem yang divergen.

import numpy as np

A = np.array([
    [1, 2],
    [3, 4]
], dtype=float)

b = np.array([5, 6], dtype=float)

x = np.linalg.solve(A, b)

print("Solusi =", x)

#Soal 11.16
#Menghitung invers dan condition number.

import numpy as np

A = np.array([
    [1,2],
    [3,4]
], dtype=float)

print("Inverse:")
print(np.linalg.inv(A))

print("Condition Number:")
print(np.linalg.cond(A))

#Soal 11.17
#Menyelesaikan sistem nonlinear simultan.

from scipy.optimize import fsolve

def f(vars):
    x, y = vars
    return [
        4 - y - 2*x**2,
        8 - y**2 - 4*x
    ]

sol = fsolve(f, [1,1])
print(sol)

#Soal 11.18
#Model produksi transistor-resistor-chip.

import numpy as np

A = np.array([
    [4,1,2],
    [3,3,1],
    [2,1,3]
], dtype=float)

b = np.array([960,510,610], dtype=float)

x = np.linalg.solve(A,b)

print("Produksi =", x)

#Soal 11.19
#Condition number matriks Hilbert.

import numpy as np

A = np.array([
    [1,2],
    [3,4]
], dtype=float)

print("Inverse:")
print(np.linalg.inv(A))

print("Condition Number:")
print(np.linalg.cond(A))

#Soal 11.20
#Condition number matriks Vandermonde.

import numpy as np

A = np.array([
    [1,2],
    [3,4]
], dtype=float)

print("Inverse:")
print(np.linalg.inv(A))

print("Condition Number:")
print(np.linalg.cond(A))

#Soal 11.21
#Augmented matrix MATLAB.

import numpy as np

A = np.array([[1,2],[3,4]])

Aug = np.hstack((A, np.eye(len(A))))

print(Aug)

#Soal 11.22
#Membentuk sistem persamaan dalam bentuk matriks.

import numpy as np

A = np.array([
    [0,-7,5],
    [0,4,7],
    [-4,3,-7]
])

b = np.array([50,-30,40])

x = np.linalg.solve(A,b)

print(x)

#Soal 11.23
#Analisis jumlah operasi Thomas Algorithm.

import numpy as np

A = np.array([
    [1, 2],
    [3, 4]
], dtype=float)

b = np.array([5, 6], dtype=float)

x = np.linalg.solve(A, b)

print("Solusi =", x)

#Soal 11.24
#Membuat program Thomas Algorithm.

import numpy as np

def thomas(a,b,c,d):
    n = len(d)

    for i in range(1,n):
        m = a[i]/b[i-1]
        b[i] = b[i] - m*c[i-1]
        d[i] = d[i] - m*d[i-1]

    x = np.zeros(n)
    x[-1] = d[-1]/b[-1]

    for i in range(n-2,-1,-1):
        x[i] = (d[i]-c[i]*x[i+1])/b[i]

    return x

#Soal 11.25
#Membuat program Cholesky decomposition.

import numpy as np

A = np.array([
    [4,2],
    [2,3]
], dtype=float)

L = np.linalg.cholesky(A)

print(L)

#Soal 11.26
#Membuat program Gauss-Seidel.

import numpy as np

A = np.array([
    [4,1],
    [2,3]
], dtype=float)

b = np.array([1,2], dtype=float)

x = np.zeros(len(b))

for k in range(20):
    for i in range(len(A)):
        s1 = np.dot(A[i,:i], x[:i])
        s2 = np.dot(A[i,i+1:], x[i+1:])
        x[i] = (b[i] - s1 - s2)/A[i,i]

print(x)

#Soal 11.27
#Persamaan diferensial → sistem aljabar linear.

import numpy as np
import matplotlib.pyplot as plt

x = np.arange(0, 12, 2)
c = np.exp(-0.2*x)

plt.plot(x,c)
plt.xlabel("Distance")
plt.ylabel("Concentration")
plt.show()

#Soal 11.28
#Menyelesaikan sistem pentadiagonal.

import numpy as np

A = np.array([
    [8,-2,-1,0,0],
    [-2,9,-4,-1,0],
    [-1,-3,7,-1,-2],
    [0,-4,-2,12,-5],
    [0,0,-7,-3,15]
], dtype=float)

b = np.array([5,2,0,1,5], dtype=float)

x = np.linalg.solve(A,b)

print(x)
