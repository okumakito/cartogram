import numpy as np
from scipy.fft import dctn
from scipy.integrate import solve_ivp
from numba import jit

def transform(A):
  """
  This function transforms a density matrix to xy-coordinates
  based on the Gastner & Newman method (PNAS, 2004).

  Parameter
  ---------
  A : ndarray
    n x n density matrix. Its sum must be 1.

  Returns
  -------
  X : ndarray
   n x n matrix of x-coordinates.
  Y : ndarray
   n x n matrix of y-coordinates.

  Example
  -------
  Prepare a density matrix.

  >>> A = np.ones((20,20))
  >>> A[5:10,5:10] += 5
  >>> A /= A.sum()

  Do calculation.

  >>> X, Y = transform(A)

  Plot result.

  >>> for x,y in zip(X,Y):
  >>>   plt.plot(x,y,'k')
  >>> for x, y in zip(X.T,Y.T):
  >>>   plt.plot(x,y,'k')
  """
  n = len(A)
  d = 1 / (n-1)

  # precompute matrices
  g_arr = np.linspace(0,1,n)
  k_arr = np.pi * np.arange(n)
  K     = (k_arr**2).reshape(-1,1) + k_arr**2
  C     = np.cos(k_arr.reshape(-1,1) * g_arr)
  S     = np.sin(k_arr.reshape(-1,1) * g_arr)

  # dct (type 1)
  D = dctn(A,1) * d**2
  D[0,:] *= 0.5
  D[:,0] *= 0.5

  # define function for solve_ivp
  @jit(nopython=True)
  def func(t,P):

    # calculate the velocity at grid points
    R  = np.zeros((n,n))
    Vx = np.zeros((n,n))
    Vy = np.zeros((n,n))
    D2 = D * np.exp(-K*t)
    for kx in range(n):
      for ky in range(n):
        d2 = D2[ky,kx]
        for i in range(n):
          for j in range(n):
            R[i,j]  += d2 * C[kx,j] * C[ky,i]
            Vx[i,j] += d2 * S[kx,j] * C[ky,i] * np.pi * kx
            Vy[i,j] += d2 * C[kx,j] * S[ky,i] * np.pi * ky
    Vx /= R
    Vy /= R

    # interpolate the velocity at particle positions
    X, Y  = np.clip(P,0,1).reshape(2,-1)
    j_arr = (X // d).astype('int64')
    i_arr = (Y // d).astype('int64')
    a_arr = X / d - j_arr
    b_arr = Y / d - i_arr
    Vx2 = np.zeros(n**2)
    Vy2 = np.zeros(n**2)
    for k in range(n**2):
      a  = a_arr[k]
      b  = b_arr[k]
      i  = i_arr[k]
      j  = j_arr[k]
      i2 = i+1 if i<n-1 else n-1
      j2 = j+1 if j<n-1 else n-1
      Vx2[k] += (1-b) * (1-a) * Vx[i,j]  +\
                (1-b) * a     * Vx[i,j2] +\
                b     * (1-a) * Vx[i2,j] +\
                b     * a     * Vx[i2, j2]
      Vy2[k] += (1-b) * (1-a) * Vy[i,j]  +\
                (1-b) * a     * Vy[i,j2] +\
                b     * (1-a) * Vy[i2,j] +\
                b     * a     * Vy[i2, j2]
    return np.concatenate((Vx2, Vy2))

  # initial particle positions
  X, Y = np.meshgrid(g_arr, g_arr)
  P0   = np.concatenate([X.flatten(), Y.flatten()])

  # path integral
  sol  = solve_ivp(func, (0,1), P0, method='DOP853')

  # output
  X, Y = sol.y[:,-1].reshape(2,n,n)
  return X, Y
