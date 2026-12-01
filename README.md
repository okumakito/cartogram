# cartogram

This repository provides a simple Python implementation of the cartogram algorithm developed by Gastner and Newman (PNAS 2004).

Original paper
* M.T. Gastner, M.E.J. Newman: Diffusion-based method for producing density-equalizing maps, PNAS, 101(20):7499-7504 (2004). https://doi.org/10.1073/pnas.0400280101

# Example

* Prepare a density matrix.
  ```
  A = np.ones((20,20))
  A[5:10,5:10] += 5
  A /= A.sum()
  ```
* Do calculation.
  ```
  X, Y = transform(A)
  ```
* Plot result.
  ```
  for x,y in zip(X,Y):
    plt.plot(x,y,'k')
  for x, y in zip(X.T,Y.T):
    plt.plot(x,y,'k')
  ```
  ![sample image](img/sample.png)

# Cautions

* This implementation does not support a non-square matrix.
* The sum of A must be 1.
* This implementation becomes unstable when the minimum value of A is too small. If the result looks bad, try to add some constant value and re-normalize the matrix as follows:
  ```
  A /= A.sum()
  A += 1/A.size
  A /= A.sum()
  ```
