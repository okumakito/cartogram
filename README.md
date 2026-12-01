# cartogram

This repository provides a simple Python implementation of the cartogram algorithm developed by Gastner and Newman (PNAS 2004).

# Example

* Prepare a density matrix.
  ```
  A = np.ones(20,20))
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
