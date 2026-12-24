import numpy as np

def chebymatrix(N,a,b):
    if N == 0:
        return np.array([[0.]]), np.array([(a+b)/2.])
    x = np.cos(np.pi*np.arange(N+1)/N)
    c = np.ones(N+1); c[0] = 2.; c[-1] = 2.
    c = c * (-1.)**np.arange(N+1)
    X = np.tile(x,(N+1,1)).T
    dX = X - X.T
    D = np.outer(c,1./c)/(dX + np.eye(N+1))
    D = D - np.diag(np.sum(D,axis=1))
    x = (b-a)*0.5*x + (b+a)*0.5
    D = 2./(b-a)*D
    return D,x
