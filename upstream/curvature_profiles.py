import numpy as np

def curvature_profile(x,rm):
    return np.exp(-(x/rm)**2)

def derivative_curvature_profile(x,rm):
    return -2.*x/(rm**2)*np.exp(-(x/rm)**2)
