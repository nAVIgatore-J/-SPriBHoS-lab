import numpy as np

def A_versus_threshold(x,w,thresh,rm):
    fw = 3.*(1.+w)/(5.+3.*w)
    K_rm = np.exp(-1.)
    return thresh/(fw*K_rm*rm**2)
