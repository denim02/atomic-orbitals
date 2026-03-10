import numpy as np

def radial_wavefunction(n, l, r):
    return np.exp(-r/n) * r**l

__all__ = ['radial_wavefunction']