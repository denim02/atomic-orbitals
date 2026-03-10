import numpy as np
from scipy.special import assoc_laguerre, factorial
from orbitals.constants import epsilon_0, hbar, q, m_e

def energy_level(n):
    return -13.6 / n**2 # in eV

def radial_wavefunction(r: np.ndarray, n, l, mu=1, z=1):
    a = 4 * np.pi * epsilon_0 * hbar**2 / (mu * m_e * q**2)
    rho = 2 * z * r / (n * a)
    norm = np.sqrt((2 * z / (n * a))**3 \
            * (factorial(n - l - 1) / (2 * n * factorial(n + l)))) \
            * rho**l
    laguerre = assoc_laguerre(rho, n - l - 1, 2 * l + 1)
    exponential = np.exp(-rho / 2)
    return norm * laguerre * exponential

__all__ = ['radial_wavefunction', 'energy_level']
