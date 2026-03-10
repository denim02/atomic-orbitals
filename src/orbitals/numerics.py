import numpy as np
from scipy.special import assoc_laguerre, factorial, sph_harm_y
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

def angular_wavefunction(theta, phi, l, m):
    """Real spherical harmonics: cos-type for m>=0, sin-type for m<0."""
    if m == 0:
        return np.real(sph_harm_y(l, 0, theta, phi))
    elif m > 0:
        return np.sqrt(2) * np.real(sph_harm_y(l,  m, theta, phi))
    else:
        return np.sqrt(2) * np.imag(sph_harm_y(l, -m, theta, phi))

__all__ = ['radial_wavefunction', 'angular_wavefunction', 'energy_level']
