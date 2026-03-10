import numpy as np

h = 6.62607015e-34 # Planck's constant in J*s
hbar = h / 2 / np.pi # Reduced Planck's constant in J*s

__all__ = ['h', 'hbar']