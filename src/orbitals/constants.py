import numpy as np

h = 6.62607015e-34 # Planck's constant in J*s
hbar = h / 2 / np.pi # Reduced Planck's constant in J*s
a_0 = 5.29177210903e-11 # Bohr radius in meters
q = 1.602176634e-19 # Elementary charge in Coulombs
m_e = 9.10938356e-31 # Electron mass in kg
epsilon_0 = 8.854187817e-12 # Vacuum permittivity in F/m

__all__ = ['h', 'hbar', 'a_0', 'q', 'm_e', 'epsilon_0']