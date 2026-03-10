import numpy as np
from orbitals.numerics import radial_wavefunction, angular_wavefunction

QUANTUM_STATES  = [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2)]
ANGULAR_STATES  = [(l, m) for l in range(3) for m in range(-l, l + 1)]

class OrbitalSet:
    def __init__(self, r: np.ndarray, z: int = 1, n_angular: int = 200):
        self.r = r
        self.z = z

        # Radial
        self.orbitals = {(n, l): self._compute_radial(n, l) for n, l in QUANTUM_STATES}

        # Angular — meshgrid over (theta, phi)
        theta = np.linspace(0, np.pi, n_angular)
        phi   = np.linspace(0, 2 * np.pi, n_angular)
        self.theta, self.phi = np.meshgrid(theta, phi)
        self.angular_orbitals = {
            (l, m): angular_wavefunction(self.theta, self.phi, l, m)
            for l, m in ANGULAR_STATES
        }

    def _compute_radial(self, n, l):
        R = radial_wavefunction(self.r, n, l, z=self.z)
        P = 4 * np.pi * self.r**2 * np.abs(R)**2
        return R, P

    def __repr__(self):
        return f"OrbitalSet(z={self.z})"

__all__ = ['OrbitalSet']
