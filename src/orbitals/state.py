import numpy as np
from orbitals.numerics import radial_wavefunction

QUANTUM_STATES = [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2)]

class OrbitalSet:
    def __init__(self, r: np.ndarray, z: int = 1):
        self.r = r
        self.z = z
        self.orbitals = {(n, l): self._compute(n, l) for n, l in QUANTUM_STATES}

    def _compute(self, n, l):
        R = radial_wavefunction(self.r, n, l, z=self.z)
        P = 4 * np.pi * self.r**2 * np.abs(R)**2
        return R, P

    def __repr__(self):
        return f"OrbitalSet(z={self.z})"

__all__ = ['OrbitalSet']
