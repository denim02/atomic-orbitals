import numpy as np
from orbitals.constants import a_0
from orbitals.numerics import radial_wavefunction, angular_wavefunction

QUANTUM_STATES = [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2)]
ANGULAR_STATES = [(l, m) for l in range(3) for m in range(-l, l + 1)]
FULL_STATES    = [(n, l, m) for n in range(1, 4) for l in range(n) for m in range(-l, l + 1)]

_GRID_LIMS = {1: 5, 2: 15, 3: 30}  # in units of a_0

class OrbitalSet:
    def __init__(self, r: np.ndarray, z: int = 1, n_angular: int = 200, n_full: int = 300):
        self.r = r
        self.z = z

        # Radial
        self.orbitals = {(n, l): self._compute_radial(n, l) for n, l in QUANTUM_STATES}

        # Angular: meshgrid over (theta, phi)
        theta = np.linspace(0, np.pi, n_angular)
        phi   = np.linspace(0, 2 * np.pi, n_angular)
        self.theta, self.phi = np.meshgrid(theta, phi)
        self.angular_orbitals = {
            (l, m): angular_wavefunction(self.theta, self.phi, l, m)
            for l, m in ANGULAR_STATES
        }

        # Full wavefunction: separate per-n Cartesian (x, z) grids, scaled to orbital size
        self.grid_lims = {n: lim * a_0 for n, lim in _GRID_LIMS.items()}
        self.grids_2d  = {
            n: np.meshgrid(np.linspace(-lim, lim, n_full),
                           np.linspace(-lim, lim, n_full))
            for n, lim in self.grid_lims.items()
        }
        self.wavefunctions = {
            (n, l, m): self._compute_full(n, l, m)
            for n, l, m in FULL_STATES
        }

    def _compute_radial(self, n, l):
        R = radial_wavefunction(self.r, n, l, z=self.z)
        P = 4 * np.pi * self.r**2 * np.abs(R)**2
        return R, P

    def _compute_full(self, n, l, m):
        x_2d, z_2d = self.grids_2d[n]
        r           = np.sqrt(x_2d**2 + z_2d**2)
        theta       = np.arccos(np.clip(z_2d / (r + 1e-30), -1, 1))
        # For m<0 (sin-type), use phi = pi/(2|m|) so the orbital doesn't vanish on the cut
        phi_front   = 0.0 if m >= 0 else np.pi / (2 * abs(m))
        phi         = np.where(x_2d >= 0, phi_front, phi_front + np.pi)
        R = radial_wavefunction(r, n, l, z=self.z)
        Y = angular_wavefunction(theta, phi, l, m)
        return R * Y

    def __repr__(self):
        return f"OrbitalSet(z={self.z})"

__all__ = ['OrbitalSet']
