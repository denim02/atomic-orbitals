import matplotlib.pyplot as plt
from orbitals.constants import a_0
from orbitals.state import OrbitalSet

def _panel(ax, r, data, title, ylabel):
    ax.plot(r / a_0, data)
    ax.set_title(title)
    ax.set_xlabel(r'$r / a_0$')
    ax.set_ylabel(ylabel)
    ax.grid()

def plot_radial_parts(orbital_set: OrbitalSet):
    _, axes = plt.subplots(len(orbital_set.orbitals), 2, figsize=(12, 3 * len(orbital_set.orbitals)))
    for i, (n, l) in enumerate(orbital_set.orbitals):
        R, P = orbital_set.orbitals[(n, l)]
        _panel(axes[i, 0], orbital_set.r, R, fr'$R(r)$,  $n={n}$, $l={l}$', r'$R(r)$')
        _panel(axes[i, 1], orbital_set.r, P, fr'$P(r)$,  $n={n}$, $l={l}$', r'$P(r)$')
    plt.tight_layout()
    plt.show()

__all__ = ['plot_radial_parts']
