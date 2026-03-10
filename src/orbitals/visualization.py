import numpy as np
import matplotlib.pyplot as plt
from orbitals.constants import a_0
from orbitals.state import OrbitalSet, FULL_STATES

# ── Radial ────────────────────────────────────────────────────────────────────

def _radial_panel(ax, r, data, title, ylabel):
    ax.plot(r / a_0, data)
    ax.set_title(title)
    ax.set_xlabel(r'$r / a_0$')
    ax.set_ylabel(ylabel)
    ax.grid()

def plot_radial_parts(orbital_set: OrbitalSet):
    _, axes = plt.subplots(len(orbital_set.orbitals), 2, figsize=(12, 3 * len(orbital_set.orbitals)))
    for i, (n, l) in enumerate(orbital_set.orbitals):
        R, P = orbital_set.orbitals[(n, l)]
        _radial_panel(axes[i, 0], orbital_set.r, R, fr'$R(r)$,  $n={n}$, $l={l}$', r'$R(r)$')
        _radial_panel(axes[i, 1], orbital_set.r, P, fr'$P(r)$,  $n={n}$, $l={l}$', r'$P(r)$')
    plt.tight_layout()
    plt.show()

# ── Angular ───────────────────────────────────────────────────────────────────

def _angular_panel(ax, orbital_set: OrbitalSet, l, m):
    Y     = orbital_set.angular_orbitals[(l, m)]  # real-valued
    r     = np.abs(Y)
    x     = r * np.sin(orbital_set.theta) * np.cos(orbital_set.phi)
    y     = r * np.sin(orbital_set.theta) * np.sin(orbital_set.phi)
    z     = r * np.cos(orbital_set.theta)

    norm  = r.max()
    color = plt.cm.RdBu(0.5 + 0.5 * Y / (norm + 1e-30))

    ax.plot_surface(x, y, z, facecolors=color,
                    linewidth=0, antialiased=True, alpha=0.9)
    ax.set_box_aspect([1, 1, 1])
    ax.set_title(fr'$Y_{{{l}}}^{{{m}}}$', pad=2)
    ax.set_axis_off()

def plot_angular_parts(orbital_set: OrbitalSet):
    l_values = sorted({l for l, _ in orbital_set.angular_orbitals})
    n_cols   = max(2 * l + 1 for l in l_values)

    fig = plt.figure(figsize=(3 * n_cols, 4 * len(l_values)))
    gs  = fig.add_gridspec(len(l_values), n_cols)

    for row, l in enumerate(l_values):
        ms        = sorted(m for (ll, m) in orbital_set.angular_orbitals if ll == l)
        col_start = (n_cols - len(ms)) // 2
        for j, m in enumerate(ms):
            ax = fig.add_subplot(gs[row, col_start + j], projection='3d')
            _angular_panel(ax, orbital_set, l, m)

    plt.tight_layout()
    plt.show()

# ── Full wavefunction ─────────────────────────────────────────────────────────

def _full_panel(ax, orbital_set: OrbitalSet, n, l, m):
    psi  = orbital_set.wavefunctions[(n, l, m)]
    lim  = orbital_set.grid_lims[n] / a_0
    vmax = np.abs(psi).max()

    ax.imshow(psi, extent=[-lim, lim, -lim, lim], origin='lower',
              cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='equal')
    ax.set_title(fr'$\psi_{{{n},{l},{m}}}$', fontsize=9)
    ax.set_xlabel(r'$x/a_0$', fontsize=7)
    ax.set_ylabel(r'$z/a_0$', fontsize=7)
    ax.tick_params(labelsize=6)

def plot_full_wavefunctions(orbital_set: OrbitalSet):
    by_n = {}
    for n, l, m in FULL_STATES:
        by_n.setdefault(n, []).append((l, m))

    n_rows = len(by_n)
    n_cols = max(len(v) for v in by_n.values())  # 9 (from n=3)

    fig = plt.figure(figsize=(2.5 * n_cols, 3.2 * n_rows))
    gs  = fig.add_gridspec(n_rows, n_cols, hspace=0.45, wspace=0.35)

    for row, n in enumerate(sorted(by_n)):
        states    = by_n[n]
        col_start = (n_cols - len(states)) // 2
        for j, (l, m) in enumerate(states):
            ax = fig.add_subplot(gs[row, col_start + j])
            _full_panel(ax, orbital_set, n, l, m)

    plt.show()

__all__ = ['plot_radial_parts', 'plot_angular_parts', 'plot_full_wavefunctions']
