#!/usr/bin/env python3
"""
Interactive hydrogen orbital viewer.

Usage:
    python scripts/viewer.py
    python scripts/viewer.py -n 2 -l 1 -m 0

Controls (once the window is open):
    n / N  →  principal quantum number  ±1
    l / L  →  angular quantum number    ±1
    m / M  →  magnetic quantum number   ±1
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import matplotlib.pyplot as plt

from orbitals.numerics import radial_wavefunction, angular_wavefunction
from orbitals.constants import a_0

# ── Palette ───────────────────────────────────────────────────────────────────

BG       = '#000000'
GRID     = '#2a2a2a'
TICK     = '#777777'
TEXT     = '#eeeeee'
HINT     = '#aaaaaa'
POS_RGB  = np.array([0.31, 0.76, 0.97])   # cyan  — positive lobes
NEG_RGB  = np.array([0.95, 0.33, 0.27])   # red   — negative lobes

N_POINTS = 20_000

_SUBSHELL = {0: 's', 1: 'p', 2: 'd'}

# ── Sampling ──────────────────────────────────────────────────────────────────

def _sample(n, l, m, z=1):
    """
    Two-stage sampler that keeps all radial shells equally visible.

    Stage 1 — sample r from the radial probability density r²|R(r)|².
      Uniform box sampling weights points by ψ², so the 3s outer shells
      (small amplitude) get almost no points.  Sampling r from r²R²
      directly gives each shell its fair share.

    Stage 2 — sample (θ, φ) from |Y(θ,φ)|² sinθ via rejection.
      cosθ is drawn uniformly on [-1,1] (= sinθ dθ measure).

    Because ψ = R(r)·Y(θ,φ) factorises, the two stages are independent
    and their product gives the correct joint distribution |ψ|² r² sinθ.
    """
    rng  = np.random.default_rng()
    rmax = max(n * n * 3, 5) * a_0

    # ── Stage 1: radial ───────────────────────────────────────────────────────
    N_r    = 500_000
    r_c    = rng.uniform(0, rmax, N_r)
    R_c    = radial_wavefunction(r_c, n, l, z=z)
    P_r    = r_c**2 * R_c**2
    peak_r = P_r.max()
    if peak_r == 0:
        return np.zeros((3, 0)), np.zeros(0)
    r_pool = r_c[rng.uniform(0, 1, N_r) < (P_r / peak_r)]

    # ── Stage 2: angular ──────────────────────────────────────────────────────
    N_ang   = N_POINTS * 30
    phi_c   = rng.uniform(0, 2 * np.pi, N_ang)
    theta_c = np.arccos(rng.uniform(-1, 1, N_ang))   # uniform on sphere
    Y_c     = angular_wavefunction(theta_c, phi_c, l, m)
    Y_sq    = Y_c ** 2
    peak_Y  = Y_sq.max()
    if peak_Y == 0:
        return np.zeros((3, 0)), np.zeros(0)
    ang_keep         = rng.uniform(0, 1, N_ang) < (Y_sq / peak_Y)
    phi_p, theta_p   = phi_c[ang_keep], theta_c[ang_keep]
    Y_p              = Y_c[ang_keep]

    # ── Pair and convert ──────────────────────────────────────────────────────
    N_pts = min(len(r_pool), len(phi_p), N_POINTS)
    r_f, theta_f, phi_f = r_pool[:N_pts], theta_p[:N_pts], phi_p[:N_pts]
    psi_f = radial_wavefunction(r_f, n, l, z=z) * Y_p[:N_pts]

    x  = r_f * np.sin(theta_f) * np.cos(phi_f)
    y  = r_f * np.sin(theta_f) * np.sin(phi_f)
    zc = r_f * np.cos(theta_f)

    return np.stack([x, y, zc]) / a_0, psi_f


def _rgba(psi):
    """Cyan = positive lobe, red = negative lobe.  Fixed alpha so all shells
    appear at the same brightness — density is encoded by point count."""
    rgba          = np.ones((len(psi), 4))
    pos           = psi >= 0
    rgba[ pos, :3] = POS_RGB
    rgba[~pos, :3] = NEG_RGB
    rgba[:, 3]     = 0.25
    return rgba


# ── Viewer ────────────────────────────────────────────────────────────────────

class OrbitalViewer:
    def __init__(self, n, l, m):
        self.n, self.l, self.m = n, l, m
        self._build()
        self._plot()
        self.fig.canvas.mpl_connect('key_press_event', self._on_key)
        plt.show()

    # ── Construction ──────────────────────────────────────────────────────────

    def _build(self):
        plt.rcParams['keymap.yscale'] = []   # free up 'l' / 'L'
        plt.rcParams['keymap.xscale'] = []   # free up 'k'

        self.fig = plt.figure(figsize=(9, 8), facecolor=BG)
        try:
            self.fig.canvas.manager.set_window_title('Hydrogen Orbital Viewer')
        except Exception:
            pass

        self.ax = self.fig.add_axes([0.02, 0.07, 0.96, 0.87], projection='3d')

        self._title = self.fig.text(0.5, 0.96, '', ha='center', va='top',
                                    color=TEXT, fontsize=15)
        self.fig.text(0.5, 0.01,
                      'n / N   l / L   m / M   ( lowercase = +1,  uppercase = −1 )',
                      ha='center', color=HINT, fontsize=10, fontfamily='monospace')

    def _style_3d(self):
        ax = self.ax
        ax.set_facecolor(BG)

        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.fill = False
            pane.set_edgecolor(GRID)

        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.label.set_color(TEXT)
            try:
                axis._axinfo['grid']['color'] = GRID
            except Exception:
                pass

        ax.tick_params(colors=TICK, labelsize=8)
        ax.dist = 10

    # ── Interaction ───────────────────────────────────────────────────────────

    def _on_key(self, event):
        n, l, m = self.n, self.l, self.m

        if   event.key == 'n': n = min(n + 1, 3)
        elif event.key == 'N': n = max(n - 1, 1)
        elif event.key == 'l': l = min(l + 1, n - 1)
        elif event.key == 'L': l = max(l - 1, 0)
        elif event.key == 'm': m = min(m + 1, l)
        elif event.key == 'M': m = max(m - 1, -l)
        else:
            return

        # Clamp after n change
        l = min(l, n - 1)
        m = int(np.clip(m, -l, l))

        self.n, self.l, self.m = n, l, m
        self._plot()

    # ── Plotting ──────────────────────────────────────────────────────────────

    def _plot(self):
        self.ax.cla()
        self._style_3d()

        pts, psi = _sample(self.n, self.l, self.m)

        if psi.size:
            self.ax.scatter(*pts, c=_rgba(psi), s=1.2,
                            linewidths=0, depthshade=True)

        lim = max(self.n ** 2 * 3, 5)
        self.ax.set_xlim(-lim, lim)
        self.ax.set_ylim(-lim, lim)
        self.ax.set_zlim(-lim, lim)
        self.ax.set_xlabel('x / a₀', labelpad=4)
        self.ax.set_ylabel('y / a₀', labelpad=4)
        self.ax.set_zlabel('z / a₀', labelpad=4)

        sub = _SUBSHELL.get(self.l, '')
        self._title.set_text(
            fr'$\psi_{{n={self.n},\,l={self.l},\,m={self.m}}}$'
            f'  ·  {self.n}{sub}  orbital'
        )

        self.fig.canvas.draw_idle()


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Hydrogen orbital viewer')
    parser.add_argument('-n', type=int, default=1)
    parser.add_argument('-l', type=int, default=0)
    parser.add_argument('-m', type=int, default=0)
    args = parser.parse_args()

    n = max(1, min(args.n, 3))
    l = max(0, min(args.l, n - 1))
    m = int(np.clip(args.m, -l, l))

    OrbitalViewer(n=n, l=l, m=m)


if __name__ == '__main__':
    main()
