"""
Generate publication-quality figures for CQML PRX Intelligence paper.
Figure 1: Gradient variance scaling (log-log)
Figure 2: Simulability phase diagram
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as mpatches

# ============================================================
# Global style for PRX/APS journals
# ============================================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'text.usetex': False,
    'mathtext.fontset': 'dejavuserif',
})

# APS-friendly colors
CQML_COLOR = '#1f77b4'      # blue
UNSTRUCT_COLOR = '#d62728'   # red
THEORY_COLOR = '#2ca02c'     # green
PHASE_COLORS = ['#4575b4', '#91bfdb', '#fee090', '#fc8d59']


# ============================================================
# Figure 1: Gradient Variance Scaling
# ============================================================
def make_figure1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.2), gridspec_kw={'width_ratios': [1.2, 1]})

    # --- Data ---
    n_atoms = np.array([4, 6, 8, 10, 14, 18])
    var_cqml = np.array([6.1e-2, 2.9e-2, 1.6e-2, 1.0e-2, 5.2e-3, 3.1e-3])
    var_unstruct = np.array([4.0e-3, 2.5e-4, 1.6e-5, 9.5e-7, 3.7e-9, 1.5e-11])

    # Theory lines
    n_theory = np.linspace(3.5, 20, 100)
    var_theory_poly = 0.95 * n_theory**(-2)                     # Theta(n^-2)
    var_theory_exp = 0.5 * 2.0**(-n_theory)                     # O(2^-n)

    # --- Panel (a): Log-log gradient scaling ---
    ax1.loglog(n_atoms, var_cqml, 'o-', color=CQML_COLOR, markersize=7,
               linewidth=1.8, markeredgecolor='white', markeredgewidth=0.8,
               label='CQML (this work)', zorder=5)
    ax1.loglog(n_atoms, var_unstruct, 's-', color=UNSTRUCT_COLOR, markersize=7,
               linewidth=1.8, markeredgecolor='white', markeredgewidth=0.8,
               label='Unstructured VQC', zorder=5)

    # Theory prediction bands
    ax1.loglog(n_theory, var_theory_poly, '--', color=CQML_COLOR, alpha=0.5,
               linewidth=1.2, label=r'$\Theta(n^{-2})$ [Thm. 1]')
    ax1.loglog(n_theory, var_theory_exp, '--', color=UNSTRUCT_COLOR, alpha=0.5,
               linewidth=1.2, label=r'$O(2^{-n})$ [barren plateau]')

    # Shaded region: polynomial vs exponential
    ax1.fill_between(n_theory, var_theory_poly, var_theory_exp,
                      alpha=0.08, color='gray')

    # Annotations
    ax1.annotate(r'$10^8\times$ improvement',
                xy=(18, 3.1e-3), xytext=(10, 2e-1),
                fontsize=8, color='black',
                arrowprops=dict(arrowstyle='->', color='gray', lw=1.0),
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', edgecolor='gray', alpha=0.9))

    # Log-log slope annotation
    ax1.text(5.5, 5e-3, 'slope = $-2.08$', fontsize=8, color=CQML_COLOR,
             rotation=-18, fontstyle='italic')

    ax1.set_xlabel('Number of atoms $n$')
    ax1.set_ylabel(r'Var$[\partial\mathcal{L}/\partial\theta]$')
    ax1.set_title('(a) Gradient variance scaling')
    ax1.legend(loc='lower left', fontsize=7.5, framealpha=0.9)
    ax1.set_xlim(3.5, 22)
    ax1.set_ylim(1e-12, 5e-1)
    ax1.grid(True, alpha=0.2, which='both')

    # --- Panel (b): Ratio (quantum advantage in trainability) ---
    ratio = var_cqml / var_unstruct

    bars = ax2.bar(range(len(n_atoms)), ratio, color=CQML_COLOR, alpha=0.8,
                   edgecolor='white', linewidth=0.8)

    # Color gradient for bars
    for i, bar in enumerate(bars):
        intensity = 0.4 + 0.6 * (i / (len(bars) - 1))
        bar.set_facecolor(plt.cm.Blues(intensity))

    ax2.set_yscale('log')
    ax2.set_xticks(range(len(n_atoms)))
    ax2.set_xticklabels([str(n) for n in n_atoms])
    ax2.set_xlabel('Number of atoms $n$')
    ax2.set_ylabel('CQML / Unstructured ratio')
    ax2.set_title('(b) Trainability advantage')
    ax2.grid(True, alpha=0.2, axis='y', which='both')

    # Value labels on bars
    for i, (n, r) in enumerate(zip(n_atoms, ratio)):
        if r >= 1e4:
            ax2.text(i, r * 1.5, f'$10^{{{int(np.log10(r))}}}$',
                    ha='center', va='bottom', fontsize=7.5, fontweight='bold')
        else:
            ax2.text(i, r * 1.5, f'{int(r)}×',
                    ha='center', va='bottom', fontsize=7.5)

    plt.tight_layout(w_pad=2.0)
    plt.savefig('/Users/prabakarankannan/research/papers/CQML_PRXIntelligence_Submission/fig1_gradient_scaling.pdf')
    plt.savefig('/Users/prabakarankannan/research/papers/CQML_PRXIntelligence_Submission/fig1_gradient_scaling.png')
    plt.close()
    print("Figure 1 saved.")


# ============================================================
# Figure 2: Simulability Phase Diagram
# ============================================================
def make_figure2():
    fig, ax = plt.subplots(1, 1, figsize=(3.5, 3.5))

    # Phase diagram in (delta, kappa_max) space
    delta_range = np.linspace(0, 2.0, 500)
    kappa_range = np.linspace(0.5, 8.0, 500)
    D, K = np.meshgrid(delta_range, kappa_range)

    # Phase boundary: kappa * delta^2 = log(n) for n = 20 (representative)
    n_rep = 20
    log_n = np.log(n_rep)
    phase_param = K * D**2

    # Four phases
    # I:  delta = 0 (Clifford)
    # II: kappa * delta^2 <= log(n) (classically simulable)
    # III: kappa * delta^2 > log(n), kappa > O(1) (quantum advantage)
    # IV: kappa = O(1) (simulable via MPS)

    phase = np.zeros_like(D)
    phase[D < 0.05] = 0                                    # Phase I: Clifford
    phase[(D >= 0.05) & (phase_param <= log_n)] = 1        # Phase II: Simulable
    phase[(phase_param > log_n) & (K > 4.5)] = 2           # Phase III: Quantum advantage
    phase[(K <= 4.5) & (phase_param > log_n)] = 3          # Phase IV: MPS simulable

    # Custom colormap
    colors_map = ['#d4e6f1', '#aed6f1', '#f5b041', '#85c1e9']
    cmap = LinearSegmentedColormap.from_list('phase', colors_map, N=4)

    # Plot phases
    im = ax.contourf(D, K, phase, levels=[-0.5, 0.5, 1.5, 2.5, 3.5],
                      colors=colors_map, alpha=0.7)

    # Phase boundary curves
    # kappa * delta^2 = log(n)  =>  kappa = log(n) / delta^2
    delta_boundary = np.linspace(0.3, 2.0, 200)
    kappa_boundary = log_n / delta_boundary**2
    kappa_boundary = np.clip(kappa_boundary, 0, 8)
    ax.plot(delta_boundary, kappa_boundary, 'k-', linewidth=2.0, label=r'$\kappa_{\max}\delta^2 = \log n$')

    # Horizontal line at kappa = 4 (organic chemistry)
    ax.axhline(y=4, color='gray', linestyle=':', linewidth=1.0, alpha=0.7)
    ax.text(1.7, 4.15, r'$\kappa_{\max}=4$ (organic)', fontsize=7, color='gray',
            ha='right')

    # Phase labels
    ax.text(0.02, 6.5, 'I\nClifford', fontsize=8, fontweight='bold',
            color='#2c3e50', ha='center', va='center')
    ax.text(0.5, 2.5, 'II\nClassically\nsimulable', fontsize=8, fontweight='bold',
            color='#2c3e50', ha='center', va='center')
    ax.text(1.5, 7.0, 'III\nQuantum\nadvantage', fontsize=8, fontweight='bold',
            color='#7b241c', ha='center', va='center')
    ax.text(1.5, 2.0, 'IV\nMPS\nsimulable', fontsize=8, fontweight='bold',
            color='#2c3e50', ha='center', va='center')

    # Mark organic chemistry region
    ax.plot(0.8, 4.0, '*', color='#e74c3c', markersize=12, markeredgecolor='black',
            markeredgewidth=0.5, zorder=10)
    ax.annotate('Typical\norganic\nmolecule', xy=(0.8, 4.0), xytext=(1.3, 5.2),
               fontsize=7, ha='center',
               arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=1.0))

    ax.set_xlabel(r'Clifford deviation $\delta$')
    ax.set_ylabel(r'Maximum valence $\kappa_{\max}$')
    ax.set_title('Simulability phase diagram')
    ax.set_xlim(0, 2.0)
    ax.set_ylim(0.5, 8.0)
    ax.legend(loc='upper right', fontsize=7, framealpha=0.9)

    plt.tight_layout()
    plt.savefig('/Users/prabakarankannan/research/papers/CQML_PRXIntelligence_Submission/fig2_phase_diagram.pdf')
    plt.savefig('/Users/prabakarankannan/research/papers/CQML_PRXIntelligence_Submission/fig2_phase_diagram.png')
    plt.close()
    print("Figure 2 saved.")


if __name__ == "__main__":
    make_figure1()
    make_figure2()
    print("All figures generated successfully.")
