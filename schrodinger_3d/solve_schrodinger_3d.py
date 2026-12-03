"""Solve the three-dimensional Schrödinger equation and plot the results.

The stationary problem is the eigenvalue equation

    -(ħ² / 2m) ∇²ψ + V(r) ψ = E ψ

for the isotropic harmonic oscillator, in units ħ = m = ω = 1:

    H = -½ ∇² + ½ (x² + y² + z²),
    E_(nx,ny,nz) = nx + ny + nz + 3/2.

The Laplacian is discretized with a Fourier pseudospectral method on a
periodic cube. The box is wide enough that the bound states vanish at the
boundary, so the periodic images do not affect the computed spectrum. The
lowest eigenpairs of the full three-dimensional Hamiltonian are obtained
with ARPACK (no separation of variables). They are then checked against the
known Hermite–Gaussian eigenfunctions.

A coherent state is also propagated with the Strang split-operator method.
Its centroid must follow the classical orbit x(t) = x0 cos(ω t).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.special import eval_hermite

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

HBAR = 1.0
MASS = 1.0
OMEGA = 1.0

# Stationary grid. N even puts a node on the origin; L = 7 is many
# oscillator lengths, so the Gaussian tail at the boundary is ~1e-11.
N_GRID = 32
BOX_L = 7.0
N_STATES = 20  # shells n = 0, 1, 2, 3: degeneracy 1 + 3 + 6 + 10

# Coherent-state propagation.
TD_N = 48
TD_L = 8.0
X0 = 1.6
DT = 0.005
N_PERIODS = 1.0

FONT_PATH = "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"


def configure_matplotlib() -> None:
    if Path(FONT_PATH).is_file():
        font_manager.fontManager.addfont(FONT_PATH)
        plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei"]
        plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["savefig.facecolor"] = "white"
    plt.rcParams["axes.linewidth"] = 0.8


def cartesian_grid(n: int, half_width: float) -> tuple[np.ndarray, float, np.ndarray]:
    """Periodic grid x ∈ [-L, L). Returns the 1D axis, spacing, and |k|."""
    spacing = 2.0 * half_width / n
    axis = -half_width + spacing * np.arange(n)
    wave_number = 2.0 * np.pi * np.fft.fftfreq(n, d=spacing)
    return axis, spacing, wave_number


def spectral_grids(n: int, half_width: float):
    axis, spacing, wave_number = cartesian_grid(n, half_width)
    zz, yy, xx = np.meshgrid(axis, axis, axis, indexing="ij")
    kinetic = 0.5 * (
        wave_number[None, None, :] ** 2
        + wave_number[None, :, None] ** 2
        + wave_number[:, None, None] ** 2
    )
    return axis, spacing, xx, yy, zz, kinetic


def oscillator_potential(xx, yy, zz, omega: float = OMEGA) -> np.ndarray:
    return 0.5 * MASS * omega**2 * (xx**2 + yy**2 + zz**2)


def solve_stationary(n: int, half_width: float, n_states: int, omega: float = OMEGA):
    """Lowest eigenpairs of the 3D Hamiltonian on the pseudospectral grid."""
    axis, spacing, xx, yy, zz, kinetic = spectral_grids(n, half_width)
    potential = oscillator_potential(xx, yy, zz, omega)
    dim = n**3

    def apply_hamiltonian(vector: np.ndarray) -> np.ndarray:
        wave = vector.reshape(n, n, n)
        kinetic_wave = np.fft.ifftn(kinetic * np.fft.fftn(wave)).real
        return (kinetic_wave + potential * wave).ravel()

    operator = LinearOperator((dim, dim), matvec=apply_hamiltonian, dtype=np.float64)
    rng = np.random.default_rng(0)
    start = rng.standard_normal(dim)
    start /= np.linalg.norm(start)
    eigenvalues, eigenvectors = eigsh(
        operator,
        k=n_states,
        which="SA",
        tol=1e-12,
        ncv=min(dim - 1, max(8 * n_states, 160)),
        v0=start,
        maxiter=dim,
    )
    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    # ARPACK normalizes Σ v² = 1. Convert to ∫|ψ|² dV = 1.
    eigenvectors /= spacing ** 1.5
    return axis, spacing, xx, yy, zz, eigenvalues, eigenvectors


def hermite_gaussian_1d(quantum_number: int, axis: np.ndarray, omega: float = OMEGA) -> np.ndarray:
    """Normalized 1D oscillator function. ħ = m = 1, length unit is 1/√ω."""
    scale = np.sqrt(omega)
    xi = scale * axis
    hermite = eval_hermite(quantum_number, xi)
    # ψ_n(x) = (ω/π)^{1/4} (2^n n!)^{-1/2} e^{-ξ²/2} H_n(ξ), ξ = √ω x.
    norm = (scale / (np.sqrt(np.pi) * (2.0**quantum_number) * math.factorial(quantum_number))) ** 0.5
    return norm * np.exp(-0.5 * xi**2) * hermite


def analytical_basis(axis: np.ndarray, spacing: float, max_shell: int, omega: float = OMEGA):
    """Tensor-product eigenfunctions with nx + ny + nz <= max_shell, energy order."""
    labels = [
        (nx, ny, nz)
        for shell in range(max_shell + 1)
        for nx in range(shell, -1, -1)
        for ny in range(shell - nx, -1, -1)
        for nz in [shell - nx - ny]
    ]
    one_d = [hermite_gaussian_1d(q, axis, omega) for q in range(max_shell + 1)]
    waves = []
    for nx, ny, nz in labels:
        # Axis 0 is z, axis 1 is y, axis 2 is x.
        wave = one_d[nz][:, None, None] * one_d[ny][None, :, None] * one_d[nx][None, None, :]
        waves.append(wave.ravel())
    analytical = np.column_stack(waves)
    # Grid quadrature of the exact functions is not identically 1.
    analytical /= np.sqrt(np.sum(analytical**2, axis=0) * spacing**3)
    energies = np.array([(nx + ny + nz + 1.5) * omega for nx, ny, nz in labels])
    return labels, energies, analytical


def align_degenerate_subspaces(eigenvalues, eigenvectors, labels, exact_energies, analytical, spacing):
    """Rotate each numerical energy shell onto the analytical basis."""
    aligned = eigenvectors.copy()
    used = np.zeros(len(labels), dtype=bool)
    shell_edges = [0]
    for index in range(1, len(eigenvalues)):
        if eigenvalues[index] - eigenvalues[index - 1] > 0.2:
            shell_edges.append(index)
    shell_edges.append(len(eigenvalues))

    for start, stop in zip(shell_edges, shell_edges[1:]):
        shell_energy = exact_energies[np.argmin(np.abs(exact_energies - eigenvalues[start]))]
        analytical_index = np.flatnonzero(np.abs(exact_energies - shell_energy) < 1e-8)
        if len(analytical_index) != stop - start:
            raise RuntimeError(
                f"Shell at E≈{eigenvalues[start]:.6f} has {stop - start} numerical "
                f"states but {len(analytical_index)} analytical states."
            )
        numerical = eigenvectors[:, start:stop]
        reference = analytical[:, analytical_index]
        overlap = (reference.T @ numerical) * spacing**3
        # Column a of `rotated` is the projection of analytical state a.
        rotated = numerical @ overlap.T
        rotated /= np.sqrt(np.sum(rotated**2, axis=0) * spacing**3)
        overlap = (reference.T @ rotated) * spacing**3
        for column in range(rotated.shape[1]):
            sign = np.sign(overlap[column, column])
            rotated[:, column] *= 1.0 if sign == 0.0 else sign
        overlap = (reference.T @ rotated) * spacing**3
        if np.any(np.abs(np.diag(overlap)) < 0.99):
            raise RuntimeError(
                f"Shell at E≈{eigenvalues[start]:.3f} did not match the analytical basis. "
                f"Diagonal overlaps: {np.diag(overlap)}"
            )
        aligned[:, start:stop] = rotated
        used[analytical_index] = True

    if not np.all(used[: len(eigenvalues)]):
        raise RuntimeError("Not every analytical state in the computed shells was matched.")

    ordered_labels = []
    ordered_exact = []
    overlaps = []
    for start, stop in zip(shell_edges, shell_edges[1:]):
        shell_energy = exact_energies[np.argmin(np.abs(exact_energies - eigenvalues[start]))]
        analytical_index = np.flatnonzero(np.abs(exact_energies - shell_energy) < 1e-8)
        reference = analytical[:, analytical_index]
        overlap = (reference.T @ aligned[:, start:stop]) * spacing**3
        for column, slot in enumerate(analytical_index):
            ordered_labels.append(labels[slot])
            ordered_exact.append(exact_energies[slot])
            overlaps.append(float(overlap[column, column]))
    return aligned, ordered_labels, np.array(ordered_exact), np.array(overlaps)


def propagate_coherent_state(n: int, half_width: float, x0: float, dt: float, periods: float):
    """Strang splitting of a displaced Gaussian. Returns history and frames."""
    axis, spacing, xx, yy, zz, kinetic = spectral_grids(n, half_width)
    potential = oscillator_potential(xx, yy, zz)
    wave = np.pi ** (-0.75) * np.exp(-0.5 * ((xx - x0) ** 2 + yy**2 + zz**2))
    wave = wave.astype(np.complex128)
    wave /= np.sqrt(np.sum(np.abs(wave) ** 2) * spacing**3)

    half_potential = np.exp(-0.5j * potential * dt)
    kinetic_phase = np.exp(-1j * kinetic * dt)
    period = 2.0 * np.pi / OMEGA
    n_steps = int(round(periods * period / dt))
    kx = 2.0 * np.pi * np.fft.fftfreq(n, d=spacing)

    times = np.zeros(n_steps + 1)
    centroid_x = np.zeros(n_steps + 1)
    centroid_p = np.zeros(n_steps + 1)
    energy = np.zeros(n_steps + 1)
    norm = np.zeros(n_steps + 1)
    frame_stride = max(1, n_steps // 48)
    frames = []
    frame_times = []

    def observables(state, step_index):
        density = np.abs(state) ** 2
        norm[step_index] = np.sum(density) * spacing**3
        centroid_x[step_index] = np.sum(density * xx) * spacing**3
        momentum_state = np.fft.ifftn(kx[None, None, :] * np.fft.fftn(state))
        centroid_p[step_index] = np.real(np.sum(np.conj(state) * momentum_state) * spacing**3)
        kinetic_state = np.fft.ifftn(kinetic * np.fft.fftn(state))
        energy[step_index] = np.real(np.sum(np.conj(state) * (kinetic_state + potential * state)) * spacing**3)
        times[step_index] = step_index * dt

    def column_density(state):
        # Integrate along z (axis 0). Result is indexed [y, x].
        return np.sum(np.abs(state) ** 2, axis=0) * spacing

    observables(wave, 0)
    frames.append(column_density(wave))
    frame_times.append(0.0)
    for step in range(1, n_steps + 1):
        wave *= half_potential
        wave = np.fft.ifftn(kinetic_phase * np.fft.fftn(wave))
        wave *= half_potential
        observables(wave, step)
        if step % frame_stride == 0 or step == n_steps:
            frames.append(column_density(wave))
            frame_times.append(step * dt)
    classical_x = x0 * np.cos(OMEGA * times)
    classical_p = -x0 * np.sin(OMEGA * times)
    exact_energy = 1.5 * OMEGA + 0.5 * MASS * OMEGA**2 * x0**2
    return {
        "axis": axis,
        "spacing": spacing,
        "times": times,
        "centroid_x": centroid_x,
        "centroid_p": centroid_p,
        "classical_x": classical_x,
        "classical_p": classical_p,
        "energy": energy,
        "exact_energy": exact_energy,
        "norm": norm,
        "frames": np.stack(frames, axis=0),
        "frame_times": np.asarray(frame_times),
    }


def state_by_label(labels, eigenvectors, quantum_numbers):
    index = labels.index(tuple(quantum_numbers))
    return eigenvectors[:, index]


def save_spectrum(eigenvalues, exact, labels, overlaps) -> None:
    shells = np.array([sum(label) for label in labels])
    shell_colors = {0: "#1b6ca8", 1: "#c45c26", 2: "#2f7d4a", 3: "#6b4c9a"}
    index = np.arange(1, len(eigenvalues) + 1)
    error = eigenvalues - exact

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), constrained_layout=True)

    ax = axes[0]
    for shell in range(4):
        mask = shells == shell
        ax.plot(
            index[mask],
            eigenvalues[mask],
            "o",
            ms=7,
            color=shell_colors[shell],
            label=rf"$n={shell}$，简并度 {int(mask.sum())}",
            zorder=3,
        )
    for energy in (1.5, 2.5, 3.5, 4.5):
        ax.axhline(energy, color="#888888", lw=0.7, ls="--", zorder=1)
    ax.set_xlabel("本征态序号")
    ax.set_ylabel(r"能量 $E\ /\ \hbar\omega$")
    ax.set_title("三维谐振子能级")
    ax.set_xlim(0.3, len(eigenvalues) + 0.7)
    ax.set_ylim(1.15, 5.05)
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1]
    ax.axhline(0.0, color="#888888", lw=0.7)
    for shell in range(4):
        mask = shells == shell
        ax.plot(index[mask], error[mask] * 1e14, "o", ms=6, color=shell_colors[shell])
    ax.set_xlabel("本征态序号")
    ax.set_ylabel(r"$(E_{\mathrm{num}}-E_{\mathrm{exact}})\times 10^{14}$")
    ax.set_title("与解析能级之差")
    ax.set_xlim(0.3, len(eigenvalues) + 0.7)

    fig.suptitle(
        rf"最大偏差 {np.max(np.abs(error)):.2e}，最小重叠 {overlaps.min():.6f}",
        fontsize=11,
    )
    fig.savefig(FIG_DIR / "spectrum.png", dpi=160)
    plt.close(fig)


def save_wavefunctions(axis, labels, eigenvectors, n: int) -> dict:
    """Signed ψ(x, y, 0) for six states. Returns the slices used for the HTML view."""
    chosen = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (2, 0, 0), (1, 1, 0), (3, 0, 0)]
    iz = n // 2  # z = 0
    slices = {}
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 7.2), constrained_layout=True)
    extent = [axis[0], axis[-1], axis[0], axis[-1]]
    for ax, quantum_numbers in zip(axes.ravel(), chosen):
        wave = state_by_label(labels, eigenvectors, quantum_numbers).reshape(n, n, n)
        plane = wave[iz].real  # shape (y, x)
        limit = np.max(np.abs(plane))
        image = ax.imshow(
            plane,
            origin="lower",
            extent=extent,
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            interpolation="bilinear",
        )
        if plane.min() < 0.0 < plane.max():
            # The nodal set of a product state has a saddle at the origin.
            # Contouring the coarse grid kinks there, so interpolate first.
            fine = np.linspace(-4.2, 4.2, 241)
            interpolant = RegularGridInterpolator((axis, axis), plane, bounds_error=False, fill_value=0.0)
            yy, xx = np.meshgrid(fine, fine, indexing="ij")
            fine_plane = interpolant(np.stack([yy, xx], axis=-1))
            ax.contour(fine, fine, fine_plane, levels=[0.0], colors="black", linewidths=0.7)
        nx, ny, nz = quantum_numbers
        ax.set_title(rf"$(n_x,n_y,n_z)=({nx},{ny},{nz})$")
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")
        ax.set_xlim(-4.2, 4.2)
        ax.set_ylim(-4.2, 4.2)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        slices[f"{nx}{ny}{nz}"] = np.round(plane, 5).tolist()
    fig.suptitle(r"波函数切片 $\psi(x,y,z{=}0)$，黑线为零点（节面）", fontsize=13)
    fig.savefig(FIG_DIR / "wavefunctions.png", dpi=160)
    plt.close(fig)
    return slices


def _plane_colors(values, cmap, norm, threshold: float):
    """One RGBA color per surface quad. Near-zero quads are transparent."""
    colors = cmap(norm(values))[:-1, :-1].copy()
    visible = values[:-1, :-1] >= threshold
    colors[..., 3] = np.where(visible, 0.96, 0.0)
    return colors


def save_orthogonal_slices(axis, labels, eigenvectors, n: int) -> None:
    chosen = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (2, 0, 0)]
    window = np.flatnonzero(np.abs(axis) <= 3.4)
    sl = slice(window[0], window[-1] + 1)
    cropped = axis[sl]
    fig = plt.figure(figsize=(11.0, 9.2))
    for panel, quantum_numbers in enumerate(chosen, start=1):
        ax = fig.add_subplot(2, 2, panel, projection="3d")
        wave = state_by_label(labels, eigenvectors, quantum_numbers).reshape(n, n, n)
        density = wave.real**2
        origin = n // 2
        peak = float(density.max())
        # Plane reductions used only to decide whether the origin lies on a node.
        iz = origin if density[origin].max() >= 0.25 * peak else int(np.argmax(density.max(axis=(1, 2))))
        iy = origin if density[:, origin, :].max() >= 0.25 * peak else int(np.argmax(density.max(axis=(0, 2))))
        ix = origin if density[:, :, origin].max() >= 0.25 * peak else int(np.argmax(density.max(axis=(0, 1))))
        norm = plt.Normalize(0.0, peak)
        cmap = plt.get_cmap("inferno")
        threshold = 0.03 * peak

        def draw(coords_h, coords_v, values, const, which: str) -> None:
            horizontal, vertical = np.meshgrid(coords_h, coords_v, indexing="xy")
            colors = _plane_colors(values, cmap, norm, threshold)
            if which == "xy":
                xs, ys, zs = horizontal, vertical, np.full_like(horizontal, const)
            elif which == "xz":
                xs, ys, zs = horizontal, np.full_like(horizontal, const), vertical
            else:
                xs, ys, zs = np.full_like(horizontal, const), horizontal, vertical
            ax.plot_surface(
                xs,
                ys,
                zs,
                facecolors=colors,
                shade=False,
                linewidth=0,
                antialiased=False,
                rstride=1,
                cstride=1,
            )

        draw(cropped, cropped, density[iz, sl, sl], axis[iz], "xy")
        draw(cropped, cropped, density[sl, iy, sl], axis[iy], "xz")
        draw(cropped, cropped, density[sl, sl, ix], axis[ix], "yz")
        nx, ny, nz = quantum_numbers
        ax.set_title(rf"$|\psi|^2$，({nx},{ny},{nz})")
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")
        ax.set_zlabel(r"$z$")
        ax.set_xlim(-3.4, 3.4)
        ax.set_ylim(-3.4, 3.4)
        ax.set_zlim(-3.4, 3.4)
        ax.view_init(elev=24, azim=-60)
        ax.set_box_aspect((1, 1, 1))
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_facecolor((1, 1, 1, 0.0))
            pane.set_edgecolor((0.8, 0.8, 0.8, 1.0))
    fig.suptitle(r"概率密度 $|\psi|^2$ 的正交切片（原点落在节面上时改切到概率最大处）", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "orthogonal_slices.png", dpi=150)
    plt.close(fig)


def save_line_cuts(axis, labels, eigenvectors, n: int) -> None:
    """ψ along a coordinate axis compared with the exact Hermite–Gaussian product."""
    chosen = [(0, 0, 0), (1, 0, 0), (2, 0, 0)]
    midpoint = n // 2
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6), sharey=True, constrained_layout=True)
    for ax, quantum_numbers in zip(axes, chosen):
        wave = state_by_label(labels, eigenvectors, quantum_numbers).reshape(n, n, n)
        numerical = wave[midpoint, midpoint, :].real
        exact = (
            hermite_gaussian_1d(quantum_numbers[0], axis)
            * hermite_gaussian_1d(quantum_numbers[1], axis[midpoint])
            * hermite_gaussian_1d(quantum_numbers[2], axis[midpoint])
        )
        ax.plot(axis, exact, color="#1b6ca8", lw=2.2, label="解析")
        ax.plot(axis, numerical, color="#c45c26", lw=1.4, ls="--", label="数值")
        ax.set_xlim(-5, 5)
        ax.set_xlabel(r"$x$")
        nx, ny, nz = quantum_numbers
        ax.set_title(rf"$({nx},{ny},{nz})$")
        ax.axhline(0.0, color="#999999", lw=0.6)
    axes[0].set_ylabel(r"$\psi(x,0,0)$")
    axes[0].legend(frameon=False)
    fig.suptitle(r"坐标轴上的波函数：数值解与厄米–高斯解析式", fontsize=13)
    fig.savefig(FIG_DIR / "line_cuts.png", dpi=160)
    plt.close(fig)


def save_dynamics(history) -> None:
    axis = history["axis"]
    frames = history["frames"]
    # Four phases of the classical orbit: 0, π/2, π, 3π/2.
    targets = [0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi]
    frame_index = []
    frame_times = history["frame_times"]
    if frame_times is None or len(frame_times) != len(frames):
        frame_times = np.linspace(0.0, history["times"][-1], len(frames))
    for target in targets:
        frame_index.append(int(np.argmin(np.abs(frame_times - target))))

    fig = plt.figure(figsize=(11.2, 7.4))
    grid = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.05])
    extent = [axis[0], axis[-1], axis[0], axis[-1]]
    vmax = np.percentile(frames, 99.5)
    for panel, index in enumerate(frame_index):
        ax = fig.add_subplot(grid[0, panel])
        ax.imshow(
            frames[index],
            origin="lower",
            extent=extent,
            cmap="inferno",
            vmin=0.0,
            vmax=vmax,
            interpolation="bilinear",
        )
        centroid = float(np.interp(frame_times[index], history["times"], history["centroid_x"]))
        ax.plot([centroid], [0.0], marker="+", color="white", ms=9, mew=1.3)
        ax.set_xlim(-4.5, 4.5)
        ax.set_ylim(-4.5, 4.5)
        ax.set_title(rf"$t={frame_times[index]/np.pi:.2f}\,\pi$")
        ax.set_xlabel(r"$x$")
        if panel == 0:
            ax.set_ylabel(r"$y$")

    ax = fig.add_subplot(grid[1, 0:2])
    ax.plot(history["times"], history["classical_x"], color="#1b6ca8", lw=2.0, label=r"$x_0\cos\omega t$")
    ax.plot(
        history["times"][::4],
        history["centroid_x"][::4],
        color="#c45c26",
        ls="none",
        marker="o",
        ms=3.5,
        label=r"数值 $\langle x\rangle$",
    )
    ax.plot(history["times"], history["classical_p"], color="#2f7d4a", lw=1.5, label=r"$-x_0\sin\omega t$")
    ax.plot(
        history["times"][::4],
        history["centroid_p"][::4],
        color="#6b4c9a",
        ls="none",
        marker="s",
        ms=3.0,
        label=r"数值 $\langle p_x\rangle$",
    )
    ax.set_xlabel(r"时间 $t$")
    ax.set_ylabel(r"$\langle x\rangle,\ \langle p_x\rangle$")
    ax.set_title("质心跟随经典轨道")
    ax.legend(frameon=False, ncol=2, fontsize=8)

    ax = fig.add_subplot(grid[1, 2:4])
    ax.plot(history["times"], (history["energy"] - history["exact_energy"]) * 1e6, color="#1b6ca8", label=r"$\Delta E\times 10^{6}$")
    ax.plot(history["times"], (history["norm"] - 1.0) * 1e12, color="#c45c26", label=r"$(\|\psi\|^2-1)\times 10^{12}$")
    ax.set_xlabel(r"时间 $t$")
    ax.set_title("能量偏差与概率守恒")
    ax.legend(frameon=False)
    ax.axhline(0.0, color="#999999", lw=0.6)

    fig.suptitle(
        rf"含时演化：相干态 $x_0={X0}$，分裂算符 $\Delta t={DT}$",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "coherent_state.png", dpi=160)
    plt.close(fig)

    gif_frames = frames
    gif_times = frame_times
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    image = ax.imshow(
        gif_frames[0],
        origin="lower",
        extent=extent,
        cmap="inferno",
        vmin=0.0,
        vmax=vmax,
        interpolation="bilinear",
        animated=True,
    )
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(-4.5, 4.5)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    title = ax.set_title("")

    def update(frame_number):
        image.set_data(gif_frames[frame_number])
        title.set_text(rf"$\int|\psi|^2\,\mathrm{{d}}z$，  $t={gif_times[frame_number]:.2f}$")
        return image, title

    animation = FuncAnimation(fig, update, frames=len(gif_frames), blit=False)
    animation.save(FIG_DIR / "coherent_state.gif", writer=PillowWriter(fps=12))
    plt.close(fig)


def write_summary(eigenvalues, exact, labels, overlaps, history, slices) -> None:
    error = eigenvalues - exact
    payload = {
        "units": {"hbar": 1, "mass": 1, "omega": 1},
        "grid": {"n": N_GRID, "half_width": BOX_L},
        "labels": labels,
        "energy_numerical": np.round(eigenvalues, 12).tolist(),
        "energy_exact": exact.tolist(),
        "energy_error": error.tolist(),
        "max_abs_energy_error": float(np.max(np.abs(error))),
        "overlap_with_exact": overlaps.tolist(),
        "min_overlap": float(overlaps.min()),
        "coherent_state": {
            "x0": X0,
            "dt": DT,
            "max_abs_x_error": float(np.max(np.abs(history["centroid_x"] - history["classical_x"]))),
            "max_abs_p_error": float(np.max(np.abs(history["centroid_p"] - history["classical_p"]))),
            "max_abs_energy_error": float(np.max(np.abs(history["energy"] - history["exact_energy"]))),
            "max_abs_norm_error": float(np.max(np.abs(history["norm"] - 1.0))),
            "exact_energy": float(history["exact_energy"]),
        },
        "psi_xy_z0": slices,
    }
    axis, _, _ = cartesian_grid(N_GRID, BOX_L)
    payload["axis"] = np.round(axis, 6).tolist()
    # Downsample the coherent centroid so the HTML view stays small.
    stride = max(1, len(history["times"]) // 200)
    payload["centroid"] = {
        "t": np.round(history["times"][::stride], 5).tolist(),
        "x": np.round(history["centroid_x"][::stride], 6).tolist(),
        "x_exact": np.round(history["classical_x"][::stride], 6).tolist(),
        "p": np.round(history["centroid_p"][::stride], 6).tolist(),
        "p_exact": np.round(history["classical_p"][::stride], 6).tolist(),
    }
    (FIG_DIR / "summary.json").write_text(json.dumps(payload), encoding="utf-8")

    lines = [
        "三维各向同性谐振子，ħ = m = ω = 1",
        f"网格 N={N_GRID}, 盒子半宽 L={BOX_L}",
        f"{'序号':>4} {'(nx,ny,nz)':>12} {'E_num':>16} {'E_exact':>10} {'误差':>14} {'重叠':>10}",
    ]
    for i, (label, enum, ex, err, ov) in enumerate(
        zip(labels, eigenvalues, exact, error, overlaps), start=1
    ):
        lines.append(
            f"{i:4d} {str(label):>12} {enum:16.10f} {ex:10.4f} {err:14.3e} {ov:10.6f}"
        )
    lines.append(f"最大能级误差 {np.max(np.abs(error)):.3e}")
    lines.append(f"最小解析重叠 {overlaps.min():.6f}")
    coh = payload["coherent_state"]
    lines.append(
        "相干态 x0={x0}, dt={dt}: max|Δx|={max_abs_x_error:.3e}, "
        "max|Δp|={max_abs_p_error:.3e}, max|ΔE|={max_abs_energy_error:.3e}, "
        "max|Δnorm|={max_abs_norm_error:.3e}".format(**coh)
    )
    text = "\n".join(lines) + "\n"
    (FIG_DIR / "results.txt").write_text(text, encoding="utf-8")
    print(text)


def main() -> None:
    configure_matplotlib()
    print("求解定态三维薛定谔方程...")
    axis, spacing, xx, yy, zz, eigenvalues, eigenvectors = solve_stationary(
        N_GRID, BOX_L, N_STATES
    )
    labels, exact_energies, analytical = analytical_basis(axis, spacing, max_shell=3)
    eigenvectors, labels, exact, overlaps = align_degenerate_subspaces(
        eigenvalues, eigenvectors, labels, exact_energies, analytical, spacing
    )
    if np.max(np.abs(eigenvalues - exact)) > 1e-8:
        raise RuntimeError("能级误差超过 1e-8，伪谱网格需要加大。")
    if overlaps.min() < 0.999:
        raise RuntimeError("与解析波函数的重叠低于 0.999。")

    print("传播相干态...")
    history = propagate_coherent_state(TD_N, TD_L, X0, DT, N_PERIODS)
    if len(history["frame_times"]) != len(history["frames"]):
        raise RuntimeError("动画帧与时间轴长度不一致。")
    if np.max(np.abs(history["centroid_x"] - history["classical_x"])) > 5e-3:
        raise RuntimeError("相干态质心偏离经典轨道。")

    slices = save_wavefunctions(axis, labels, eigenvectors, N_GRID)
    save_spectrum(eigenvalues, exact, labels, overlaps)
    save_orthogonal_slices(axis, labels, eigenvectors, N_GRID)
    save_line_cuts(axis, labels, eigenvectors, N_GRID)
    save_dynamics(history)
    write_summary(eigenvalues, exact, labels, overlaps, history, slices)
    print(f"图像已写入 {FIG_DIR}")


if __name__ == "__main__":
    main()
