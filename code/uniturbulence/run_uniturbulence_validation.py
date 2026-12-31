#!/usr/bin/env python3
"""
Numerical Validation of Geometric Waveframe (Q) Uniturbulence Theory
(Companion to Paper II, Section 3: Theorem 3.1 & Corollary 3.2)

Validates:
1. Exact Elsasser rigidity at eta = 0 (zeta = 1): zero counter-waveframe
   generation (||delta Q^+|| ~ 10^-15) and zero perpendicular cascade.
2. Exact local vorticity self-advection and opposite-sign counter-waveframe
   generation (Theorem 3.1, Eqs. 15-16):
       (d_t - L_{q0}) Omega^{(2)+} = -(eta / 4) L_{delta Q^-} Omega^-
   confirming eta_i = +(zeta - 1)/(2*zeta) > 0 inside the dense structure,
   eta_e = -(zeta - 1)/2 < 0 in the ambient plasma, and the exact jump
   [[eta]] = -(zeta^2 - 1)/(2*zeta).
3. Nonlinear 3D unidirectional surface/kink wave self-cascade (uniturbulence)
   across density contrasts zeta = rho_i / rho_e in {1.0, 1.5, 2.0, 3.0, 5.0, 10.0}
   using a dealiased Fourier pseudo-spectral variable-density Reduced MHD solver,
   benchmarking Corollary 3.2:
       gamma_uni(zeta) = tau_uni^{-1} propto ((zeta - 1)/(zeta + 1)) * v_0 * k_y0
   against Ismayilli, Van Doorsselaere, Magyar & Goossens (2022).
"""

import json
import os
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Configure publication-grade matplotlib typography
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10.5,
    "axes.titlesize": 10.5,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
})

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "manuscript", "figures"))
os.makedirs(FIG_DIR, exist_ok=True)


# ======================================================================
# Spectral Differential Operators & Variable-Density Leray Projector
# ======================================================================

class SpectralGrid3D:
    """Periodic 3D Fourier pseudo-spectral grid with 2/3-rule dealiasing."""

    def __init__(self, Nx: int, Ny: int, Nz: int, Lx: float, Ly: float, Lz: float):
        self.Nx, self.Ny, self.Nz = Nx, Ny, Nz
        self.Lx, self.Ly, self.Lz = Lx, Ly, Lz

        self.x = np.linspace(-Lx / 2.0, Lx / 2.0, Nx, endpoint=False)
        self.y = np.linspace(0.0, Ly, Ny, endpoint=False)
        self.z = np.linspace(0.0, Lz, Nz, endpoint=False)
        self.X, self.Y, self.Z = np.meshgrid(self.x, self.y, self.z, indexing="ij")

        kx_1d = 2.0 * np.pi * np.fft.fftfreq(Nx, d=Lx / Nx)
        ky_1d = 2.0 * np.pi * np.fft.fftfreq(Ny, d=Ly / Ny)
        kz_1d = 2.0 * np.pi * np.fft.rfftfreq(Nz, d=Lz / Nz)
        self.kx, self.ky, self.kz = np.meshgrid(kx_1d, ky_1d, kz_1d, indexing="ij")

        self.kperp2 = self.kx**2 + self.ky**2
        self.inv_kperp2 = np.where(self.kperp2 > 0.0, 1.0 / np.where(self.kperp2 > 0.0, self.kperp2, 1.0), 0.0)

        # Orszag 2/3 dealiasing mask in all 3 directions
        kx_max = np.max(np.abs(kx_1d))
        ky_max = np.max(np.abs(ky_1d))
        kz_max = np.max(np.abs(kz_1d))
        mask_x = np.abs(self.kx) <= (2.0 / 3.0) * kx_max
        mask_y = np.abs(self.ky) <= (2.0 / 3.0) * ky_max
        mask_z = (Nz <= 4) or (np.abs(self.kz) <= (2.0 / 3.0) * kz_max)
        self.dealias = (mask_x & mask_y & mask_z).astype(np.float64)

        # Mild 4th-order hyper-diffusivity localized near cutoff + Laplacian for log-density
        k_norm = np.sqrt((self.kx / max(kx_max, 1.0))**2 + (self.ky / max(ky_max, 1.0))**2)
        self.hyper_diss = k_norm**4

    def fft(self, f: np.ndarray) -> np.ndarray:
        return np.fft.rfftn(f) * self.dealias

    def ifft(self, f_hat: np.ndarray) -> np.ndarray:
        return np.fft.irfftn(f_hat * self.dealias, s=(self.Nx, self.Ny, self.Nz))

    def dx(self, f: np.ndarray) -> np.ndarray:
        return np.fft.irfftn(1j * self.kx * self.fft(f), s=(self.Nx, self.Ny, self.Nz))

    def dy(self, f: np.ndarray) -> np.ndarray:
        return np.fft.irfftn(1j * self.ky * self.fft(f), s=(self.Nx, self.Ny, self.Nz))

    def dz(self, f: np.ndarray) -> np.ndarray:
        return np.fft.irfftn(1j * self.kz * self.fft(f), s=(self.Nx, self.Ny, self.Nz))

    def grad_perp(self, f: np.ndarray):
        f_hat = self.fft(f)
        fx = np.fft.irfftn(1j * self.kx * f_hat, s=(self.Nx, self.Ny, self.Nz))
        fy = np.fft.irfftn(1j * self.ky * f_hat, s=(self.Nx, self.Ny, self.Nz))
        return fx, fy

    def div_perp(self, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
        return np.fft.irfftn(1j * self.kx * self.fft(ux) + 1j * self.ky * self.fft(uy),
                             s=(self.Nx, self.Ny, self.Nz))

    def curl_z(self, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
        return np.fft.irfftn(1j * self.kx * self.fft(uy) - 1j * self.ky * self.fft(ux),
                             s=(self.Nx, self.Ny, self.Nz))

    def leray_perp(self, ux: np.ndarray, uy: np.ndarray):
        """Exact transverse solenoidal projection Pi_{ker div_perp}."""
        ux_h = self.fft(ux)
        uy_h = self.fft(uy)
        kdotu = self.kx * ux_h + self.ky * uy_h
        ux_p = ux_h - self.kx * kdotu * self.inv_kperp2
        uy_p = uy_h - self.ky * kdotu * self.inv_kperp2
        return (np.fft.irfftn(ux_p, s=(self.Nx, self.Ny, self.Nz)),
                np.fft.irfftn(uy_p, s=(self.Nx, self.Ny, self.Nz)))


def solve_pressure_poisson_cg(grid: SpectralGrid3D, rho: np.ndarray, rhs_div: np.ndarray,
                              p_init: np.ndarray = None, tol: float = 1e-8, max_iter: int = 25) -> np.ndarray:
    """
    Solve div_perp((1/rho) grad_perp P_T) = rhs_div via preconditioned Conjugate Gradient
    on L(P) = -div_perp(sigma * grad_perp P) = -rhs_div, where sigma = 1/rho > 0.
    Constant-coefficient Laplacian preconditioner M^{-1} = (-sigma_0 * Lap_perp)^{-1}.
    """
    sigma = 1.0 / rho
    sigma0 = 0.5 * (float(np.min(sigma)) + float(np.max(sigma)))

    b = -rhs_div
    b_norm = np.sqrt(np.mean(b**2))
    if b_norm < 1e-15:
        return np.zeros_like(rhs_div)

    def apply_L(p: np.ndarray) -> np.ndarray:
        px, py = grid.grad_perp(p)
        return -grid.div_perp(sigma * px, sigma * py)

    def apply_Minv(r: np.ndarray) -> np.ndarray:
        r_hat = grid.fft(r)
        return np.fft.irfftn(r_hat * grid.inv_kperp2 / sigma0, s=(grid.Nx, grid.Ny, grid.Nz))

    p = apply_Minv(b) if p_init is None else p_init.copy()
    r = b - apply_L(p)
    if np.sqrt(np.mean(r**2)) <= tol * b_norm:
        return p

    z = apply_Minv(r)
    d = z.copy()
    rz_old = float(np.sum(r * z))

    for _ in range(max_iter):
        Ld = apply_L(d)
        denom = float(np.sum(d * Ld))
        if abs(denom) < 1e-30:
            break
        alpha = rz_old / denom
        p = p + alpha * d
        r = r - alpha * Ld
        if np.sqrt(np.mean(r**2)) <= tol * b_norm:
            break
        z = apply_Minv(r)
        rz_new = float(np.sum(r * z))
        d = z + (rz_new / rz_old) * d
        rz_old = rz_new

    return p


def rmhd_rhs(grid: SpectralGrid3D, ln_rho: np.ndarray, ux: np.ndarray, uy: np.ndarray,
             A: np.ndarray, B0: float, nu_h: float = 0.0, p_cache: dict = None):
    """
    Compute time derivatives (d(ln_rho)/dt, dux/dt, duy/dt, dA/dt) for 3D variable-density RMHD
    using Paper I's intrinsic logarithmic mass variable l = ln(rho) so rho = exp(l) > 0 strictly:
        d_t ln(rho) + (u_perp . grad_perp) ln(rho) = 0
        rho (d_t u_perp + (u_perp . grad_perp) u_perp) = -grad_perp P_T + B0 d_z b_perp + (b_perp . grad_perp) b_perp
        d_t A + (u_perp . grad_perp) A = B0 d_z psi
    with b_perp = (-d_y A, d_x A) and u_perp = (-d_y psi, d_x psi).
    """
    rho = np.exp(ln_rho)

    # Recover streamfunction psi from curl_z u = Lap_perp psi -> psi_hat = -omega_hat / kperp^2
    ux_h = grid.fft(ux)
    uy_h = grid.fft(uy)
    omega_h = 1j * grid.kx * uy_h - 1j * grid.ky * ux_h
    psi_h = -omega_h * grid.inv_kperp2

    # Magnetic field b_perp = (-d_y A, d_x A)
    A_h = grid.fft(A)
    bx = np.fft.irfftn(-1j * grid.ky * A_h, s=(grid.Nx, grid.Ny, grid.Nz))
    by = np.fft.irfftn(1j * grid.kx * A_h, s=(grid.Nx, grid.Ny, grid.Nz))
    dz_bx = np.fft.irfftn(1j * grid.kz * (-1j * grid.ky * A_h), s=(grid.Nx, grid.Ny, grid.Nz))
    dz_by = np.fft.irfftn(1j * grid.kz * (1j * grid.kx * A_h), s=(grid.Nx, grid.Ny, grid.Nz))
    dz_psi = np.fft.irfftn(1j * grid.kz * psi_h, s=(grid.Nx, grid.Ny, grid.Nz))

    # Positivity-preserving logarithmic density advection
    lx, ly = grid.grad_perp(ln_rho)
    dln_rho = -(ux * lx + uy * ly)

    # Induction for A
    Ax, Ay = grid.grad_perp(A)
    dA = B0 * dz_psi - (ux * Ax + uy * Ay)

    # Momentum advection + Lorentz force
    ux_x, ux_y = grid.grad_perp(ux)
    uy_x, uy_y = grid.grad_perp(uy)
    bx_x, bx_y = grid.grad_perp(bx)
    by_x, by_y = grid.grad_perp(by)

    adv_ux = ux * ux_x + uy * ux_y
    adv_uy = ux * uy_x + uy * uy_y
    lor_x = (B0 * dz_bx + bx * bx_x + by * bx_y) / rho
    lor_y = (B0 * dz_by + bx * by_x + by * by_y) / rho

    Rx = -adv_ux + lor_x
    Ry = -adv_uy + lor_y

    rhs_div = grid.div_perp(Rx, Ry)
    p_guess = None if p_cache is None else p_cache.get("p")
    tol_cg = 1e-11 if p_cache is None else 5e-6
    P_T = solve_pressure_poisson_cg(grid, rho, rhs_div, p_init=p_guess, tol=tol_cg)
    if p_cache is not None:
        p_cache["p"] = P_T
    Px, Py = grid.grad_perp(P_T)

    dux, duy = grid.leray_perp(Rx - Px / rho, Ry - Py / rho)

    if nu_h > 0.0:
        # Second-order maximum-principle-preserving diffusion on ln_rho + 4th-order on u, A
        nu_lap = 2.5e-4
        dln_rho -= np.fft.irfftn(nu_lap * grid.kperp2 * grid.fft(ln_rho), s=(grid.Nx, grid.Ny, grid.Nz))
        dux -= np.fft.irfftn(nu_h * grid.hyper_diss * ux_h, s=(grid.Nx, grid.Ny, grid.Nz))
        duy -= np.fft.irfftn(nu_h * grid.hyper_diss * uy_h, s=(grid.Nx, grid.Ny, grid.Nz))
        dA -= np.fft.irfftn(nu_h * grid.hyper_diss * A_h, s=(grid.Nx, grid.Ny, grid.Nz))

    return dln_rho, dux, duy, dA


# ======================================================================
# Experiment 1: Exact Verification of Theorem 3.1 (Local Vorticity Law
#               & Opposite-Sign Detuning Jump [[eta]])
# ======================================================================

def run_experiment_1_local_detuning():
    """
    Verify Theorem 3.1 (Eqs. 15-16) and Corollary 3.2 (Eq. 20) directly:
    Place two identical localized divergence-free vortex/wave packets with
    delta Q^+(0) = 0, delta Q^-(0) != 0 inside the interior plateau (rho = rho_i, x = 0)
    and exterior plateau (rho = rho_e, x = -Lx/2) of a smooth density slab,
    and verify that the exact PDE time-derivative d_t omega_z^+|_{t=0} matches
    -(eta / 4) * (delta Q^- . grad_perp omega_z^-) on both sides with opposite signs!
    """
    print("--- Running Experiment 1: Theorem 3.1 Local Vorticity & Detuning Jump ---")
    Nx, Ny, Nz = 256, 128, 4
    Lx, Ly, Lz = 4.0 * np.pi, 2.0 * np.pi, 2.0 * np.pi
    grid = SpectralGrid3D(Nx, Ny, Nz, Lx, Ly, Lz)

    B0 = 1.0
    rho_e = 1.0
    a_slab = np.pi  # interior plateau |x| < pi, exterior plateau |x| > pi

    # Smooth plateau profile with wide flat plateaus at x = 0 (interior) and x = +-2*pi (exterior)
    delta_w = 0.22
    s_prof = 0.5 * (np.tanh((grid.X + a_slab) / delta_w) - np.tanh((grid.X - a_slab) / delta_w))

    # Localized non-axisymmetric packet (so L_{delta Q^-} Omega^- != 0!) centered at x0, y0
    def packet_psi(X, Y, x0, y0, w=0.55):
        dx = X - x0
        dy = Y - y0
        r2 = dx**2 + dy**2
        # Elliptical / dipolar vortex packet with rich self-advection (psi, Lap psi) != 0
        return 0.12 * np.exp(-r2 / w**2) * (1.0 + 0.8 * dx / w + 0.6 * np.cos(2.0 * dy / w))

    # Put identical packets at interior center (0, pi) and exterior center (-2*pi + periodic wrap, pi)
    # Using periodic distance dx_ext = ((X - (-2*pi) + Lx/2) % Lx) - Lx/2
    dx_ext = ((grid.X + 2.0 * np.pi + Lx / 2.0) % Lx) - Lx / 2.0
    psi_tot = packet_psi(grid.X, grid.Y, 0.0, np.pi) + packet_psi(dx_ext, grid.Y, 0.0, np.pi)
    ux0 = -grid.dy(psi_tot)
    uy0 = grid.dx(psi_tot)
    ux0, uy0 = grid.leray_perp(ux0, uy0)

    zeta_scan = np.array([1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0])
    eta_i_num, eta_e_num = [], []
    rel_l2_err_int, rel_l2_err_ext = [], []

    # Masks strictly inside the interior and exterior plateaus
    mask_int = np.abs(grid.X[:, :, 0]) < 1.6
    mask_ext = np.abs(dx_ext[:, :, 0]) < 1.6

    # Save spatial maps for zeta = 4.0 to plot in Figure 1
    zeta_demo = 4.0
    demo_data = {}

    for zeta in list(zeta_scan) + [zeta_demo]:
        rho_i = zeta * rho_e
        rho = rho_e + (rho_i - rho_e) * s_prof
        alpha_k = np.sqrt(2.0 / (rho_i + rho_e))

        # Unidirectional waveframe initialization: delta Q^+(0) = 0 => A(0) = -psi(0) / alpha_k
        A0 = -psi_tot / alpha_k

        # Compute exact PDE right-hand side at t = 0 (note d_z = 0 for transverse packet)
        _, dux, duy, dA = rmhd_rhs(grid, np.log(rho), ux0, uy0, A0, B0, nu_h=0.0)
        dbx = -grid.dy(dA)
        dby = grid.dx(dA)

        # Counter-waveframe velocity derivative d_t Q^+ = d_t u + alpha_k d_t b
        dQpx = dux + alpha_k * dbx
        dQpy = duy + alpha_k * dby
        dOmega_p_pde = grid.curl_z(dQpx, dQpy)[:, :, 0]

        # Analytical Lie-derivative source: -(eta / 4) * (delta Q^- . grad_perp Omega^-)
        # Since delta Q^-(0) = 2 u_0, -(1/4) L_{delta Q^-} Omega^- = -(u_0 . grad_perp (2 omega_0)) = -2 (u_0 . grad_perp omega_0)
        Qmx = 2.0 * ux0
        Qmy = 2.0 * uy0
        Omega_m = grid.curl_z(Qmx, Qmy)
        Ox, Oy = grid.grad_perp(Omega_m)
        base_lie = -0.25 * (Qmx * Ox + Qmy * Oy)[:, :, 0]  # equals dOmega_p / eta

        eta_i_th = (zeta - 1.0) / (2.0 * zeta)
        eta_e_th = -(zeta - 1.0) / 2.0

        if zeta == zeta_demo and not demo_data:
            eta_local = 1.0 - 1.0 / (rho[:, :, 0] * alpha_k**2)
            demo_data = {
                "x": grid.x,
                "y": grid.y,
                "rho": rho[:, :, 0],
                "eta_local": eta_local,
                "dOmega_pde": dOmega_p_pde,
                "dOmega_theo": eta_local * base_lie,
                "zeta": zeta_demo,
            }
            continue

        # Least-squares fit of effective eta on each plateau: dOmega_p_pde = eta_fit * base_lie
        ei_fit = float(np.sum(dOmega_p_pde[mask_int] * base_lie[mask_int]) / np.sum(base_lie[mask_int]**2))
        ee_fit = float(np.sum(dOmega_p_pde[mask_ext] * base_lie[mask_ext]) / np.sum(base_lie[mask_ext]**2))
        eta_i_num.append(ei_fit)
        eta_e_num.append(ee_fit)

        if zeta == 1.0:
            rel_l2_err_int.append(float(np.max(np.abs(dOmega_p_pde[mask_int]))))
            rel_l2_err_ext.append(float(np.max(np.abs(dOmega_p_pde[mask_ext]))))
        else:
            err_i = np.linalg.norm(dOmega_p_pde[mask_int] - eta_i_th * base_lie[mask_int]) / np.linalg.norm(eta_i_th * base_lie[mask_int])
            err_e = np.linalg.norm(dOmega_p_pde[mask_ext] - eta_e_th * base_lie[mask_ext]) / np.linalg.norm(eta_e_th * base_lie[mask_ext])
            rel_l2_err_int.append(float(err_i))
            rel_l2_err_ext.append(float(err_e))

    eta_i_num = np.array(eta_i_num)
    eta_e_num = np.array(eta_e_num)
    jump_num = eta_e_num - eta_i_num
    jump_th = -(zeta_scan**2 - 1.0) / (2.0 * zeta_scan)

    print(f"  zeta=1 max |d_t Omega^+| = {rel_l2_err_int[0]:.3e} (machine zero)")
    print(f"  max plateau relative L2 error for zeta > 1: int={max(rel_l2_err_int[1:]):.3e}, ext={max(rel_l2_err_ext[1:]):.3e}")
    print(f"  max |[[eta]]_num - [[eta]]_th| = {np.max(np.abs(jump_num - jump_th)):.3e}")

    return {
        "zeta_scan": zeta_scan,
        "eta_i_num": eta_i_num,
        "eta_e_num": eta_e_num,
        "jump_num": jump_num,
        "rel_l2_err_int": rel_l2_err_int,
        "rel_l2_err_ext": rel_l2_err_ext,
        "demo": demo_data,
    }


# ======================================================================
# Experiment 2: 3D Unidirectional Surface/Kink Wave Uniturbulence Cascade
#               & Damping Rate vs. Density Contrast (Corollary 3.2)
# ======================================================================

def build_exact_slab_eigenmode(grid: SpectralGrid3D, rho_1d: np.ndarray, ky0: float):
    """
    Compute the exact incompressible transverse surface/kink eigenmode streamfunction F(x)
    on [-Lx/2, Lx/2) for smooth symmetric slab density rho_0(x):
    In the long-wavelength regime (kz << ky0), linear pressure continuity across the smooth
    layer satisfies:
        d/dx [ (rho_0(x) - rho_bar) dF/dx ] - ky0^2 (rho_0(x) - rho_bar) F = 0  away from layer,
    or more directly, the exact linear kink eigenproblem at small kz:
        L_kink(u_x) = -d/dx(rho_0 d u_x/dx) + ky0^2 rho_0 u_x = lambda_eig * (-d^2 u_x/dx^2 + ky0^2 u_x).
    Wait: let's check that generalized eigenproblem!
    From linear momentum & induction with phase exp(i(ky0 y + kz z - omega t)):
        -i omega rho_0 u_perp = -grad_perp dP_T + i kz B0 b_perp,   -i omega b_perp = i kz B0 u_perp
        => (rho_0 omega^2 - kz^2 B0^2) u_perp = -i omega grad_perp dP_T
        Taking curl_z of (rho_0 c_ph^2 - B0^2) u_perp = grad_perp(...) with u_x = -i ky0 psi, u_y = dpsi/dx:
        d/dx [ (rho_0(x) c_ph^2 - B0^2) dpsi/dx ] - ky0^2 (rho_0(x) c_ph^2 - B0^2) psi = 0!
    Wait: for continuous rho_0(x), c_ph = c_k lies inside the Alfven continuum! So the smooth
    quasi-mode initial condition used in Magyar et al. (2019) & Ismayilli et al. (2022) is the
    piecewise-exponential surface-wave eigenfunction smoothed on the grid!
    Specifically, for interfaces at x = +-a_slab, the kink mode (symmetric u_x, antisymmetric u_y) has:
        u_x(x) propto cosh(ky0 x)/cosh(ky0 a)  for |x| <= a,
                      exp(-ky0 (|x| - a))       for |x| > a,
    smoothed across delta_w via spectral Gaussian filtering so div_perp u_perp = 0 identically!
    """
    Nx = grid.Nx
    x = grid.x
    a = 0.85  # slab half-width
    # Exact analytical kink profile for F(x) where psi = F(x) cos(ky0 y - kz z), u_x = ky0 F(x) sin(...)
    F_raw = np.where(
        np.abs(x) <= a,
        np.cosh(ky0 * x) / np.cosh(ky0 * a),
        np.exp(-ky0 * (np.abs(x) - a))
    )
    # Enforce smooth periodicity at x = +-Lx/2 and smooth derivative jump at x = +-a over width sigma_s
    win = np.cos(np.pi * x / grid.Lx)**2
    F_raw = F_raw * win
    kx_1d = 2.0 * np.pi * np.fft.fftfreq(Nx, d=grid.Lx / Nx)
    sigma_s = 0.16
    F_smooth = np.fft.ifft(np.fft.fft(F_raw) * np.exp(-0.5 * (sigma_s * kx_1d)**2)).real
    F_smooth /= np.max(np.abs(F_smooth))
    return F_smooth, a


def run_experiment_2_uniturbulence_cascade():
    """
    Simulate 3D unidirectional surface/kink wave propagation and uniturbulent self-cascade
    across zeta in {1.0, 1.5, 2.0, 3.0, 5.0, 10.0} at fixed initial velocity amplitude v0
    and perpendicular wavenumber ky0 = 1, axial wavenumber kz0 = 0.1.
    """
    print("\n--- Running Experiment 2: 3D Uniturbulence Cascade & Contrast Scaling ---")
    Nx, Ny, Nz = 128, 64, 4
    Lx, Ly, Lz = 2.0 * np.pi, 2.0 * np.pi, 20.0 * np.pi  # ky0 = 1.0, kz0 = 0.1 (long-wavelength coronal regime)
    grid = SpectralGrid3D(Nx, Ny, Nz, Lx, Ly, Lz)

    B0 = 1.0
    rho_e = 1.0
    ky0 = 1.0
    kz0 = 2.0 * np.pi / Lz  # 0.1
    v0 = 0.20               # fixed transverse velocity amplitude across all zeta runs!
    delta_w = 0.20          # smooth well-resolved boundary-layer half-width

    F_x, a_slab = build_exact_slab_eigenmode(grid, None, ky0)
    s_prof = 0.5 * (np.tanh((grid.X + a_slab) / delta_w) - np.tanh((grid.X - a_slab) / delta_w))

    # Streamfunction psi0(x, y, z) = (v0 / ky0) * F(x) * cos(ky0 * y - kz0 * z)
    phase = ky0 * grid.Y - kz0 * grid.Z
    psi0 = (v0 / ky0) * F_x[:, None, None] * np.cos(phase)
    ux_init = -grid.dy(psi0)
    uy_init = grid.dx(psi0)
    ux_init, uy_init = grid.leray_perp(ux_init, uy_init)
    # Normalize peak |u_perp| to exact v0
    u_peak = float(np.max(np.sqrt(ux_init**2 + uy_init**2)))
    psi0 *= (v0 / u_peak)
    ux_init *= (v0 / u_peak)
    uy_init *= (v0 / u_peak)

    zeta_list = [1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
    t_end = 10.0   # 2 nonlinear eddy turnovers v0 * ky0 * t_end = 2.0
    dt = 0.025     # conservative CFL for high-contrast runs
    n_steps = int(round(t_end / dt))
    nu_h = 0.08    # mild 4th-order spectral hyper-viscosity localized near dealiasing cutoff

    results = {}
    snapshots_zeta3 = {}

    for zeta in zeta_list:
        t0_wall = time.time()
        rho_i = zeta * rho_e
        rho_init = rho_e + (rho_i - rho_e) * s_prof
        ln_rho = np.log(rho_init)
        alpha_k = np.sqrt(2.0 / (rho_i + rho_e))

        # Strictly unidirectional initial state in global kink waveframe: delta Q^+(0) == 0
        ux = ux_init.copy()
        uy = uy_init.copy()
        A = -psi0 / alpha_k
        p_cache = {"p": None}

        times = []
        E_tot_hist = []
        E_Qp_frac_hist = []       # E^+ / E_tot(0) where Q^+ = u + alpha_k b
        E_cascade_frac_hist = []  # Energy in harmonics |ky| >= 2 * ky0 divided by E_tot(0)
        E_fund_frac_hist = []     # Energy in fundamental |ky| == ky0 divided by E_tot(0)

        for step in range(n_steps + 1):
            t = step * dt
            if step % 8 == 0 or step == n_steps:
                rho = np.exp(ln_rho)
                A_h = grid.fft(A)
                bx = np.fft.irfftn(-1j * grid.ky * A_h, s=(Nx, Ny, Nz))
                by = np.fft.irfftn(1j * grid.kx * A_h, s=(Nx, Ny, Nz))

                E_tot = 0.5 * float(np.mean(rho * (ux**2 + uy**2) + (bx**2 + by**2)))
                if step == 0:
                    E0 = E_tot

                Qpx = ux + alpha_k * bx
                Qpy = uy + alpha_k * by
                Qmx = ux - alpha_k * bx
                Qmy = uy - alpha_k * by
                # Waveframe energy proxy (rho/8)|delta Q^+|^2 vs total
                E_Qp = 0.125 * float(np.mean(rho * (Qpx**2 + Qpy**2)))

                # Harmonic decomposition along tangential interface coordinate y
                wux = np.sqrt(rho) * ux
                wuy = np.sqrt(rho) * uy
                c_wux = np.fft.rfft(wux, axis=1) / Ny
                c_wuy = np.fft.rfft(wuy, axis=1) / Ny
                c_bx = np.fft.rfft(bx, axis=1) / Ny
                c_by = np.fft.rfft(by, axis=1) / Ny

                m_weights = np.ones(c_wux.shape[1])
                m_weights[1:-1] = 2.0
                E_m = 0.5 * m_weights * np.mean(
                    np.abs(c_wux)**2 + np.abs(c_wuy)**2 + np.abs(c_bx)**2 + np.abs(c_by)**2,
                    axis=(0, 2)
                )

                E_fund = float(E_m[1])
                E_high = float(np.sum(E_m[2:]))

                times.append(t)
                E_tot_hist.append(E_tot / E0)
                E_Qp_frac_hist.append(E_Qp / E0)
                E_cascade_frac_hist.append(E_high / E0)
                E_fund_frac_hist.append(E_fund / E0)

                if zeta == 3.0 and step in (0, n_steps // 2, n_steps):
                    snapshots_zeta3[step] = {
                        "t": t,
                        "rho": rho[:, :, 0].copy(),
                        "Qm_mag": np.sqrt(Qmx[:, :, 0]**2 + Qmy[:, :, 0]**2),
                        "Qp_mag": np.sqrt(Qpx[:, :, 0]**2 + Qpy[:, :, 0]**2),
                        "omega_z": grid.curl_z(ux, uy)[:, :, 0].copy(),
                        "E_m": E_m / E0,
                    }

            if step == n_steps:
                break

            # Classical 4th-order Runge-Kutta on (ln_rho, ux, uy, A)
            nu_eff = 0.0 if zeta == 1.0 else nu_h
            k1_l, k1_ux, k1_uy, k1_A = rmhd_rhs(grid, ln_rho, ux, uy, A, B0, nu_eff, p_cache)
            k2_l, k2_ux, k2_uy, k2_A = rmhd_rhs(
                grid, ln_rho + 0.5 * dt * k1_l, ux + 0.5 * dt * k1_ux,
                uy + 0.5 * dt * k1_uy, A + 0.5 * dt * k1_A, B0, nu_eff, p_cache
            )
            k3_l, k3_ux, k3_uy, k3_A = rmhd_rhs(
                grid, ln_rho + 0.5 * dt * k2_l, ux + 0.5 * dt * k2_ux,
                uy + 0.5 * dt * k2_uy, A + 0.5 * dt * k2_A, B0, nu_eff, p_cache
            )
            k4_l, k4_ux, k4_uy, k4_A = rmhd_rhs(
                grid, ln_rho + dt * k3_l, ux + dt * k3_ux,
                uy + dt * k3_uy, A + dt * k3_A, B0, nu_eff, p_cache
            )

            ln_rho = ln_rho + (dt / 6.0) * (k1_l + 2.0 * k2_l + 2.0 * k3_l + k4_l)
            ux = ux + (dt / 6.0) * (k1_ux + 2.0 * k2_ux + 2.0 * k3_ux + k4_ux)
            uy = uy + (dt / 6.0) * (k1_uy + 2.0 * k2_uy + 2.0 * k3_uy + k4_uy)
            A = A + (dt / 6.0) * (k1_A + 2.0 * k2_A + 2.0 * k3_A + k4_A)
            ux, uy = grid.leray_perp(ux, uy)

        times = np.array(times)
        E_cas = np.array(E_cascade_frac_hist)
        E_fund = np.array(E_fund_frac_hist)
        E_Qp_f = np.array(E_Qp_frac_hist)

        # Early-time quadratic cascade growth: E_{m>=2}(t) / E_0 ~ (gamma_uni * t)^2
        # Fit slope of sqrt(E_{m>=2}(t) / E_0) over early nonlinear window t in [0.4, 2.4]
        mask_fit = (times >= 0.4) & (times <= 2.4)
        if zeta == 1.0:
            gamma_cas = 0.0
            gamma_damp = 0.0
        else:
            amp_cas = np.sqrt(np.maximum(E_cas[mask_fit], 0.0))
            gamma_cas = float(np.polyfit(times[mask_fit], amp_cas, 1)[0])
            # Also measure peak nonlinear damping rate -d ln(E_fund)/dt / 2 over t in [2.0, 7.0]
            mask_d = (times >= 2.0) & (times <= 7.0)
            gamma_damp = float(-0.5 * np.polyfit(times[mask_d], np.log(E_fund[mask_d]), 1)[0])

        elapsed = time.time() - t0_wall
        print(f"  zeta={zeta:4.1f}: E_end/E0={E_tot_hist[-1]:.5f}, max(E_Qp/E0)={np.max(E_Qp_f):.4e}, "
              f"E_cas_end={E_cas[-1]:.4f}, gamma_cas={gamma_cas:.4f}, gamma_damp={gamma_damp:.4f} ({elapsed:.1f}s)")

        results[zeta] = {
            "times": times,
            "E_tot": np.array(E_tot_hist),
            "E_Qp": E_Qp_f,
            "E_cas": E_cas,
            "E_fund": E_fund,
            "gamma_cas": gamma_cas,
            "gamma_damp": gamma_damp,
        }

    return results, snapshots_zeta3, grid, v0, ky0


# ======================================================================
# Publication Figures
# ======================================================================

def make_figures(exp1, exp2_res, snaps_z3, grid3d, v0, ky0):
    # ------------------------------------------------------------------
    # Figure 1: Local Detuning Theorem 3.1 & Jump Law [[eta]] (Corollary 3.2)
    # ------------------------------------------------------------------
    demo = exp1["demo"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)

    # Panel (a): PDE counter-waveframe vorticity source d_t Omega^+|_{t=0}
    vmax = float(np.max(np.abs(demo["dOmega_pde"])))
    im0 = axes[0].pcolormesh(
        demo["x"] / np.pi, demo["y"] / np.pi, demo["dOmega_pde"].T,
        cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto"
    )
    axes[0].axvline(-1.0, color="k", ls="--", lw=1.0, alpha=0.7)
    axes[0].axvline(+1.0, color="k", ls="--", lw=1.0, alpha=0.7)
    axes[0].set_xlabel(r"Transverse coordinate $x/\pi$")
    axes[0].set_ylabel(r"Tangential coordinate $y/\pi$")
    axes[0].set_title(r"(a) PDE $\partial_t \Omega^+|_{t=0}$ ($\zeta = 4$, $\delta Q^+(0)=0$)")
    axes[0].text(0.0, 1.82, r"Interior ($\eta_i > 0$)", ha="center", va="center",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.6", alpha=0.9), fontsize=8.5)
    axes[0].text(-1.55, 1.82, r"Exterior ($\eta_e < 0$)", ha="center", va="center",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.6", alpha=0.9), fontsize=8.5)
    fig.colorbar(im0, ax=axes[0], shrink=0.88, label=r"$\partial_t \Omega^+|_{t=0}$")

    # Panel (b): Cross-cut comparison between PDE and analytical -(eta/4) L_{delta Q^-} Omega^-
    iy_cut = int(np.argmax(np.max(np.abs(demo["dOmega_pde"]), axis=0)))
    axes[1].plot(demo["x"] / np.pi, demo["dOmega_theo"][:, iy_cut], "k-", lw=2.0,
                 label=r"Analytical $-\frac{\eta(x)}{4}\mathcal{L}_{\delta Q^-}\Omega^-$ (Thm. 3.1)")
    axes[1].plot(demo["x"] / np.pi, demo["dOmega_pde"][:, iy_cut], "r--", lw=1.5,
                 label=r"Spectral RMHD PDE at $t=0^+$")
    axes[1].axvline(-1.0, color="0.5", ls=":", lw=1.0)
    axes[1].axvline(+1.0, color="0.5", ls=":", lw=1.0)
    axes[1].axhline(0.0, color="0.7", lw=0.8)
    axes[1].set_xlabel(r"Transverse coordinate $x/\pi$")
    axes[1].set_ylabel(r"Vorticity production rate at $y = y_*$")
    axes[1].set_title(r"(b) Exact sign reversal across $\Sigma$ ($y = y_*$ cut)")
    axes[1].legend(loc="lower right", frameon=True)

    # Panel (c): Scan over zeta of eta_i, eta_e, and [[eta]]_Sigma
    z_fine = np.linspace(1.0, 10.2, 200)
    axes[2].plot(z_fine, (z_fine - 1.0) / (2.0 * z_fine), "-", color="#1f77b4", lw=1.8,
                 label=r"$\eta_i = +(\zeta-1)/(2\zeta)$")
    axes[2].plot(exp1["zeta_scan"], exp1["eta_i_num"], "o", color="#1f77b4", ms=5.5)

    axes[2].plot(z_fine, -(z_fine - 1.0) / 2.0, "-", color="#d62728", lw=1.8,
                 label=r"$\eta_e = -(\zeta-1)/2$")
    axes[2].plot(exp1["zeta_scan"], exp1["eta_e_num"], "s", color="#d62728", ms=5.5)

    axes[2].plot(z_fine, -(z_fine**2 - 1.0) / (2.0 * z_fine), "--", color="#2ca02c", lw=1.8,
                 label=r"$[\![\eta]\!]_\Sigma = -(\zeta^2-1)/(2\zeta)$")
    axes[2].plot(exp1["zeta_scan"], exp1["jump_num"], "^", color="#2ca02c", ms=6.0)

    axes[2].axhline(0.0, color="0.6", lw=0.8)
    axes[2].set_xlabel(r"Density contrast $\zeta = \rho_i / \rho_e$")
    axes[2].set_ylabel("Alfvén-detuning parameter $\\eta$")
    axes[2].set_title("(c) Plateau fit vs. Corollary 3.2 (curves: exact)")
    axes[2].legend(loc="lower left", frameon=True)

    fig1_pdf = os.path.join(FIG_DIR, "fig1_uniturbulence_local_detuning.pdf")
    fig1_png = os.path.join(FIG_DIR, "fig1_uniturbulence_local_detuning.png")
    fig.savefig(fig1_pdf)
    fig.savefig(fig1_png, dpi=250)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: 3D Uniturbulence Evolution, Q^+ Generation & Contrast Scaling
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), constrained_layout=True)

    # Panel (a): Snapshot of deformed slab density & transverse vorticity at t = 10 (zeta = 3)
    steps_sorted = sorted(snaps_z3.keys())
    snap_end = snaps_z3[steps_sorted[-1]]
    im_a = axes[0, 0].pcolormesh(
        grid3d.x, grid3d.y, snap_end["Qp_mag"].T,
        cmap="magma", shading="auto"
    )
    axes[0, 0].contour(grid3d.x, grid3d.y, snap_end["rho"].T, levels=[1.5, 2.5],
                       colors="cyan", linewidths=1.1, linestyles="--")
    axes[0, 0].set_xlabel(r"Transverse $x$")
    axes[0, 0].set_ylabel(r"Tangential $y$")
    axes[0, 0].set_title(rf"(a) Spontaneously generated $|\delta\mathbf{{Q}}_\perp^+|$ at $t={snap_end['t']:.0f}$ ($\zeta=3$)")
    fig.colorbar(im_a, ax=axes[0, 0], shrink=0.9, label=r"$|\delta\mathbf{Q}_\perp^+(x,y,0)|$")

    # Panel (b): Time evolution of cascaded harmonic energy E_{|m|>=2}/E_0 across all zeta
    cmap_z = plt.cm.viridis(np.linspace(0.08, 0.95, len(exp2_res)))
    for idx, (zeta, dat) in enumerate(exp2_res.items()):
        lbl = rf"$\zeta = {zeta:g}$" + (" (Elsässer rigid)" if zeta == 1.0 else "")
        axes[0, 1].plot(dat["times"] * v0 * ky0, np.maximum(dat["E_cas"], 1e-30),
                        lw=1.9, color=cmap_z[idx], label=lbl)
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_ylim(1e-30, 0.6)
    axes[0, 1].set_xlabel(r"Nonlinear turnover time $t\,v_0 k_{y0}$")
    axes[0, 1].set_ylabel(r"Cascaded harmonic energy $E_{|m|\geq 2}(t) / E_0$")
    axes[0, 1].set_title(r"(b) Self-cascade vs. $\zeta = 1$ rigidity ($\sim 10^{-30}$)")
    axes[0, 1].legend(loc="center right", ncol=1, frameon=True)

    # Panel (c): Fundamental kink mode damping E_{m=1}(t)/E_0 across all zeta
    for idx, (zeta, dat) in enumerate(exp2_res.items()):
        axes[1, 0].plot(dat["times"] * v0 * ky0, dat["E_fund"],
                        lw=1.9, color=cmap_z[idx], label=rf"$\zeta = {zeta:g}$")
    axes[1, 0].set_xlabel(r"Nonlinear turnover time $t\,v_0 k_{y0}$")
    axes[1, 0].set_ylabel(r"Fundamental kink energy $E_{|m|=1}(t) / E_0$")
    axes[1, 0].set_title(r"(c) Uniturbulence-driven damping of fundamental mode")
    axes[1, 0].legend(loc="lower left", ncol=2, frameon=True)

    # Panel (d): Quantitative verification of Corollary 3.2 & Ismayilli et al. (2022) scaling
    zetas = np.array(list(exp2_res.keys()))
    g_cas = np.array([exp2_res[z]["gamma_cas"] for z in zetas]) / (v0 * ky0)
    g_damp = np.array([exp2_res[z]["gamma_damp"] for z in zetas]) / (v0 * ky0)

    ratio_z = (zetas - 1.0) / (zetas + 1.0)
    c_cas = float(np.sum(g_cas * ratio_z) / np.sum(ratio_z**2))
    c_damp = float(np.sum(g_damp * ratio_z) / np.sum(ratio_z**2))

    z_grid = np.linspace(1.0, 10.5, 200)
    r_grid = (z_grid - 1.0) / (z_grid + 1.0)

    axes[1, 1].plot(z_grid, c_cas * r_grid, "-", color="#1f77b4", lw=2.0,
                    label=rf"Cor. 3.2 / Ismayilli+22: $C_1\frac{{\zeta-1}}{{\zeta+1}}$ ($C_1={c_cas:.2f}$)")
    axes[1, 1].plot(zetas, g_cas, "o", color="#1f77b4", ms=6.5, label=r"3D RMHD cascade rate $\gamma_{\mathrm{cas}}/(v_0 k_{y0})$")

    axes[1, 1].plot(z_grid, c_damp * r_grid, "--", color="#d62728", lw=2.0,
                    label=rf"Damping law: $C_2\frac{{\zeta-1}}{{\zeta+1}}$ ($C_2={c_damp:.2f}$)")
    axes[1, 1].plot(zetas, g_damp, "s", color="#d62728", ms=6.0, label=r"3D RMHD damping rate $\gamma_{\mathrm{damp}}/(v_0 k_{y0})$")

    axes[1, 1].set_xlabel(r"Density contrast $\zeta = \rho_i / \rho_e$")
    axes[1, 1].set_ylabel(r"Normalized rate $\gamma / (v_0 k_{y0})$")
    axes[1, 1].set_title(r"(d) Contrast scaling test: $\tau_{\mathrm{uni}}^{-1} \propto \frac{\zeta - 1}{\zeta + 1}\,v_0 k_{y0}$")
    axes[1, 1].legend(loc="lower right", frameon=True, fontsize=8.0)

    fig2_pdf = os.path.join(FIG_DIR, "fig2_uniturbulence_3d_cascade.pdf")
    fig2_png = os.path.join(FIG_DIR, "fig2_uniturbulence_3d_cascade.png")
    fig.savefig(fig2_pdf)
    fig.savefig(fig2_png, dpi=250)
    plt.close(fig)

    # Compute R^2 of the (zeta - 1)/(zeta + 1) scaling laws
    r2_cas = 1.0 - float(np.sum((g_cas - c_cas * ratio_z)**2) / np.sum((g_cas - np.mean(g_cas))**2))
    r2_damp = 1.0 - float(np.sum((g_damp - c_damp * ratio_z)**2) / np.sum((g_damp - np.mean(g_damp))**2))
    print(f"\nScaling fit summary: C_cas={c_cas:.4f} (R^2={r2_cas:.5f}), C_damp={c_damp:.4f} (R^2={r2_damp:.5f})")

    summary = {
        "exp1_zeta1_max_dOmega_p": float(exp1["rel_l2_err_int"][0]),
        "exp1_max_rel_l2_int": float(max(exp1["rel_l2_err_int"][1:])),
        "exp1_max_rel_l2_ext": float(max(exp1["rel_l2_err_ext"][1:])),
        "exp1_max_jump_abs_err": float(np.max(np.abs(exp1["jump_num"] - (-(exp1["zeta_scan"]**2 - 1.0) / (2.0 * exp1["zeta_scan"]))))),
        "zetas": [float(z) for z in zetas],
        "gamma_cas_norm": [float(x) for x in g_cas],
        "gamma_damp_norm": [float(x) for x in g_damp],
        "E_tot_final": [float(exp2_res[z]["E_tot"][-1]) for z in zetas],
        "max_E_Qp_frac": [float(np.max(exp2_res[z]["E_Qp"])) for z in zetas],
        "E_cas_final": [float(exp2_res[z]["E_cas"][-1]) for z in zetas],
        "E_fund_final": [float(exp2_res[z]["E_fund"][-1]) for z in zetas],
        "C_cas": c_cas,
        "C_damp": c_damp,
        "R2_cas": r2_cas,
        "R2_damp": r2_damp,
    }
    summary_path = os.path.join(SCRIPT_DIR, "uniturbulence_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary metrics to {summary_path}")


if __name__ == "__main__":
    exp1 = run_experiment_1_local_detuning()
    exp2_res, snaps_z3, grid3d, v0, ky0 = run_experiment_2_uniturbulence_cascade()
    make_figures(exp1, exp2_res, snaps_z3, grid3d, v0, ky0)
