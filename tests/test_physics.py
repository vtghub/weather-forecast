import numpy as np
import pytest

from weather_forecast.physics import (
    GridSpec,
    advect,
    laplacian,
    pde_residual,
    step_advection_diffusion,
)


def gaussian_blob(grid: GridSpec, cy: float, cx: float, sigma: float) -> np.ndarray:
    y, x = grid.coords()
    yy, xx = np.meshgrid(y, x, indexing="ij")
    return np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2))


def blob_center(field: np.ndarray, grid: GridSpec) -> tuple[float, float]:
    y, x = grid.coords()
    yy, xx = np.meshgrid(y, x, indexing="ij")
    w = field / field.sum()
    return float((yy * w).sum()), float((xx * w).sum())


def test_laplacian_of_constant_is_zero():
    f = np.full((8, 8), 3.7)
    np.testing.assert_allclose(laplacian(f, dx=0.5), 0.0, atol=1e-12)


def test_laplacian_of_sinusoid():
    # lap(sin(kx)) = -k^2 sin(kx); discrete version approaches this for small k*dx
    grid = GridSpec(nx=64, ny=8, dx=1.0)
    y, x = grid.coords()
    k = 2 * np.pi / (grid.nx * grid.dx)
    f = np.sin(k * x)[None, :].repeat(grid.ny, axis=0)
    expected = -(k**2) * f
    np.testing.assert_allclose(laplacian(f, grid.dx), expected, atol=1e-4)


def test_advection_translates_blob_at_prescribed_speed():
    grid = GridSpec(nx=64, ny=64, dx=1.0)
    blob = gaussian_blob(grid, cy=32.0, cx=16.0, sigma=4.0)
    u = np.full(grid.shape, 0.5)
    v = np.zeros(grid.shape)
    t_total, dt = 20.0, 1.0
    field = blob
    for _ in range(int(t_total / dt)):
        field = step_advection_diffusion(field, u, v, kappa=0.0, dx=grid.dx, dt=dt)
    cy0, cx0 = blob_center(blob, grid)
    cy1, cx1 = blob_center(field, grid)
    assert abs(cy1 - cy0) < 0.3                      # no drift in y
    assert abs((cx1 - cx0) - 0.5 * t_total) < 0.6    # moved ~u*t in x
    assert field.min() > -1e-9                       # upwind scheme stays monotone


def test_diffusion_grows_variance_linearly():
    # For 2D diffusion, a Gaussian's sigma^2 grows by 2*kappa*t in each axis.
    grid = GridSpec(nx=64, ny=64, dx=1.0)
    sigma0 = 3.0
    blob = gaussian_blob(grid, 32.0, 32.0, sigma0)
    kappa, t_total, dt = 0.5, 12.0, 0.5
    field = blob
    for _ in range(int(t_total / dt)):
        field = step_advection_diffusion(field, np.zeros(grid.shape), np.zeros(grid.shape),
                                         kappa=kappa, dx=grid.dx, dt=dt)
    y, x = grid.coords()
    yy, xx = np.meshgrid(y, x, indexing="ij")
    w = field / field.sum()
    var_x = float(((xx - 32.0) ** 2 * w).sum())
    expected = sigma0**2 + 2 * kappa * t_total
    assert abs(var_x - expected) / expected < 0.05


def test_mass_conservation_uniform_wind():
    # Periodic diffusion and uniform-wind upwind advection conserve the domain
    # mean exactly (every one-sided difference telescopes over the ring).
    grid = GridSpec(nx=32, ny=32, dx=1.0)
    rng = np.random.default_rng(0)
    field = rng.normal(0, 1, grid.shape)
    u = np.full(grid.shape, 0.4)
    v = np.full(grid.shape, -0.25)
    stepped = step_advection_diffusion(field, u, v, kappa=0.1, dx=grid.dx, dt=2.0)
    assert abs(stepped.mean() - field.mean()) < 1e-12


def test_pde_residual_near_zero_on_generated_trajectory():
    grid = GridSpec(nx=32, ny=32, dx=1.0)
    rng = np.random.default_rng(2)
    u = np.full(grid.shape, 0.2)
    v = np.full(grid.shape, -0.1)
    kappa, dt = 0.05, 0.25  # small dt -> single substep -> exact discrete match
    fields = [rng.normal(0, 1, grid.shape)]
    for _ in range(10):
        fields.append(step_advection_diffusion(fields[-1], u, v, kappa, grid.dx, dt))
    seq = np.stack(fields)
    res = pde_residual(seq, u, v, kappa, grid.dx, dt)
    assert np.abs(res).max() < 1e-10

    # a shuffled (unphysical) sequence has a much larger residual
    shuffled = seq[rng.permutation(len(seq))]
    res_bad = pde_residual(shuffled, u, v, kappa, grid.dx, dt)
    assert np.abs(res_bad).mean() > 100 * np.abs(res).mean() + 1e-6


def test_advect_upwind_direction():
    # for u>0 the scheme must use the backward difference
    f = np.zeros((4, 8))
    f[:, 3] = 1.0
    u = np.full(f.shape, 1.0)
    v = np.zeros(f.shape)
    term = advect(f, u, v, dx=1.0)
    # at the blob cell: (f[3]-f[2])/dx = 1; downstream cell 4: (f[4]-f[3])/dx = -1
    assert term[0, 3] == pytest.approx(1.0)
    assert term[0, 4] == pytest.approx(-1.0)
    assert term[0, 2] == pytest.approx(0.0)
