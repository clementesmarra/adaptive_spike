# Adaptive Spike

**Photon amplification from stimulated axion decay in dark matter spikes**

This repository provides a numerical implementation of photon amplification by stimulated axion decay, including the backreaction of photon production on the axion dark matter density. The physical framework is developed in the accompanying manuscript, *Photon amplification from stimulated axion decay in dark matter spikes*, by Clemente Smarra, Philip Sørensen, and Elisa Todarello.

The code supplied here focuses on **coupled axion-density and photon evolution along grazing rays through a dark matter spike**, with a worked single-parameter-point example for **Sagittarius A\*** (Sgr A\*). It is not a complete implementation of every calculation or figure in the manuscript.

## Repository contents

| File | Purpose |
| --- | --- |
| `affine_ray_hybrid_solver.py` | Core solver for time-dependent photon transport, axion depletion, and a verified transition to a quasistatic approximation. Also includes consistency checks. |
| `single_point_SgrA.ipynb` | Example Jupyter notebook: sets Sgr A\* benchmark parameters, runs one axion mass/coupling point, plots photon occupations and density depletion, and optionally saves results. |
| `README.md` | Project documentation. |


## Physical model

Stimulated axion decay, \(a \rightarrow \gamma\gamma\), can amplify photons traveling through a sufficiently dense axion population. As photons accumulate, they enhance subsequent decays. In a dark matter spike, this amplification competes with depletion of the axion population that drives it.

The implementation follows the simplified kinetic/backreaction framework discussed in **Section 6** of the manuscript. It evolves:

- A normalized axion density profile, `n(x, t)`.
- The **generated (excess)** photon occupations, `f_out(x, t)` and `f_in(x, t)`, for outgoing and incoming rays. The prescribed background photon occupation `f0` is treated separately.

The radial coordinate is dimensionless, \(x=r/R_t\), with \(R_t=4GM_{\rm BH}/c^2\) in the notebook's benchmark setup. Time is also dimensionless: \(t_{\rm physical}=t\,R_t/c\).

Along a photon ray, the implemented amplification equation is

$$
\frac{d f_\sigma}{ds}=\Gamma(x(s),t(s))\,[1+2f_0+f_\sigma],
\qquad
\Gamma(x,t)=G_{\rm Enh0}\,n(x,t)\sqrt{x},
$$

where `GEnh0_adim` is the dimensionless gain coefficient calculated in the notebook. The corresponding density depletion is

$$
\frac{\partial n}{\partial t}=-\frac{R_t}{c}\,\Gamma_a\,n\left[
1+2f_0+\frac{f_{\rm out}}{2\pi x^2}
+\frac{4\pi-1/x^2}{2\pi}\,f_{\rm in}
\right].
$$

To represent a grazing trajectory, the solver unfolds the incoming and outgoing portions of the ray onto a single path coordinate, meeting at the inner boundary \(x=1\). It imposes zero **generated** incoming photons at the outer boundary.

### Numerical approach

1. **Dynamic phase:** a well-balanced upwind discretization of the affine-ray equation, integrated together with the density using an adaptive Bogacki–Shampine RK3(2) method.
2. **Stable variables:** logarithmic density and photon-amplification variables are used to improve numerical robustness and preserve nonnegative densities.
3. **Late-time phase:** the solver switches to frozen-density backward affine integrals only after the dynamic photon solution agrees with the quasistatic solution and the density varies slowly over the photon travel-memory time. It can return to the dynamic phase if the slow-evolution condition ceases to hold.

The default notebook starts with zero *generated* photons (`initial_photons="zero"`). The solver also supports initialization from a frozen-density quasistatic photon profile.

**Scope and assumptions:** this is a toy model for selected radial/grazing photon trajectories. It does not implement a full general-relativistic radiative-transfer calculation. The manuscript discusses gravitational detuning approximately and subsequently neglects it in its backreaction analysis. Predictions also depend on the assumed spike profile, photon background, and other approximations described in the paper.

## Installation

You need Python 3 and the following packages: **NumPy**, **Numba**, **Matplotlib**, **Astropy**, and **JupyterLab**.

```bash
git clone https://github.com/clementesmarra/adaptive_spike.git
cd adaptive_spike

python -m venv .venv
source .venv/bin/activate  # macOS / Linux
# On Windows PowerShell, use: .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install numpy numba matplotlib astropy jupyterlab
```

Keep the notebook and `affine_ray_hybrid_solver.py` in the same directory. 

## Run a single Sgr A\* simulation

Start the notebook:

```bash
jupyter lab single_point_SgrA.ipynb
```

Then run its cells from top to bottom. In the **Parameters** cell, the main user-configurable values are:

| Parameter | Meaning |
| --- | --- |
| `g_agamma` | Axion–photon coupling in GeV\(^{-1}\). |
| `m_a` | Axion mass in eV. |
| `rho0`, `gamma0`, `MBH_msun`, `Rsp_pc` | Benchmark spike/black-hole parameters. |
| `f0` | Background photon occupation. |
| `rmax`, `dx` | Maximum dimensionless radius and radial grid spacing. |
| `x_probe` | Radius where the photon history is plotted. |
| `t_final` | Final dimensionless time; `None` uses the notebook's Hubble-time estimate. |
| `n_output` | Number of saved output times. |

The notebook calculates the initial power-law cusp, physical-to-dimensionless conversion factors, and gain/decay coefficients. It then calls `evolve_coupled_affine_hybrid(...)` and produces:

- Outgoing and incoming generated-photon occupations at `x_probe` versus time.
- Radial axion-density profiles at selected times.
- The surviving density fraction, `n(x,t) / n(x,0)`.

**Runtime/memory:** the supplied defaults use approximately **19,901 radial grid points** and **1,000 output times**. The three returned history arrays alone require roughly **456 MiB** of memory, excluding solver work arrays and notebook overhead. A full Hubble-time calculation may be computationally expensive. For exploratory runs, choose a smaller `rmax`, larger `dx`, shorter `t_final`, and/or fewer `n_output` values; keep `x_probe` inside the new grid. Such runs are for testing, not necessarily for scientific comparison with the benchmark.

### Saving results

In the notebook's last code cell, set `save_results = True` to create a timestamped compressed `.npz` file under `local_output_SgrA/`.

The saved file includes the grid and output times, the initial density and full density history, **photon histories at the selected probe radius**, physical parameters, and selected solver diagnostics. Full spatial photon histories (`fg_out_history` and `fg_in_history`) remain available in notebook memory but are **not** included in that `.npz` file.

## Solver API and validation

The main Python entry point is:

```python
n_history, f_out_history, f_in_history, diagnostics = (
    solver.evolve_coupled_affine_hybrid(
        n_initial=n_initial,
        x_p=x_p,
        output_times=output_times,
        Rt=Rt,
        clight=clight,
        G_a=G_a,
        f0=f0,
        GEnh0_adim=GEnh0_adim,
    )
)
```

Here `solver` denotes `import affine_ray_hybrid_solver as solver`. The histories each have shape `(len(x_p), len(output_times))`. The radial grid must be **uniform**, strictly increasing, and start at `x_p[0] = 1`; `output_times` must be strictly increasing and begin at zero. The initial density must be finite and nonnegative.

Additional functions include `evolve_full_affine_dynamic(...)` (dynamic-only reference), `solve_quasistatic_affine_rays(...)` (frozen-density photon solution), and `na0_cusp_norm(...)` (initial normalized cusp profile). Note that the current `na0_cusp_norm` implementation accepts `Rsp` for compatibility but **does not use it to truncate the profile**.

To run the bundled numerical consistency checks:

```bash
python -c "import affine_ray_hybrid_solver as s; assert s.run_consistency_checks()['passed']"
```

These checks cover the frozen-density integral, dynamic/quasistatic agreement, density-only evolution, strong backreaction behavior, handling of the timestep floor, and switching to the late phase. The code raises `UnresolvedDynamicsError` rather than silently accepting a time step that fails its configured accuracy requirements; `ComputationalBudgetExceededError` indicates that the configured dynamic-step budget was reached.

## Reference
 C . Smarra, P. Sørensen, and E. Todarello, **“Photon amplification from stimulated axion decay in dark matter spikes”** (accompanying manuscript).

The most directly relevant sections are **Section 4** (amplification in dark matter spikes), **Section 5** (gravitational detuning), and **Section 6** (axion-density backreaction and numerical evolution). Consult the manuscript for the assumptions and physical interpretation of the results.
