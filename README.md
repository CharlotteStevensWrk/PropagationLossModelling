![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![CUDA](https://img.shields.io/badge/CUDA-12-76B900?logo=nvidia&logoColor=white) ![CuPy](https://img.shields.io/badge/CuPy-cuFFT-76B900?logo=nvidia&logoColor=white) ![matplotlib](https://img.shields.io/badge/matplotlib-QtAgg-11557c?logo=plotly&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white) ![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat&logo=scipy&logoColor=white) ![xarray](https://img.shields.io/badge/xarray-E37933?style=flat&logo=python&logoColor=white) ![Mermaid](https://img.shields.io/badge/Mermaid-FF3670?style=flat&logo=mermaid&logoColor=white) ![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=flat&logo=pytest&logoColor=white) ![Tests](https://img.shields.io/badge/tests-172_passed-22c55e?logo=pytest&logoColor=white)

# PLM — Propagation Loss Model

Elephant Island Propagation Loss Model — Python
CuPy 3D PE (CUDA) · chaospy PCE · SALib Sobol · GEBCO Bathymetry

![Global Propagation - Sobol](documentation/northstar/global_prop.png)

> **Can we model the sound produced by different sea ice events, calculate the propagation loss for
> those events in different ocean environments, and assess the sensitivity of the received sound
> for different combinations of events and environments?**

---

# Equations

The source is at Elephant Island (61.05°S, 54.75°W). Five ice event types span 2–3000 Hz. Five additive environmental layers isolate each physical mechanism. Twelve months capture seasonal variation. Four uncertain parameters drive polynomial chaos expansion surrogates for Sobol sensitivity analysis. Global bathymetric extrapolation extends detection predictions to basin scale.

## Operational Modes

```
python -m plm --precompute      # GPU phase (requires CUDA)
python -m plm                   # viewer (no GPU required)
```

The solver produces TL(r, θ, z) for every combination of event, month, and layer. All output is written to `data/precomputed/` as compressed numpy archives. The viewer loads these arrays at runtime.

## Five Ice Events

| Event | f₀ (Hz) | SL (dB) | z_src (m) | Bandwidth (Hz) | Max Range (km) |
|---|---|---|---|---|---|
| Iceberg Roll | 2.2 | 158 | 100 | 0.5–10 | 200 |
| Large Calving | 10.0 | 170 | 50 | 1–100 | 200 |
| Pressure Ridge | 100.0 | 155 | 10 | 20–500 | 200 |
| Small Calving | 316.0 | 145 | 30 | 100–1000 | 100 |
| Thermal Crack | 949.0 | 130 | 1 | 300–3000 | 50 |

## Additive Sensitivity Layers

Each layer adds one physical mechanism. The solver runs the same algorithm for every layer; only the input environment changes. ΔTL between consecutive layers isolates each mechanism's spatial contribution.

| Layer | Environment | Null State | What Changes |
|---|---|---|---|
| L0 | Pekeris waveguide | — | Flat 300 m, isovelocity 1450 m/s, perfect boundaries |
| L1 | Realistic SSP | L0 | GLORYS monthly T/S → Mackenzie. Sound channel forms |
| L2 | Realistic bathymetry | L1 | GEBCO 2025. Island shadow zones, shelf breaks |
| L3 | Realistic seabed | L2 | Dutkiewicz diamicton ρ=1800, c=1650, α=0.5 dB/λ |
| L4 | Surface roughness | L3 | ERA5 wind → Eckart. Frequency-dependent scattering loss |

# Mathematics

### Mackenzie (1981) — Sound Speed

$$
c = 1448.96 + 4.591\,T - 0.05304\,T^{2} + 2.374 \times 10^{-4}\,T^{3} + 1.340\,(S - 35) + 1.630 \times 10^{-2}\,D + 1.675 \times 10^{-7}\,D^{2} - 1.025 \times 10^{-2}\,T\,(S - 35) - 7.139 \times 10^{-13}\,T\,D^{3}
$$

where $T$ is temperature (°C), $S$ is salinity (PSU), $D$ is depth (m). Implemented in `physics.py::mackenzie_speed()`.

### Ainslie & McColm (1998) — Absorption

$$
\alpha(f) = 0.106\,\frac{f_{1}\,f^{2}}{f_{1}^{2} + f^{2}}\,\exp\!\left(\frac{\text{pH} - 8}{0.56}\right) + 0.52\left(1 + \frac{T}{43}\right)\frac{S}{35}\,\frac{f_{2}\,f^{2}}{f_{2}^{2} + f^{2}}\,\exp\!\left(\frac{-D}{6}\right) + 4.9 \times 10^{-4}\,f^{2}\,\exp\!\left(-\frac{T}{27} - \frac{D}{17}\right)
$$

Returns α in dB/km. Implemented in `physics.py::ainslie_absorption()`.

### Wenz (1962) — Ambient Noise

$$
\text{NL}_{\text{wind}}(f) = 44 + 23\!\left(\tfrac{3}{2} - \log_{10} f\right) + 10 \cdot \log_{10}\!\left(1 + \left(\tfrac{v}{7}\right)^{3}\right) \quad \text{dB re 1 μPa}^{2}\text{/Hz}
$$

where $v$ is wind speed (m/s), $f$ is frequency (Hz). Implemented in `physics.py::wenz_noise()`.

### Eckart (1953) — Surface Scattering

$$
R_{\text{rough}} = R_{\text{smooth}} \cdot \exp\!\left(-(2k\sigma\sin\theta)^{2}\right)
$$

$$
Ra = 2k\sigma\sin\theta \qquad \text{(Rayleigh parameter)}
$$

$Ra < 0.3$: acoustically smooth. $Ra > 1$: significant scattering. In the solver, this is implemented as an absorbing layer in the top few depth cells with absorption coefficient derived from the Eckart reflection loss:

$$
\alpha_{\text{surf}} = \frac{-\ln R_{\text{Eckart}}}{N_{\text{cells}} \cdot \Delta z}
$$

Applied as a depth-tapered profile that decays linearly from the surface to $N_{\text{cells}}$ deep. Activated only at L4.

### 3D Cylindrical PE — Lin et al. (2013)

The governing equation in cylindrical coordinates $(r, \theta, z)$:

$$
\frac{\partial u}{\partial r} = i k_{0}\!\left(\sqrt{1 + X} - 1\right) u
$$

where the operator $X$ contains three terms:

$$
X = \underbrace{\frac{1}{k_{0}^{2}}\frac{\partial^{2}}{\partial z^{2}}}_{\text{vertical diffraction}} \;+\; \underbrace{\frac{1}{(k_{0}\,r)^{2}}\frac{\partial^{2}}{\partial \theta^{2}}}_{\text{azimuthal coupling}} \;+\; \underbrace{\left(n^{2} - 1\right)}_{\text{refractive index}}
$$

and $u = p\sqrt{r}$ is the reduced pressure, $k_{0} = 2\pi f / c_{\text{ref}}$, $c_{\text{ref}} = 1450$ m/s.

#### Feit–Fleck (1978) Split-Step

Each range step $\Delta r$ is decomposed into phase–propagate–phase:

$$
u(r + \Delta r) = \exp\!\left(\frac{i k_{0}\,\Phi\,\Delta r}{4}\right) \cdot \mathcal{F}^{-1}\!\Big[ P(k_{z},m) \;\mathcal{F}\!\big[ \exp\!\left(\frac{i k_{0}\,\Phi\,\Delta r}{4}\right) u(r) \big] \Big]
$$

The factor is $\Delta r / 4$ per half-step, giving $\Delta r / 2$ total per full step.

Phase screen:

$$
\Phi(r,\theta,z) = n^{2}(r,\theta,z) - 1
$$

Spectral propagator:

$$
P(k_{z},m) = \exp\!\left(i\!\left(\sqrt{k_{0}^{2} - k_{z}^{2} - \frac{m^{2}}{r^{2}}} - k_{0}\right)\Delta r\right)
$$

Evanescent modes ($k_{0}^{2} - k_{z}^{2} - m^{2}/r^{2} < 0$):

$$
P_{\text{evan}} = \exp\!\left(-\sqrt{k_{z}^{2} + \frac{m^{2}}{r^{2}} - k_{0}^{2}} \cdot \Delta r\right)
$$

Azimuthal modes $m$ are integer FFT frequencies: $m \in \{0, 1, \ldots, N_{\theta}/2, -N_{\theta}/2+1, \ldots, -1\}$. The code uses `fftfreq(ntheta, d=1.0/ntheta)` which returns exactly these integers.

#### Collins (1993) Gaussian Self-Starter

$$
u_{0}(z) = \left(\frac{k_{0}}{\pi}\right)^{1/4} \exp\!\left(-\frac{k_{0}(z - z_{\text{src}})^{2}}{2}\right)
$$

$u_{0}(0) = 0$ enforced (pressure-release surface), then $L^{2}$-normalised. The starter is azimuthally uniform: $u(0, \theta, z) = u_{0}(z) \;\forall\;\theta$.

#### Tappert (1977) Pressure-Release BC

The surface boundary condition $u(r, \theta, 0) = 0$ is implemented via the discrete sine transform (DST) realised as an odd-extension FFT:

$$
u_{\text{ext}}(\theta, z) = u(\theta, z) \qquad 0 \le z < N_{z}
$$

$$
u_{\text{ext}}(\theta, 2N_{z} - z) = -u(\theta, z) \qquad 1 \le z < N_{z}
$$

Then $\mathcal{F}_{\text{2D}}\{u_{\text{ext}}\}$ over $(\theta, z_{\text{ext}})$. Surface BC is additionally enforced explicitly: $u(:, 0) = 0$ after each half-step.

#### Seabed — Hamilton & Bachman (1982) / Jensen et al. (2011)

The complex refractive index in the seabed:

$$
n_{\text{sed}}^{2} = \left(\frac{c_{\text{ref}}}{c_{\text{sed}}}\right)^{2} (1 + i\delta)^{2}
$$

where the loss tangent $\delta$ is derived from attenuation in dB per wavelength:

$$
\alpha_{\text{dB}/\lambda} = \alpha \cdot \frac{c_{\text{sed}}}{1000} \qquad (\text{Hamilton–Bachman: } \alpha \text{ in dB/m/kHz})
$$

$$
\delta = \frac{\alpha_{\text{dB}/\lambda}}{40\pi\log_{10} e}
$$

The $(1+i\delta)$ must be squared inside $n^{2}$. Glacial diamicton defaults: $c_{\text{sed}} = 1650$ m/s, $\rho = 1800$ kg/m³, $\alpha = 0.5$ dB/m/kHz.

#### Bottom Absorbing Layer

A cosine-squared taper in the deepest 10% of the depth grid prevents reflections from the computational bottom:

$$
A(z) = \cos^{2}\!\left(\frac{\pi}{2} \cdot \frac{z - z_{\text{taper}}}{z_{\max} - z_{\text{taper}}}\right) \qquad z \ge z_{\text{taper}}
$$

Applied multiplicatively to $u$ after each propagation step.

### Global Extrapolation

Beyond the PE boundary at $r_{0}$, transmission loss is extended analytically per bearing:

$$
\text{TL}(r, \theta) = \text{TL}(r_{0}, \theta) + 10\log_{10}\!\left(\frac{r}{r_{0}}\right) + \alpha(f)\,(r - r_{0}) + \sum L_{\text{strip}}
$$

Mode stripping at each range step where water depth $d < \lambda/2$:

$$
L_{\text{strip}} = 3\;\text{dB/km} \times \frac{\lambda/2 - d}{\lambda/2} \times \Delta r
$$

Land termination: if $d < 1$ m, TL = 300 dB permanently on that bearing. Implemented in `global_propagation.py::march_global()`.

### Grid Specification

$$
\Delta z = \min\!\left(\max\!\left(\frac{\lambda}{5},\; 0.05\right),\; 10.0\right) \qquad \Delta r = \min\!\left(\max\!\left(\lambda,\; 1.0\right),\; 200.0\right)
$$

$N_{z}$ is rounded up to the next power of 2 for FFT efficiency. $N_{\theta} = 360$ (1° resolution). Maximum depth = 5000 m (South Shetland Trench).

| Event | Δr (m) | Δz (m) | N_r | N_z | N_z,ext |
|---|---|---|---|---|---|
| Iceberg Roll | 200.00 | 10.00 | 1 000 | 512 | 1 024 |
| Large Calving | 150.00 | 10.00 | 1 334 | 512 | 1 024 |
| Pressure Ridge | 15.00 | 3.00 | 13 334 | 2 048 | 4 096 |
| Small Calving | 4.75 | 0.95 | 21 067 | 8 192 | 16 384 |
| Thermal Crack | 1.58 | 0.32 | 31 634 | 16 384 | 32 768 |

### Transmission Loss

$$
\text{TL}(r, \theta, z) = -10\log_{10}\!\left(\frac{|u(r, \theta, z)|^{2}}{r}\right)
$$

Clamped to 300 dB where intensity < 10⁻³⁰.

### Detection Criterion

$$
\text{RL} = \text{SL} - \text{TL}(r,\theta,z) \qquad \text{SNR} = \text{RL} - \text{NL}(f,v,\text{ice}) \qquad \text{Detected} \iff \text{SNR} > 0\;\text{dB}
$$

### Gauss–Legendre Quadrature — Broadband Detection

Three-point GL quadrature in log-frequency space integrates RL across each event's bandwidth. Nodes at 11.3%, 50% (geometric mean), and 88.7% of the log-interval carry weights 5/18, 8/18, 5/18:

$$
\int_{f_{\text{lo}}}^{f_{\text{hi}}} \text{RL}(f)\;\text{d}(\ln f) \;\approx\; \sum_{k=1}^{3} w_{k} \cdot \text{RL}(f_{k})
$$

A dedicated PCE surrogate is trained at each node frequency.

### Sensitivity — Sobol Decomposition

$$
\text{Var}(Y) = \sum_{i} V_{i} + \sum_{i < j} V_{ij} + \cdots + V_{12\ldots k}
$$

$$
S_{i} = \frac{V_{i}}{\text{Var}(Y)} \qquad \text{(first-order)} \qquad S_{T_{i}} = 1 - \frac{V_{-i}}{\text{Var}(Y)} \qquad \text{(total-effect)}
$$

PCE surrogate: $\text{TL}(\mathbf{x}) \approx \sum_{\alpha} c_{\alpha}\,\Psi_{\alpha}(\mathbf{x})$, order-3 Legendre basis via chaospy, 36 LHS samples.

**Four uncertain parameters:**

| Parameter | Symbol | Range |
|---|---|---|
| Temperature perturbation | δT | ±2 °C |
| Salinity perturbation | δS | ±0.5 PSU |
| Seabed sound speed | c_bot | 1550–1750 m/s |
| Source depth | z_src | 1–100 m |

## Modules

| Module | Lines | Responsibility |
|---|---|---|
| `types.py` | 214 | Frozen dataclasses, enumerations, PE3DConfig, global constants |
| `physics.py` | 154 | Mackenzie, Ainslie, Eckart, Wenz, source spectra |
| `data.py` | 577 | GEBCO/GLORYS/ERA5/NSIDC/Dutkiewicz loaders, cylindrical grid builders |
| `propagation_3d.py` | 368 | CuPy split-step Fourier cylindrical PE (sole solver) |
| `sensitivity.py` | 208 | PCE fitting (chaospy), Sobol (SALib), LHS, GLQ frequencies |
| `global_propagation.py` | 86 | Great-circle bathymetric march, cylindrical spreading extrapolation |
| `precompute.py` | 427 | GPU orchestrator: layer fields, timelapse, surrogates, global extension |
| `viewer.py` | 2388 | Five-tab matplotlib viewer, loads precomputed .npz |
| `pipeline.py` | 70 | CLI dispatch |

No other modules. No RAMSurf. No legacy code.

## Precompute Phases

**Phase 1 — Layer Fields.** 300 jobs: 5 events × 12 months × 5 layers. Each job runs `solve_3d_pe()` at the event centre frequency, saves planview TL(r, θ) at receiver depth and waveguide TL(r, z) at 24 bearings (every 15°).

**Phase 2 — Timelapse Broadband.** 60 event–month combinations × 3 frequencies (geometric spacing across bandwidth, capped at 500 Hz). L4 only. Saves complex pressure field for time-domain pulse reconstruction. 180 PE runs.

**Phase 3 — Surrogate Training.** 36 LHS samples × 5 events × 3 GLQ frequencies = 540 PE runs at L4. Fits order-3 PCE per bearing. Computes Sobol S₁ and S_T indices. Single-file caching: `surrogates_3dpe.pkl` is all-or-nothing.

**Phase 4 — Global Propagation.** No GPU. Loads global GEBCO (`GEBCO_2025_global.nc`, subsampled 4×), extracts 360 great-circle depth transects to 20 000 km at 1 km steps, then marches each event-month L4 boundary ring outward. Per-file caching: global depths computed once, each event-month result cached independently.

Skip-existing logic: Phases 1, 2, and 4 check for `.npz` files before computing. Phase 3 checks for the single pickle. Crashed runs resume without recomputing completed jobs (except Phase 3, which restarts entirely).

## Data Contracts

| Directory | Filename pattern | Keys |
|---|---|---|
| `layers/` | `planview_{tag}.npz` | `tl` (float32), `ranges` |
| `layers/` | `waveguide_{tag}_{b}deg.npz` | `tl`, `ranges`, `depth_grid` |
| `timelapse/` | `planview_{tag}.npz` | `tl`, `complex_field`, `ranges`, `freq` |
| `timelapse/` | `waveguide_{tag}_000deg.npz` | `tl`, `ranges`, `depth_grid`, `freq` |
| `surrogates/` | `surrogates_3dpe.pkl` | `surrogates`, `sobol` |
| `global/` | `global_depths.npz` | `ranges`, `depths` (float32) |
| `global/` | `global_{event}_m{mm}.npz` | `tl`, `ranges`, `boundary_tl`, `boundary_range` |

Tag format: `{event}_m{month:02d}_L{layer}` or `{event}_m{month:02d}_f{freq_index}`.

## Software Architecture

![Pipeline](documentation/uml/flowchart.png)

![Module Internals](documentation/uml/function.png)

![Sequence](documentation/uml/sequence.png)

## GPU Architecture — CPU-Once, GPU-Fires

All environment preparation happens on CPU once before the range march. The GPU receives one slice transfer per ~1 km of range. The range march loop is pure GPU with no CPU interaction, no PCIe transfers, and no Python interpreter overhead in the hot path.

The refractive index $n^{2}$ is precomputed on CPU as a compact volume of shape $(N_{\text{env}}, N_{\theta}, N_{z})$ where $N_{\text{env}} \approx N_{r} / (\Delta r_{\text{env}} / \Delta r)$ and the environment update interval $\Delta r_{\text{env}} \approx 1$ km. This volume incorporates SSP, bathymetry floor fill, and seabed complex $n^{2}$ with full vectorised masking (no Python for-loops over θ).

The $n^{2}$ volume stays on CPU. One slice $(N_{\theta} \times N_{z})$ is uploaded to GPU only when `env_i` changes (approximately 100–200 times per job). All other GPU arrays ($u$, $u_{\text{ext}}$, planview, waveguides) are allocated once and persist for the entire run.

## The Viewer — Five Tabs

2388-line matplotlib application. Loads precomputed `.npz` arrays at runtime. No GPU dependency. No internet. No live computation.

Colour scheme: dark background (`#0a0e1a`), cyan accent (`#06b6d4`), orange source (`#f59e0b`), lime detection (`#a3e635`), brown seabed (`#8b7355`).

Backend selection: QtAgg → Qt5Agg → TkAgg → GTK4Agg → macosx → Agg.

### Tab 1 — Plan View

*If a continuous tone at this frequency were emitted at the source forever, how much quieter would it be at every point in the ocean? This is the steady-state attenuation map. Sound appears everywhere simultaneously because the frequency domain has no concept of time — it is the ocean's spatial filter for this frequency, photographed at equilibrium.*

Geographic TL overlay on GEBCO bathymetry. Ocean/land split colourmaps. Isobath contours. Source marker at origin. Three detector dots on 000° bearing at 30, 100, 200 km. Detection contour where RL exceeds NL. Layer toggles (L0–L4). Event and month selectors. Two zoom presets: 50 km and 200 km. Scroll zoom. Polar-to-geographic conversion with bilinear interpolation and land masking. Duplex mode for side-by-side layer comparison.

### Tab 2 — Waveguide

*A vertical slice through the ocean along one bearing, showing how sound energy distributes between the surface and the seabed as it propagates outward. This is the only view that reveals the mechanism behind a particular bearing's transmission loss — whether it comes from a shallow shelf stripping out trapped modes, an ice layer absorbing surface-reflected energy, or a downward-refracting profile steering energy into the seabed.*

Range-depth TL cross-section at the selected bearing. Bathymetry fill below seabed. SSP panel with Antarctic climatological profile from `mackenzie_speed_profile()` with channel axis marker. Detector vertical dashed lines at 30, 100, 200 km. Receiver depth horizontal line. Info panel per detector: TL, RL, SNR, detection status, land obstruction flag. Compass bearing buttons (N/NE/E/SE/S/SW/W/NW plus ±15° step). Same layer state as Tab 1.

### Tab 3 — Timelapse

*What actually happens when a single ice event occurs. A pulse leaves the source, expands outward through the ocean, diffracts around the island, and arrives at each hydrophone at a physically meaningful time. This is the time domain recovered from the frequency domain: three SSFPE fields at three frequencies, summed with time-varying phase to reconstruct a propagating wavefront.*

Dual animation: plan-view pulse (top) and 000° waveguide (bottom). Play, pause, step forward/backward. Acoustic front vertical line. Detector arrival markers pulse on contact. Time clock overlay. Full-physics only (L4, no layer toggles). Reads from `TIMELAPSE_DIR`. Complex field enables broadband pulse reconstruction via inverse FFT across the 3 precomputed frequencies.

### Tab 4 — Global

*How far does the sound carry? The 200 km PE solution projected onto the globe. Within the dashed ring, every pixel is the full 3D SSFPE result. Beyond it, the directionally structured boundary values are carried forward through real global bathymetry using cylindrical spreading, molecular absorption, and bathymetric mode stripping. The asymmetric footprint — strong to the north and east, attenuated to the south and west — is real physics from the PE, not an assumption of the extrapolation.*

Orthographic projection centred on Elephant Island. No cartopy dependency: manual inverse orthographic transform on a 500×500 pixel grid. Combined TL from local PE (within boundary range) and global extrapolation (beyond). Land masking from `global_depths.npz`. 200 km boundary ring projected as dashed circle. Source marker. Globe outline. Colourbar. Info panel with event acoustics, coverage summary, and physics description. Same TL/RL/SNR display mode selector as Tab 1. Reads from `GLOBAL_DIR`.

### Tab 5 — Console

*The numbers behind the pictures. For each hypothetical hydrophone: the exact transmission loss, the received level, the noise level, the signal-to-noise ratio, and whether the event is detected. For each bearing: the Sobol sensitivity index telling you which uncertain ocean property dominates what the hydrophone would hear.*

Scrollable text display. Six interactive buttons: TL Ring (dumps TL at each detector range for all 360 bearings, flags out-of-bounds), Detection (SNR per bearing per detector with detection flag), Sobol (S₁ table per bearing from `surrogates_3dpe.pkl`), Validate (LOO error + dominant parameter per bearing), Copy All (clipboard), Clear (reset console).

Environment summary on load: wind, ice, channel depth, SL, NL, threshold, land-obstructed bearings, precomputed file counts (including global). TL ring statistics (min/max/mean, land bearing count). Scroll via mouse wheel or up/down keys. Line counter display. Stdout-captured console output with `io.StringIO` redirection.

## Controls

| Key | Action |
|---|---|
| `1 2 3 4 5` / `F1–F5` | Switch tab |
| `6` / `0` | Zoom 50 km / 200 km |
| ← / → | Rotate bearing ±15° |
| ↑ / ↓ | Cycle events (or scroll console) |
| `[` / `]` | Cycle months |
| `b` / `t` / `d` | Toggle bathymetry / TL / detection layers |
| `c` | Toggle duplex mode |
| `Space` | Play/pause timelapse |
| `.` / `,` | Step timelapse ±1 frame |
| `Escape` | Toggle sniper configuration panel |
| `S` | Save current figure |
| `Q` | Quit |

## Detector Configuration

Three hypothetical hydrophone positions on 000° bearing:

| Detector | Range | Colour |
|---|---|---|
| A | 30 km | Black (`#000000`) |
| B | 100 km | Silver (`#c0c0c0`) |
| C | 200 km | Magenta (`#ff00ff`) |

Receiver depth: 150 m. All detectors at the same depth.

## Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| Language | Python 3.12 | All modules |
| GPU compute | CuPy + cuFFT | 3D PE solver (CUDA 12, GTX 1080 Ti) |
| Sensitivity | chaospy + SALib | PCE surrogates, Sobol indices |
| Data ingest | xarray + netCDF4 | GEBCO, GLORYS, ERA5, NSIDC, Dutkiewicz |
| Visualisation | matplotlib + PyQt6 | Five-tab interactive viewer |
| Build | Nix flake | Reproducible environment with CUDA |
| Testing | pytest | 32 tests passing |

## Data Sources

| Dataset | Resolution | Use |
|---|---|---|
| GEBCO 2025 (local) | 15 arc-sec (~450 m) | Bathymetry, plan view base |
| GEBCO 2025 (global) | 15 arc-sec, subsampled 4× | Global depth transects |
| GLORYS12V1 | 1/12°, monthly, 50 depth levels | T, S → Mackenzie SSP |
| ERA5 | 0.25°, hourly | Wind → Wenz NL, wave height → Eckart |
| NSIDC-0051 | 25 km, daily | Sea ice concentration |
| Dutkiewicz (2015) | 5 arc-min | Sediment → Hamilton–Bachman geoacoustics |

Data files live in `data/` as flat NetCDFs. Local GEBCO download bounds: N=−59.0, S=−63.0, W=−59.0, E=−50.5. File: `GEBCO_2025_200km.nc`. Global GEBCO: full-globe download from CEDA, file: `GEBCO_2025_global.nc`.

## Installation

### NixOS Flake (Recommended for Precompute)

Two devShells in `flake.nix`: `default` (viewer + tests, no GPU, invoked via `nix develop`) and `precompute` (adds CUDA toolkit + CuPy, invoked via `nix develop .#precompute`).

Python packages available natively in nixpkgs (numpy, scipy, matplotlib, xarray, netcdf4, pillow, pyqt6, cartopy, pytest, setuptools) are provided via `python.withPackages`. Packages not in nixpkgs (chaospy, SALib) are installed via pip in a `shellHook` venv with `--system-site-packages`.

`LD_LIBRARY_PATH` must include `stdenv.cc.cc.lib` for pip build isolation (otherwise `libstdc++.so.6` is missing on NixOS).

### Standard venv (Viewer Only)

```
cd plm-py && python3 -m venv .venv && source .venv/bin/activate
pip install . && python -m plm
```

Installs numpy, scipy, matplotlib, PyQt6. No GPU, no CUDA, no Nix required. Precomputed data must already exist in `data/precomputed/`.

## References

- **Lin et al. (2013)** 3D split-step Fourier PE. *J. Comput. Acoust.* 21(01), 1250018.
- **Kushida & Lin (2025)** Long-range hydroacoustic propagation on parallel computers. *J. Comput. Acoust.* 2450022.
- **Feit & Fleck (1978)** Spectral beam propagation. *Appl. Opt.* 17(24), 3990–3998.
- **Collins (1993)** Split-step Padé PE. *J. Acoust. Soc. Am.* 93(4), 1736–1742.
- **Tappert (1977)** Parabolic approximation. *Lecture Notes in Physics* 70, 224–287.
- **Jensen et al. (2011)** *Computational Ocean Acoustics.* 2nd ed. Springer.
- **Mackenzie (1981)** Nine-term equation. *J. Acoust. Soc. Am.* 70(3).
- **Ainslie & McColm (1998)** Simplified absorption. *J. Acoust. Soc. Am.* 103(3).
- **Eckart (1953)** Scattering from the sea surface. *J. Acoust. Soc. Am.* 25(3).
- **Wenz (1962)** Acoustic ambient noise. *J. Acoust. Soc. Am.* 34(12).
- **Hamilton & Bachman (1982)** Sound velocity in sediments. *J. Acoust. Soc. Am.* 72(6).
- **Dutkiewicz et al. (2015)** Census of seafloor sediments. *Geology* 43(9).
- **Sobol' (2001)** Global sensitivity indices. *Math. Comput. Simul.* 55(1–3).
- **Podolskiy & Walter (2016)** Cryoseismology. *Rev. Geophys.* 54(4).
- **Dziak et al. (2015)** Ambient sound near Antarctic Peninsula. *PLoS ONE* 10(4).
- **GEBCO (2025)** GEBCO 2025 Grid.
- **Lellouche et al. (2021)** GLORYS12V1. Copernicus Marine Service.
- **Hersbach et al. (2020)** ERA5 reanalysis. *Q. J. R. Meteorol. Soc.* 146(730).

## Diagrams

Three Mermaid diagrams are maintained alongside the code:

- `flowchart.mmd` — high-level pipeline data flow between modules
- `function.mmd` — module internals showing subcomponents and their relationships
- `sequence.mmd` — full precompute and viewer execution sequence with phase timings
