# Mathematical Specification

This specification documents the exact mathematical formulation implemented in **`tle_tailor.fitting.solver` (`fit_tle`)**, its frame/time bridges ([`coord_astropy.py`](api.md#propagation-api-tle_tailorpropagation), [`gmatpy.py`](gmatpy.md), `api.py`), and the independent evaluation metrics used for validation. Every constant, coordinate map, scaling factor, and stopping rule below matches the executable code.

---

## 1. Constants, Time & Notation

### 1.1 WGS-72 SGP4 physical constants

TLE Tailor parameterizes SGP4 exclusively with the **WGS-72** Earth constants exposed by `python-sgp4` (`sgp4.model.wgs72` / `WGS72`) and mirrored in `sgp4_jax`:

| Symbol | Code identifier | Exact value | Units |
| --- | --- | --- | --- |
| $\mu$ | `wgs72.mu` | $398600.8$ | $\mathrm{km^3\,s^{-2}}$ |
| $R_E$ | `wgs72.radiusearthkm` | $6378.135$ | $\mathrm{km}$ |
| $J_2$ | `wgs72.j2` | $1.082616 \times 10^{-3}$ | — |
| $J_3$ | `wgs72.j3` | $-2.53881 \times 10^{-6}$ | — |
| $J_4$ | `wgs72.j4` | $-1.65597 \times 10^{-6}$ | — |
| $k_e$ | `wgs72.xke` | $0.07436691613317342$ | $\mathrm{rad\,min^{-1}}$ |
| $t_u$ | `wgs72.tumin` | $13.446839696959309$ | $\mathrm{min}$ |

### 1.2 Observations & time offsets

Given $N \ge 8$ strided and trimmed TEME observations $\{(t_k, \mathbf{y}_k)\}_{k=0}^{N-1}$ with nondecreasing timezone-aware UTC timestamps $t_k$ and six-dimensional state vectors:

$$
\mathbf{y}_k = \begin{bmatrix} \mathbf{r}_k \\ \mathbf{v}_k \end{bmatrix} \in \mathbb{R}^6, \qquad \mathbf{r}_k \in \mathbb{R}^3\ [\mathrm{km}], \quad \mathbf{v}_k \in \mathbb{R}^3\ [\mathrm{km\,s^{-1}}]
$$

selecting an epoch observation index $k_0 \in \{0, \dots, N-1\}$ (`epoch_obs`, supporting negative Python indexing prior to modulo normalization) fixes the TLE reference epoch $t_{\text{epoch}} = t_{k_0}$ (constrained to $1957 \le \text{year}(t_{\text{epoch}}) \le 2056$ per standard 2-digit TLE year representation) and defines elapsed propagation times in minutes:

$$
\Delta t_k = \frac{(t_k - t_{\text{epoch}})_{\mathrm{s}}}{60} \in \mathbb{R}, \qquad k \in \{0, \dots, N-1\}
$$

Let $\mathcal{S} = \{0, \dots, N-1\}$ denote the active residual index set in `fit_tle` (note that `fit_tle` includes $k_0 \in \mathcal{S}$; see [Section 8](#8-comparison-with-legacy-and-fixed-b-solvers) for legacy index exclusions).

### 1.3 Split Julian Date & midnight rollover safety

The reference epoch $t_{\text{epoch}}$ is converted via `sgp4.conveniences.jday_datetime` into split Julian Date $(j_d, j_{df})$. `sgp4init` receives days since `1949-12-31 00:00 UT` (`JD 2433281.5`), rounded to 8 decimal places matching the fractional-day precision of TLE Line 1:

$$
\tau_{1950} = \operatorname{round}_{8}\!\left((j_d - 2433281.5) + j_{df}\right)
$$

Because internal rounding inside `sgp4init` near `23:59:59.999999 UTC` can roll `jdsatepoch` forward by $+1$ day relative to $(j_d, j_{df})$, TLE Tailor restores **both** `satrec.jdsatepoch = float(jd)` and `satrec.jdsatepochF = float(jdf)` explicitly after every `sgp4init` call so exported epochs and `sgp4` evaluations agree identically at UTC midnight.

### 1.4 Leap-second guard & local GMAT MJD

Because SGP4 propagation and the solver compute elapsed intervals from Python `datetime` differences ($86400\ \mathrm{s/day}$ without UTC leap seconds), `time_grid(epoch, offsets)` checks Astropy's strict UTC calendar conversion (`leap_second_strict="raise"`) and rejects any interval containing or crossing a UTC leap second:

$$
\left| (t_k - t_0)_{\text{UTC},\mathrm{s}} - \Delta t^{\text{SI}}_k \right| > 0.5\ \mathrm{s} \implies \text{ValueError}
$$

When targeting the external local GMAT subprocess worker, `UTCModJulian` (`JD - 2430000.0`, measured from `1941-01-05 12:00:00 UTC` = `JD 2430000.0`) is computed using exact fixed-point decimal arithmetic (`Decimal(86400)` and `Decimal(1_000_000)` per day/microsecond) before formatting to 17 significant digits.

---

## 2. Reference Frames & Velocity-Aware Transforms

### 2.1 Accepted input frames

Every Cartesian observation or initial condition must explicitly declare one of four frames: `TEME`, `ITRS`, `EarthMJ2000Eq`, or `EarthICRF`. Transformation to TEME preserves the full 6-state `(position, velocity)` differential:

- **`EarthMJ2000Eq` → `EarthICRF` → `GCRS` → `TEME`:** GMAT handles `EarthMJ2000Eq ↔ EarthICRF`; Astropy (with `auto_download=False`, `auto_max_age=None` under an `RLock`) performs `GCRS → TEME` at each observation epoch `obstime`.
- **`ITRS` → `TEME`:** Astropy converts `ITRS(CartesianRepresentation(r).with_differentials(CartesianDifferential(v)), obstime=t)` directly to `TEME(obstime=t)`.

Because `ITRS` rotates with Earth angular velocity $\boldsymbol{\omega}_{\oplus}$, transforming the velocity vector requires the rotating-frame transport term rather than a pure spatial rotation:

$$
\mathbf{v}_{\text{TEME}} = \mathbf{R}_{\text{ITRS}\to\text{TEME}}(t)\,\left(\mathbf{v}_{\text{ITRS}} + \boldsymbol{\omega}_{\oplus} \times \mathbf{r}_{\text{ITRS}}\right)
$$

*(This transport contribution is approximately $0.46\ \mathrm{km\,s^{-1}}$ at the equator, so omitting it introduces ~km-scale velocity errors.)*

---

## 3. Orbital Element Parameterization

### 3.1 Classical to equinoctial mapping (`coe2eqn`)

To avoid singularities in longitude of ascending node $\Omega$ at equatorial inclination ($i = 0$) and argument of periapsis $\omega$ at zero eccentricity ($e = 0$), the solver optimizes in prograde equinoctial orbital elements $\mathbf{e} = (a, k_e, h_e, \lambda_e, p_e, q_e)^{\top} \in \mathbb{R}^6$ derived from WGS-72 mean classical elements $(a, e, i, \Omega, \omega, M)$ with semi-major axis $a$ in $\mathrm{km}$ and angles in $\mathrm{rad}$:

$$
\begin{aligned}
k_e &= e \cos(\Omega + \omega) \\
h_e &= e \sin(\Omega + \omega) \\
\lambda_e &= (M + \omega + \Omega) \bmod 2\pi \\
p_e &= \tan\!\left(\frac{i}{2}\right) \sin\Omega \\
q_e &= \tan\!\left(\frac{i}{2}\right) \cos\Omega
\end{aligned}
$$

Here $(k_e, h_e)$ forms the eccentricity vector components, $\lambda_e$ is the mean longitude wrapped onto $[0, 2\pi)$, and $(p_e, q_e)$ is the ascending-node inclination vector. Note that this prograde equinoctial chart remains finite everywhere except at exact retrograde equatorial inclination ($i = \pi$), where $\tan(i/2) \to \infty$.

### 3.2 Inverse equinoctial to classical mapping (`eqn2coe`)

Given equinoctial elements $(a, k_e, h_e, \lambda_e, p_e, q_e)$, classical elements are recovered by:

$$
\begin{aligned}
e &= \sqrt{h_e^2 + k_e^2} \\
i &= \left(2 \operatorname{atan2}\!\left(\sqrt{p_e^2 + q_e^2},\, 1\right)\right) \bmod 2\pi \\
\Omega &= \operatorname{atan2}(p_e, q_e) \bmod 2\pi \\
\omega &= \left(\operatorname{atan2}(h_e, k_e) - \operatorname{atan2}(p_e, q_e)\right) \bmod 2\pi \\
M &= \left(\lambda_e - \operatorname{atan2}(h_e, k_e)\right) \bmod 2\pi
\end{aligned}
$$

Mean motion passed to SGP4 in $\mathrm{rad\,min^{-1}}$ is:

$$
n = 60\sqrt{\frac{\mu}{a^3}}
$$

### 3.3 Osculating initial guess & $B^*$ modes

At initialization ($k_0 = \text{epoch\_obs}$), `rv2coe` extracts an initial osculating orbit from $(\mathbf{r}_{k_0}, \mathbf{v}_{k_0})$. Whenever SGP4's `rv2coe` returns sentinel angles (`>= 999999.0`) on circular or equatorial initial states, `fit_tle` resolves the well-defined longitude before invoking `coe2eqn`:

- **Circular equatorial** (`truelon < 999999.0`): $\Omega \leftarrow 0$, $\omega \leftarrow 0$, $M \leftarrow \text{truelon}$
- **Circular inclined** (`arglat < 999999.0`): $\omega \leftarrow 0$, $M \leftarrow \text{arglat}$
- **Elliptic equatorial** (`lonper < 999999.0`): $\Omega \leftarrow 0$, $\omega \leftarrow \text{lonper}$

The full state vector is $\mathbf{x} = [a, k_e, h_e, \lambda_e, p_e, q_e, B^*]^{\top} \in \mathbb{R}^7$ (with $B^*$ in $R_E^{-1}$). Depending on `fixed_bstar`:

- **Free $B^*$ (`fixed_bstar=None`, $p = 7$):** optimizes $\mathbf{x}_{0:7}$ from `initial_bstar` ($10^{-6}$ default).
- **Fixed $B^*$ (`fixed_bstar` $\in [-1, 1]$, $p = 6$):** locks $x_6 = B^*_{\text{fixed}}$ and solves only for $\mathbf{x}_{0:6}$.

---

## 4. Forward Model, Scaling & Weighted Objective

### 4.1 SGP4 forward evaluation

For trial parameters $\mathbf{x} = (\mathbf{e}, B^*) \in \mathbb{R}^7$ and elapsed minutes $\Delta t_k$, let:

$$
\mathbf{f}_k(\mathbf{x}) = \mathrm{SGP4}_{\mathrm{WGS72}}\!\left(\mathrm{eqn2coe}(\mathbf{e}), B^*;\, \tau_{1950}, \Delta t_k\right) = \begin{bmatrix} \hat{\mathbf{r}}_k(\mathbf{x}) \\ \hat{\mathbf{v}}_k(\mathbf{x}) \end{bmatrix} \in \mathbb{R}^6
$$

denote the TEME state (`km`, `km/s`) produced by `sgp4init` + `sgp4_tsince`.

### 4.2 Characteristic state & parameter normalization

Let $a_0$ be the initial osculating semi-major axis at $t_{\text{epoch}}$, with characteristic circular speed $v_0 = \sqrt{\mu / a_0}$. Define the fixed state normalization vector $\mathbf{s} \in \mathbb{R}^6$ and diagonal normalization matrix $\mathbf{S} = \mathrm{diag}(\mathbf{s})$:

$$
\mathbf{s} = \left[\frac{1}{R_E},\; \frac{1}{R_E},\; \frac{1}{R_E},\; \frac{1}{v_0},\; \frac{1}{v_0},\; \frac{1}{v_0}\right]^{\top}
$$

Parameter column $0$ (semi-major axis) is similarly expressed in Earth radii so every parameter entering finite differences and JAX is dimensionless:

$$
\tilde{\mathbf{x}} = \mathbf{C}^{-1}\mathbf{x}, \qquad \mathbf{C} = \mathrm{diag}(R_E, 1, \dots, 1) \in \mathbb{R}^{p \times p}
$$

### 4.3 Residual, weighted cost & weighted RMS diagnostic

For component standard deviations $\boldsymbol{\sigma}_{\text{obs}} = (\sigma_1, \dots, \sigma_6)^{\top}$ (defaults `(0.01, 0.01, 0.01)` km position, `(0.001, 0.001, 0.001)` km/s velocity):

$$
\mathbf{r}_k(\mathbf{x}) = \mathbf{y}_k - \mathbf{f}_k(\mathbf{x}) \in \mathbb{R}^6
$$

$$
J(\mathbf{x}) = \sum_{k \in \mathcal{S}} \sum_{j=1}^{6} \left(\frac{r_{k,j}(\mathbf{x})}{\sigma_{\text{obs}, j}}\right)^2 = \|\mathbf{b}(\mathbf{x})\|_2^2
$$

where $\mathbf{b}(\mathbf{x}) \in \mathbb{R}^{6|\mathcal{S}|}$ stacks the inverse-std-weighted residuals $\mathbf{r}_k(\mathbf{x}) \oslash \boldsymbol{\sigma}_{\text{obs}}$. The dimensionless weighted RMS diagnostic $\sigma_{\text{weighted}}$ reported per iteration is:

$$
\sigma_{\text{weighted}}(\mathbf{x}) = \sqrt{\frac{J(\mathbf{x})}{6|\mathcal{S}|}}
$$

!!! note
    $\sigma_{\text{weighted}} = 1.0$ corresponds to residuals matching $\boldsymbol{\sigma}_{\text{obs}}$ (i.e., $10\ \mathrm{m}$ per position axis and $1\ \mathrm{m\,s^{-1}}$ per velocity axis under default variances). It is **not** a physical RMS distance in meters or kilometers.

---

## 5. Jacobian Evaluation (`fd` and `jax`)

Define the scaled Jacobian tensor block at observation $k \in \mathcal{S}$ with respect to dimensionless parameters $\tilde{\mathbf{x}} = \mathbf{C}^{-1}\mathbf{x}$:

$$
\mathbf{J}^{(s)}_k = \mathbf{S}\,\frac{\partial \mathbf{f}_k(\mathbf{x})}{\partial \tilde{\mathbf{x}}} \in \mathbb{R}^{6 \times p}
$$

### 5.1 Finite differences (`method="fd"`)

For each parameter column $c \in \{0, \dots, p-1\}$, the raw physical step size is:

$$
\delta_c = \max\!\left(|x_c|\,\epsilon_{\text{pct}},\; \delta_{\min,c}\right)
$$

with default $\epsilon_{\text{pct}} = 10^{-5}$ and non-zero floor vector:

$$
\delta_{\min} = \begin{bmatrix} 10^{-4}\ \mathrm{km}, & 10^{-7}, & 10^{-7}, & 10^{-7}, & 10^{-7}, & 10^{-7}, & 10^{-7} \end{bmatrix}^{\top}
$$

- **Central differences (`central_diff=True`, default):** evaluates $\mathbf{f}_k(\mathbf{x} + \tfrac{1}{2}\delta_c\mathbf{e}_c)$ and $\mathbf{f}_k(\mathbf{x} - \tfrac{1}{2}\delta_c\mathbf{e}_c)$, falling back cleanly to one-sided forward or backward differences with denominator $\tfrac{1}{2}\delta_c$ if one side fails SGP4 bounds.
- **Forward differences (`central_diff=False`):** uses $\mathbf{f}_k(\mathbf{x} + \delta_c\mathbf{e}_c) - \mathbf{f}_k(\mathbf{x})$ with denominator $\delta_c$.

In both cases, the dimensionless parameter step is $\tilde{\delta}_0 = \delta_{\text{denom},0} / R_E$ for $c=0$ and $\tilde{\delta}_c = \delta_{\text{denom},c}$ for $c \ge 1$, giving:

$$
\left[\mathbf{J}^{(s)}_k\right]_{:,c} = \mathbf{s} \odot \frac{\mathbf{f}_k^{+} - \mathbf{f}_k^{-}}{\tilde{\delta}_c}
$$

### 5.2 Forward-mode JAX AD (`method="jax"`) & domain guards

In JAX mode (`float64` enabled), `fit_tle` hoists `jax_sgp4init` once per evaluation and differentiates `chunk_state_fn(params_er, epoch_days_1950, offsets_chunk)` via `jax.jit(jax.jacfwd(..., argnums=0))`, mapped over fixed-size **64-observation chunks** (`_JAX_CHUNK_SIZE = 64`) via `jax.vmap` and sliced to $|\mathcal{S}|$. Fixing the chunk size eliminates XLA recompilations as $N$ varies, while hoisting `sgp4init` executes SGP4 initialization once per chunk instead of per observation.

Because `sgp4_jax` implements improved-mode near-Earth SGP4 only, `fit_tle` evaluates domain applicability at start and before each iteration:

$$
\begin{aligned}
\text{ops\_mode} &\neq \text{"i"} \\
P = \frac{2\pi}{60}\sqrt{\frac{a^3}{\mu}} &\ge 225.0\ \mathrm{min} && \text{(deep-space SDP4 omitted by } \texttt{sgp4\_jax}\text{)} \\
h_p = a(1 - e) - R_E &< 220.0\ \mathrm{km} && \text{(low-perigee drag branches omitted)} \\
e &\le 10^{-4} && \text{(low-eccentricity guard omitted)} \\
i \le 10^{-4}\ \mathrm{rad} \;\;\text{or}\;\; i &\ge \pi - 10^{-4}\ \mathrm{rad} && \text{(equatorial equinoctial / Jacobian singularity)}
\end{aligned}
$$

If any guard triggers (or if the JAX Jacobian contains any non-finite entry), `fit_tle` issues a `UserWarning` and switches cleanly to central finite differences (`allow_fd_fallback=True`) or raises an error (`allow_fd_fallback=False`).

---

## 6. Column-Equilibrated Levenberg–Marquardt Step

### 6.1 Weighted design matrix

Each Jacobian block $\mathbf{J}^{(s)}_k$ is multiplied row-wise by $\mathbf{w}_{\text{sqrt}} = \boldsymbol{\sigma}_{\text{obs}}^{-1} \oslash \mathbf{s}$ and stacked over $k \in \mathcal{S}$ to form $\mathbf{A} \in \mathbb{R}^{6|\mathcal{S}| \times p}$:

$$
\mathbf{A}_{k} = \mathrm{diag}(\mathbf{w}_{\text{sqrt}})\,\mathbf{J}^{(s)}_k = \mathrm{diag}(\boldsymbol{\sigma}_{\text{obs}}^{-1})\,\mathbf{S}^{-1}\mathbf{S}\,\frac{\partial \mathbf{f}_k}{\partial \tilde{\mathbf{x}}} = \mathrm{diag}(\boldsymbol{\sigma}_{\text{obs}}^{-1})\,\frac{\partial \mathbf{f}_k}{\partial \tilde{\mathbf{x}}}
$$

Notice that $\mathbf{S}$ algebraically cancels inside the normal equations (preserving consistent scaling across covariance and sensitivity diagnostics), leaving $\mathbf{A}$ properly weighted by $1/\sigma_{\text{obs}, j}$ with respect to $\tilde{\mathbf{x}}$.

### 6.2 Active-column mask & column equilibration

Let $n_c = \|\mathbf{A}_{:,c}\|_2$ for $c \in \{0, \dots, p-1\}$ and $n_{\max} = \max(\max_c n_c,\; 1.0)$. Columns below machine-meaningful sensitivity are masked inactive:

$$
\text{active}_c \iff n_c > 10^{-6}\,n_{\max}
$$

Equilibration weights $d_c$ are:

$$
d_c = \begin{cases}
\max\!\left(n_c,\; 10^{-3}\,n_{\max}\right), & \text{regularization} = \text{"marquardt" (default)} \\
1.0, & \text{regularization} = \text{"identity"}
\end{cases}
$$

with equilibrated design matrix $[\mathbf{A}_{\text{eq}}]_{:,c} = \mathbf{A}_{:,c} / d_c$ for active columns and $0$ for inactive columns.

### 6.3 Damped SVD least-squares solve & bounds

For damping parameter $\lambda \ge 0$ (`lamda` initial default $10^{-3}$; floor $\lambda_{\min} = 10^{-12}$ for `"marquardt"`, $10^{-3}$ for `"identity"`), the solver computes the minimum-norm SVD solution (`np.linalg.lstsq`) of the stacked $(6|\mathcal{S}| + p) \times p$ system:

$$
\Delta \mathbf{z} = \arg\min_{\mathbf{z} \in \mathbb{R}^p} \left\| \begin{bmatrix} \mathbf{A}_{\text{eq}} \\ \sqrt{\lambda}\,\mathbf{I}_p \end{bmatrix} \mathbf{z} - \begin{bmatrix} \mathbf{b} \\ \mathbf{0} \end{bmatrix} \right\|_2^2 \qquad (\text{with }\Delta z_c \leftarrow 0\text{ for inactive }c)
$$

Physical parameter step $\Delta \mathbf{x} \in \mathbb{R}^7$ is recovered via:

$$
\Delta x_c = \begin{cases}
R_E\,\Delta z_0 / d_0, & c = 0 \\
\Delta z_c / d_c, & 1 \le c < p \\
0, & c = 6\text{ when fixed-}B^*
\end{cases}
$$

Optional safeguards before trial evaluation:

1. **Sign-safe relative step limiting (`dx_limit=True`):** for ratio $\gamma_c = |\Delta x_c| / \max(|x_c|, \ell_c)$ with $\boldsymbol{\ell} = [10^{-3}, 10^{-6}, \dots, 10^{-6}]^{\top}$, if $\gamma_c > 10$, caps $\Delta x_c$ toward $\kappa\,\operatorname{sign}(\Delta x_c)\max(|x_c|, \ell_c)$ ($\kappa = 0.1$ if $\gamma_c > 1000$; at iteration $>0$: $\kappa = 0.3$ if $\gamma_c > 200$, $0.7$ if $\gamma_c > 100$, $0.9$ otherwise), preserving update sign even for negative $k_e, h_e, p_e, q_e, B^*$.
2. **COE physical projection (`coe_limit=True`, default):** converts candidate equinoctial elements $\mathbf{x} + \Delta\mathbf{x}$ via `eqn2coe`, clips eccentricity $e \in [0, 1 - 10^{-7}]$ and (if free) $B^* \in [-1, 1]$, and transforms back via `coe2eqn`.
3. **Angular wrapping for effective step:** $\Delta\lambda_e = ((\mathbf{x}_{\text{trial},3} - \mathbf{x}_3 + \pi) \bmod 2\pi) - \pi$.

### 6.4 Trust-region acceptance & damping update

A trial $\mathbf{x}_{\text{trial}}$ is accepted if and only if $J(\mathbf{x}_{\text{trial}}) \le J(\mathbf{x})$ (`np.isfinite`). If rejected:

- When $\lambda > 0$, $\lambda \leftarrow \max(\lambda \nu,\; \lambda_{\min})$ and $\nu \leftarrow \min(2\nu,\; 16.0)$ (starting $\nu = 2.0$), reusing the already-computed $\mathbf{A}_{\text{eq}}$ across up to `max_damping_retries = 20` retries.
- When $\lambda = 0$, retries stop immediately (`"undamped step did not improve cost"`).

Upon acceptance, the actual equilibrated step $\Delta \mathbf{z}_{\text{act}}$ yields the linear-model predicted reduction and trust-region gain ratio $\rho$:

$$
\rho = \frac{J(\mathbf{x}) - J(\mathbf{x}_{\text{trial}})}{\max\!\left(J(\mathbf{x}) - \|\mathbf{b} - \mathbf{A}_{\text{eq}}\Delta\mathbf{z}_{\text{act}}\|_2^2,\; 10^{-30}\right)}
$$

For $\lambda > 0$, $\lambda$ is updated for the next outer iteration:

$$
\lambda \leftarrow \begin{cases}
\max(\lambda_{\min},\; \lambda / 10), & \rho \ge 0.75 \\
\max(\lambda_{\min},\; \lambda / 3), & 0.25 \le \rho < 0.75 \\
\min(2\lambda,\; 10^{12}), & \rho < 0.25
\end{cases}
\qquad \nu \leftarrow 2.0
$$

---

## 7. Convergence, Covariance & Validation Metrics

### 7.1 Stopping conditions

At each accepted outer step, compute:

$$
\delta_{\text{cost}} = \frac{\max(J_{\text{prev}} - J,\; 0)}{\max(J_{\text{prev}},\; 10^{-30})}, \qquad
\delta_{\text{rel}} = \max_{0 \le c < p} \frac{|\Delta x_c|}{\max(|x_c|,\; \ell_c)}
$$

Convergence (`converged=True`) triggers when either:

1. **Step + weighted RMS:** $\delta_{\text{rel}} < \varepsilon_{\text{rms}}$ **and** $\sigma_{\text{weighted}} < \varepsilon_{\text{rms}}$ (`"weighted RMS and relative step criteria met"`), or
2. **Relative cost stagnation:** $\delta_{\text{cost}} < \varepsilon_{\text{rms}}$ **and** ($\lambda_{\text{used}} \le 10^{-2}$ **or** $\delta_{\text{rel}} < \varepsilon_{\text{rms}}$) (`"relative cost change criterion met"`).

Additionally, if all `max_damping_retries` reject when $\sigma_{\text{weighted}} < \min(\varepsilon_{\text{rms}}, 10^{-6})$, the solver stops cleanly with `"numerical floor reached"` and `converged=True`.

### 7.2 Formal truncated-SVD parameter covariance

On exit, letting $\mathbf{A}_{\text{eq}, \text{act}} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^{\top}$ be the thin SVD of active columns of the final equilibrated Jacobian, singular values satisfying $s_i > 10^{-12} s_1$ form the regularized inverse curvature matrix mapped back to physical parameter units ($a$ in $\mathrm{km}$):

$$
\mathbf{P}_{\text{act}} = \mathbf{D}_{\text{act}}^{-1}\left(\sum_{s_i > 10^{-12}s_1} \frac{1}{s_i^2}\,\mathbf{v}_i\mathbf{v}_i^{\top}\right)\mathbf{D}_{\text{act}}^{-1}, \qquad
\mathbf{P} = \mathbf{C}\,\mathbf{P}_{\text{full}}\,\mathbf{C}
$$

*(Under default diagonal observation variances $\sigma_{\text{obs}, j}^2$, $\mathbf{P} \approx (\mathbf{J}_{\text{phys}}^{\top}\mathbf{W}\mathbf{J}_{\text{phys}})^+$ is the formal linearized parameter covariance in $[\mathrm{km}, \text{equinoctial}, B^*]$ coordinates.)*

### 7.3 Export quantization, vector RMS & RTN decomposition

Before exporting `tle_lines`, values $|B^*| < 10^{-10}$ are snapped to $0.0$ for clean TLE formatting. Both the full-precision `Satrec` and the **reparsed** `Satrec.twoline2rv(*tle_lines)` are propagated independently across actual timestamps to compute Euclidean vector RMS errors:

$$
\mathrm{RMS}_{\mathbf{r}} = \sqrt{\frac{1}{M}\sum_{k=0}^{M-1} \|\mathbf{r}_k - \hat{\mathbf{r}}_k\|_2^2}\ [\mathrm{km}], \qquad
\mathrm{RMS}_{\mathbf{v}} = \sqrt{\frac{1}{M}\sum_{k=0}^{M-1} \|\mathbf{v}_k - \hat{\mathbf{v}}_k\|_2^2}\ [\mathrm{km\,s^{-1}}]
$$

In the comparative accuracy suite ([`accuracy.py`](theory.md#how-regression-validation-works)), position residuals are additionally projected into the truth trajectory's local **RTN** (Radial, Transverse, Normal) orthonormal basis at each epoch:

$$
\hat{\mathbf{R}}_k = \frac{\mathbf{r}_k}{\|\mathbf{r}_k\|_2}, \qquad
\hat{\mathbf{N}}_k = \frac{\mathbf{r}_k \times \mathbf{v}_k}{\|\mathbf{r}_k \times \mathbf{v}_k\|_2}, \qquad
\hat{\mathbf{T}}_k = \hat{\mathbf{N}}_k \times \hat{\mathbf{R}}_k
$$

$$
\mathrm{RMS}_{u} = \sqrt{\frac{1}{M}\sum_{k=0}^{M-1} \left((\hat{\mathbf{r}}_k - \mathbf{r}_k)\cdot \hat{\mathbf{u}}_k\right)^2}, \qquad \hat{\mathbf{u}}_k \in \{\hat{\mathbf{R}}_k, \hat{\mathbf{T}}_k, \hat{\mathbf{N}}_k\}
$$

---

## 8. Comparison with Legacy and Fixed-$B^*$ Solvers

| Property | `solver.fit_tle` (`0.2.0` v2) | `fixed_bstar.fit_fixed_bstar` | Legacy `tlefit_equinoctial_eph_{fd,jax}` |
| --- | --- | --- | --- |
| Parameterization | Equinoctial (`6` fixed-$B^*$ or `7` free-$B^*$) | Equinoctial (`6` fixed-$B^*$ only) | Equinoctial (`7` free-$B^*$ only) |
| Observation set $\mathcal{S}$ | All $N$ samples (includes `epoch_obs`) | Excludes `epoch_obs` ($N - 1$ samples) | Excludes `epoch_obs` ($N - 1$ samples) |
| Least-squares solver | Column-equilibrated SVD LM (`lstsq` + $\rho$ trust region) | `pinv(H + λI)` normal equations | `pinv` / damped normal equations |
| Jacobian reuse on retry | Yes (reuses $\mathbf{A}_{\text{eq}}$ across retries) | Yes (within 12-retry loop) | No (recomputes Jacobian on retry) |
| FD perturbations | `max(abs(x_c) * percent_chg, δ_min_c)` | `max(abs(x_c) * 0.001, δ_min_c)` | Unfloored relative perturbation |
| JAX batching & domain check | Hoisted `sgp4init`, 64-obs `vmap`, persistent disk cache, auto-FD fallback | FD only | Scalar/loop JAX without SDP4/low-$h_p$ guard |
| Midnight `jdsatepoch` fix | Yes (all paths) | Yes | Yes (patched in `0.2.0`) |
| `σ` denominator | $6\lvert \mathcal{S} \rvert$ | `sigma_components * (N - 1)` (`1` or `6`) | $6(N - 1)$ |

---

## 9. SGP4-XP (`ephemeris_type=4`) & Modified ITC Extension

When `model="sgp4-xp"` is selected (backed by external USSF Astrodynamics Standards `Sgp4Prop` shared libraries via the isolated worker [`_sgp4_xp_worker.py`](sgp4-xp.md)), TLE Tailor replaces the 7-parameter WGS-72 SGP4 model with an 8-parameter **EGM-96 SGP4-XP** model outputting Cartesian states in **TEME of Date**:

### 9.1 EGM-96 constants & `ds50UTC` epoch mapping

| Symbol | Code identifier | Exact value | Units |
| --- | --- | --- | --- |
| $\mu_{\text{XP}}$ | `MU_EGM96` | $398600.4415$ | $\mathrm{km^3\,s^{-2}}$ |
| $R_{E,\text{XP}}$ | `RADIUS_EARTH_EGM96_KM` | $6378.1363$ | $\mathrm{km}$ |

Epoch timestamps $t_{\text{epoch}}$ are mapped to exact floating-point days since `1949-12-31 00:00:00 UTC` (`ds50UTC`) using fixed-point `Decimal` arithmetic (`Decimal(86400)` s/day, `Decimal(1_000_000)` $\mathrm{\mu s/s}$). Semi-major axis $a$ converts to mean motion in revolutions per day via:

$$
n_{\text{rev/day}} = \frac{86400}{2\pi}\sqrt{\frac{\mu_{\text{XP}}}{a^3}}
$$

### 9.2 Eight-parameter equinoctial state & high-altitude drag seeding

The optimization vector extends Section 3 with ballistic drag $\mathrm{BTERM}$ and solar radiation pressure $\mathrm{AGOM}$ ($\mathrm{m^2\,kg^{-1}}$):

$$
\mathbf{x}_{\text{XP}} = \begin{bmatrix} a & k_e & h_e & \lambda_e & p_e & q_e & \mathrm{BTERM} & \mathrm{AGOM} \end{bmatrix}^{\top} \in \mathbb{R}^8
$$

Either or both of `fixed_bterm` and `fixed_agom` may be held constant, reducing active solver columns to $p \in \{6, 7, 8\}$. When `initial_bterm=None` and `fixed_bterm=None`, `rv2coe` (with $\mu_{\text{XP}}$) initializes $a_0$ and $e_0 = \sqrt{k_e^2 + h_e^2}$, computes perigee altitude $h_p = a_0(1 - e_0) - R_{E,\text{XP}}$, and seeds:

$$
\mathrm{BTERM}_0 = \begin{cases} 0.0, & h_p \ge 2000\ \mathrm{km} \\ 0.02, & h_p < 2000\ \mathrm{km} \end{cases}, \qquad \mathrm{AGOM}_0 = 0.01\ \mathrm{m^2\,kg^{-1}}
$$

State normalization sets $\mathbf{s} = (R_{E,\text{XP}}^{-1}\mathbf{1}_3,\; v_c^{-1}\mathbf{1}_3)^{\top}$ with $v_c = \sqrt{\mu_{\text{XP}} / a_0}$.

### 9.3 Batched finite-difference Jacobian, rank masking & parameter bounds

All free-parameter trial perturbations are evaluated in a single batched IPC request using floor perturbations:

$$
\boldsymbol{\delta}_{\min,\text{XP}} = \left(10^{-4},\; 10^{-7},\; 10^{-7},\; 10^{-7},\; 10^{-7},\; 10^{-7},\; 10^{-5},\; 10^{-5}\right)^{\top}
$$

and relative step-limiting floors $\boldsymbol{\ell}_{\text{XP}} = (10^{-3}, 10^{-6}, 10^{-6}, 10^{-6}, 10^{-6}, 10^{-6}, 10^{-4}, 10^{-4})^{\top}$. Weighted Jacobian columns whose Euclidean norm satisfies:

$$
\|\mathbf{a}_c\|_2 \le 10^{-10}\max\!\left(\max_{0 \le j < p} \|\mathbf{a}_j\|_2,\; 1.0\right)
$$

are masked inactive (keeping zero-sensitivity drag columns cleanly zeroed on GEO/MEO arcs while retaining finite regularized parameter covariances on active columns). With `coe_limit=True`, trials enforce $e \in [0, 1 - 10^{-7}]$ and $\mathrm{BTERM}, \mathrm{AGOM} \in [-100, 100]\ \mathrm{m^2\,kg^{-1}}$.

### 9.4 Modified ITC (`MEME`) ingestion & covariance unpacking

Modified ITC epoch tokens `YYYYDDDHHMMSS[.fraction]` are parsed as aware UTC datetimes via `Decimal` microsecond rounding (`ROUND_HALF_UP`), rejecting `SS = 60` and leap-second-crossing intervals before coordinate conversion. States declared as `MEME` (`EarthMJ2000Eq`) follow Section 2.1 (`EarthMJ2000Eq` → `EarthICRF` via GMAT, then vectorized `GCRS` → `TEME` via offline Astropy), while `ITRS` and `EarthICRF` bypass GMAT directly. Optional 21-element lower-triangular covariance records $\{c_m\}_{m=0}^{20}$ (ordered row-major for $(i, j)$ with $0 \le j \le i \le 5$) reconstruct the symmetric $6\times 6$ covariance matrix $C_{ij} = C_{ji}$ at each epoch in the declared covariance frame (e.g., `UVW`).
