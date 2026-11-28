# Code for a Nonlinear Discrete Dynamical Model

**Partial discharge numerical simulation | Nonlinear dynamics, stochastic modeling and numerical verification**

## 1. Scope and design

The system consists of two independent forward-simulation modules and a supplementary numerical verification module. The logistic map generates synthetic wave-packet locations; it is a nonlinear discrete dynamical system, not a trained machine-learning model. All numerical results are simulated. The repository contains no field-measurement dataset and does not establish the physical accuracy of the assumed models.

<div align="center">

| Module | Implementation | Function |
| :---: | :---: | :---: |
| Signal simulation | [src/partial3.py](src/partial3.py) | Regular or chaotic wave-packet placement, Gaussian-modulated oscillations, background noise, time-domain features and scenario-level indicators |
| Insulation simulation | [src/partial4.py](src/partial4.py) | Threshold power-law response, stochastic perturbations, Monte Carlo means and empirical distributions |
| Numerical verification | [src/refine.py](src/refine.py) | Historical regression, statistical and spectral analysis, probability-distribution checks, numerical convergence and perturbation sensitivity |

</div>

The first two modules do not exchange physical state variables. Their common structure is forward simulation followed by a prescribed output mapping; the signal module does not consume the simulated discharge magnitudes from the insulation module.

For a module, the computational structure can be expressed as

```math
X=F(\theta,\omega),\qquad Y=M(X;\eta),\qquad V=H(X,Y),
```

where $`\theta`$ denotes the simulation parameters, $`\omega`$ denotes random inputs, $`\eta`$ denotes the mapping configuration, and $`V`$ denotes supplementary numerical checks. The verification module leaves the archived implementations and data unchanged.

## 2. Nonlinear discrete dynamics

### 2.1 Logistic map

The chaotic timing mode uses the recurrence

```math
x_{n+1}=\mu x_n(1-x_n),\qquad x_n\in[0,1].
```

The archived configuration uses $`\mu=4`$, $`x_0=0.2025`$, 12,000 stored states and a burn-in of 1,000 states. The remaining sequence is circularly shifted by an integer equal to the scenario seed modulo 800. The first required states of that shifted sequence are mapped into the observation window:

```math
t_i=T(r_i- \lfloor r_i\rfloor).
```

Here $`r_i`$ denotes a selected state after the shift; subtracting its floor implements the original modulo-one operation, $`T=0.01`$ s, and $`t_i`$ denotes the center of a synthetic wave packet. This is a placement rule: consecutive iterates need not give chronologically increasing times. It is not an interarrival-time model or a physical discharge evolution equation. The seed-dependent shift selects portions of a common orbit; it does not generate independent logistic initial conditions.

For $`\mu=4`$, the invariant density and cumulative distribution function of the logistic map are

```math
\rho(x)=\frac{1}{\pi\sqrt{x(1-x)}},\qquad 0<x<1,
```

```math
F(x)=\frac{2}{\pi}\arcsin\sqrt{x}.
```

The corresponding theoretical moments are $`\mathbb{E}[X]=1/2`$ and $`\mathrm{Var}(X)=1/8`$. For almost every initial state under the invariant measure and an integrable observable $`G`$, the ergodic average satisfies

```math
\lim_{N\to\infty}\frac{1}{N}\sum_{n=1}^{N}G(x_n)
=\int_0^1G(x)\rho(x)\,\mathrm{d}x.
```

The empirical measure of a finite orbit can be written in terms of the Dirac delta distribution $`\delta_{\mathrm{D}}`$:

```math
\rho_N(x)=\frac{1}{N}\sum_{n=1}^{N}\delta_{\mathrm{D}}(x-x_n).
```

The numerical analysis compares the empirical distribution with theoretical bin masses and the theoretical CDF. Finite-precision trajectories may behave differently from exact real-valued orbits. These properties describe the synthetic generator, not a verified probability law of physical partial discharge.

### 2.2 Regular placement

The alternative timing mode places $`N`$ wave packets at approximately equal intervals:

```math
t_i=\min\left(T,\max\left(0,\frac{(i+1/2)T}{N}+\eta_i\right)\right),
\qquad i=0,\ldots,N-1,
```

where $`\eta_i\sim\mathcal{N}(0,\sigma_t^2)`$ and $`\sigma_t`$ is the configured timing-jitter scale. Clipping confines centers to the observation interval. This mode and the chaotic mode are prescribed simulation scenarios, not identified physical discharge classes.

## 3. Ultrasonic signal simulation

### 3.1 Wave-packet model

The normalized signal is

```math
s(t)=\sum_{i=1}^{N} A_i
\exp\left[-\frac{(t-t_i)^2}{2\tau^2}\right]
\sin\left[2\pi f_0(t-t_i)\right]+\varepsilon(t),
```

where the amplitude coefficients and sampled noise are

```math
A_i=\max(0.05,A_{\mathrm{ref}}(1+\sigma_A\xi_i)),
\qquad \xi_i\sim\mathcal{N}(0,1),
```

```math
\varepsilon_k\sim\mathcal{N}(0,\sigma_\varepsilon^2).
```

The reference amplitude is $`A_{\mathrm{ref}}=1`$ and $`\sigma_\varepsilon=0.03`$ in normalized units. The discrete signal is converted to a simulated voltage by

```math
u_k=C_u s(k/f_s),\qquad C_u=450\ {\mathrm{mV}}.
```

The scale factor is a simulation convention, not an experimentally determined sensor calibration. The Gaussian envelope describes a wave packet centered on $`t_i`$, not a causal impulse response beginning at $`t_i`$. The parameter $`\tau`$ is the Gaussian-envelope time scale; the envelope's full width at half maximum is $`2\sqrt{2\ln 2}\,\tau`$.

<div align="center">

| Symbol | Meaning | Unit |
| :---: | :---: | :---: |
| $`T`$ | Observation duration | s |
| $`f_s`$ | Sampling frequency | Hz |
| $`f_0`$ | Prescribed oscillation frequency | Hz |
| $`t_i`$ | Wave-packet center | s |
| $`\tau`$ | Gaussian-envelope scale | s |
| $`A_i`$ | Wave-packet amplitude coefficient | Dimensionless |
| $`\sigma_A`$ | Relative amplitude-jitter parameter | Dimensionless |
| $`\sigma_t`$ | Regular timing-jitter scale | s |
| $`u_k`$ | Simulated voltage sample | mV |

</div>

### 3.2 Archived configurations

All scenarios use $`f_s=1`$ MHz and $`T=10`$ ms, giving 10,000 samples per signal. The random seed for scenario index $`j=0,1,2,3`$ is $`7+1000j`$.

<div align="center">

| Scenario | Preset ultrasonic indicator (mV) | $`f_0`$ (kHz) | Packets | $`\tau`$ (µs) | $`\sigma_A`$ | $`\sigma_t`$ (µs) | Timing |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Test 1 | 436 | 65 | 23 | 36.53 | 0.1797 | 30 | Regular |
| Test 2 | 394 | 69 | 21 | 27.23 | 0.1299 | 30 | Regular |
| Test 3 | 349 | 87 | 19 | 21.19 | 0.3491 | 0 | Chaotic |
| Test 4 | 423 | 47 | 19 | 25.41 | 0.1663 | 30 | Regular |

</div>

The preset ultrasonic indicator is carried as scenario metadata and used in the composite GIS-related index. It is not an input to the waveform amplitude equation and is not the measured maximum of the generated waveform. The nominal frequency, by contrast, is an input to the waveform equation as well as a reported configuration value.

### 3.3 Statistical features

For $`L`$ samples, the mean absolute amplitude (MAV) is

```math
M=\frac{1}{L}\sum_{k=0}^{L-1}|u_k|.
```

The root mean square (RMS) used in the supplementary analysis is

```math
U_{\mathrm{RMS}}=\sqrt{\frac{1}{L}\sum_{k=0}^{L-1}u_k^2}.
```

The legacy feature extractor uses the known simulated packet centers. With $`j_i=\lfloor t_i f_s\rfloor`$ and $`h=\lfloor3\tau f_s\rfloor`$, it searches for a maximum absolute sample in the half-open window

```math
W_i=[\max(0,j_i-h),\min(L,j_i+h)).
```

Let $`P_i=\max_{k\in W_i}|u_k|`$. The quantity stored under the historical name `variance` is the window-peak coefficient of variation:

```math
\overline{P}=\frac{1}{N}\sum_iP_i,\qquad
\sigma_P^2=\frac{1}{N}\sum_i(P_i-\overline{P})^2,
```

```math
CV_P=100\,\frac{\sigma_P}{\overline{P}+10^{-12}}.
```

The CV is reported as a percentage. The supplementary analysis also reports the actual population variance $`\sigma_P^2`$ in mV². Closely spaced wave packets may yield overlapping search windows, so a peak sample may be selected more than once. The original window feature is retained; duplicate peak indices and adjacent-window overlap are reported separately. The extractor uses known simulated centers rather than automatically detecting unknown events.

### 3.4 Composite indicator

The GIS-related composite indicator is defined from the preset ultrasonic indicator $`U`$, nominal frequency $`f`$ and window-peak CV $`C`$:

```math
g_i=0.45z(U_i)-0.35z(f_i)+0.20z(C_i),
```

```math
z(v_i)=\frac{v_i-\overline{v}}{\sigma_v+10^{-12}}.
```

The mean and population standard deviation are computed across the four scenarios. The weights and signs are prescribed assumptions; the resulting dimensionless composite is not a validated physical severity measure. The output mapping is applied to this composite, to CV and to MAV separately. The mapping uses the unrounded features, whereas the archived Table I rounds CV to two decimal places and MAV to an integer.

## 4. Stochastic insulation simulation

### 4.1 Model definition

For field level $`\ell`$ taking the values 1, 2, 3 and 4,

```math
E_{\mathrm{norm}}=0.6+0.2\ell.
```

This is a dimensionless field parameter; no conversion to physical electric-field units is established. For a medium $`m`$, the latent simulated discharge magnitude is

```math
q_{\mathrm{latent}}
=K(E_{\mathrm{norm}}-E_{0,m})_+^{\gamma_m}\exp(Z_m)B_m,
\qquad (v)_+=\max(0,v),
```

```math
Z_m\sim\mathcal{N}(0,\sigma_m^2).
```

The simulated observation incorporates additive Gaussian noise and nonnegative clipping:

```math
q_{\mathrm{obs}}=\max(0,q_{\mathrm{latent}}+\varepsilon_q),
\qquad
\varepsilon_q\sim\mathcal{N}(0,0.15^2).
```

Here $`K=10`$ in arbitrary simulation units. For solid and gas scenarios $`B_m=1`$. For the liquid scenario, the prescribed bubble-inspired multiplier equals 1 with probability 0.94. With probability 0.06, it is drawn from a uniform distribution on the interval $`[1.8,2.2]`$.

The latent model is zero at or below threshold. The clipped observation may still be positive because of the additive noise. None of these quantities is established as a measured apparent charge in coulombs or picocoulombs.

<div align="center">

| Scenario | Threshold $`E_{0,m}`$ | Power exponent $`\gamma_m`$ | Log-amplitude scale $`\sigma_m`$ |
| :---: | :---: | :---: | :---: |
| Insulator | 0.75 | 1.1 | 0.10 |
| Gas insulation | 0.65 | 0.9 | 0.14 |
| Liquid insulation | 0.70 | 1.0 | 0.22 |

</div>

These values define illustrative medium-specific scenarios; they are not certified material constants.

### 4.2 Monte Carlo estimation

Each medium and field-level pair is simulated with $`N_{\mathrm{MC}}=8000`$ draws. The historical function `simulate_total_discharge()` returns a sample mean, not a cumulative discharge:

```math
\widehat{q}=\frac{1}{N_{\mathrm{MC}}}\sum_{j=1}^{N_{\mathrm{MC}}}q_{{\mathrm{obs}},j}.
```

The supplementary analysis reports sample variance (denominator $`N_{\mathrm{MC}}-1`$), standard deviation, quantiles, empirical CDF, zero-point mass and mean-estimation uncertainty. For independent samples with finite variance,

```math
\widehat{\mathrm{SE}}(\widehat{q})=\frac{s_q}{\sqrt{N_{\mathrm{MC}}}},
```

with an approximate large-sample 95% mean confidence interval $`\widehat{q}\pm1.96\,\widehat{\mathrm{SE}}`$. This is sampling uncertainty within the assumed model, not uncertainty in real material properties.

The reference mean of the latent model follows analytically from the lognormal moment:

```math
\mathbb{E}[q_{\mathrm{latent}}]
=K(E_{\mathrm{norm}}-E_{0,m})_+^{\gamma_m}
\exp(\sigma_m^2/2)\,\mathbb{E}[B_m].
```

For the liquid scenario, $`\mathbb{E}[B_m]=0.94+0.06(2)=1.06`$. For the other scenarios it equals 1. For the noisy observation, conditional on latent magnitude $`v`$,

```math
\mathbb{E}[\max(0,v+\varepsilon_q)\mid v]
=v\Phi(v/\sigma_q)+\sigma_q\phi(v/\sigma_q),
\qquad \sigma_q=0.15,
```

where $`\Phi`$ and $`\phi`$ denote the standard normal CDF and density. The numerical verifier evaluates the remaining expectation by Gauss–Hermite quadrature and, for the uniform multiplier, Gauss–Legendre quadrature. At zero latent magnitude the expected clipped noise is $`\sigma_q/\sqrt{2\pi}`$.

## 5. Scenario-dependent noise and reproducibility

### 5.1 Prescribed perturbations

The model incorporates additional additive noise at the scenario-output level. For each output group, the mapping is

```math
y_i=ax_i+b+\delta_i,
```

where $`x_i`$ is the underlying simulated feature or Monte Carlo mean, $`a`$ is a prescribed scale, $`b`$ is a prescribed offset, $`\delta_i`$ is the scenario-dependent noise value, and $`y_i`$ is the mapped indicator.

The noise vector is deliberately fixed in the configuration rather than resampled on every execution. This design ensures that repeated runs and parameter comparisons use the same scenario-level disturbances. The perturbations are prescribed numerical values intended to represent variability across observation conditions. The implementation does not assume an explicit probability distribution for this vector, and its entries are not established as independently measured noise or instrument-calibration coefficients. Fixing the vector establishes reproducibility; it does not establish the empirical validity of its selected values.

The scenario index denotes a test or field-strength level, not a physical time coordinate. The mapping is independent of sample-level Gaussian noise and multiplicative fluctuations. Mapped indicators are reported in arbitrary units; negative scale coefficients define an inverse relationship within the specified mapping, not a negative physical sensor gain.

### 5.2 Mapping parameters

<div align="center">

| Group | $`a`$ | $`b`$ | Fixed noise vector in scenario order |
| :---: | :---: | :---: | :---: |
| Composite GIS index | 7.258 | 34.75 | (-1.635, -4.761, 3.364, 3.033) |
| Window-peak CV mapping | 0.7901 | 8.113 | (1.378, -4.518, -0.4718, 3.612) |
| MAV mapping | -0.1005 | 21.25 | (1.083, -2.424, 1.368, -0.02793) |
| Insulator | 0.6599 | 17.40 | (-0.8507, 0.6488, 1.138, -0.9359) |
| Gas insulation | -0.1915 | 22.03 | (0.7179, 0.2195, -2.701, 1.763) |
| Liquid insulation | 0.1176 | 17.88 | (0.2827, -2.772, 4.769, -2.280) |

</div>

### 5.3 Zero-perturbation reference and sensitivity

The numerical verifier separates the raw feature $`x_i`$, base mapping $`ax_i+b`$, perturbation $`\delta_i`$, and final mapped value. The supplementary sweep defines

```math
y_i(\alpha)=ax_i+b+\alpha\delta_i.
```

The sweep uses the values 0, 0.25, 0.5, 0.75, 1, 1.5 and 2 for the perturbation scale.

The zero-perturbation reference ($`\alpha=0`$) retains the affine scale and offset. It does not remove the Gaussian or multiplicative noise already present in the underlying simulations. The archived configuration is recovered at $`\alpha=1`$.

For fixed $`x_i`$,

```math
y_i(\alpha)-y_i(0)=\alpha\delta_i,\qquad
\frac{\partial y_i}{\partial\alpha}=\delta_i.
```

The sensitivity to the mapping coefficients is $`\partial y_i/\partial a=x_i`$ and $`\partial y_i/\partial b=1`$. These relations explain why changes in the mapping can change the ordering and trend of the displayed indicators without changing the raw simulation.

A minimal independent calculation using an archived gas-insulation value illustrates this:

```python
x = 1.825704737217839
a, b, delta = -0.1915, 22.03, 0.7179

base = a * x + b
mapped = base + delta
assert abs((mapped - base) - delta) < 1e-12

print(base, mapped)  # approximately 21.6804, 22.3983
```

The mapping-decomposition and perturbation-sweep CSV files produced by the verifier provide the same comparison for all output groups. This is an analysis of prescribed inputs, not a test against independent physical measurements.

## 6. Statistical and spectral verification

### 6.1 Logistic distribution

The verifier compares the theoretical and empirical distributions at orbit lengths $`10^3`$, $`10^4`$, $`10^5`$ and $`10^6`$. It uses theoretical bin-average densities obtained from CDF differences, avoiding direct evaluation of the divergent density at the endpoints. The empirical CDF discrepancy is

```math
D_N=\sup_x|F_N(x)-F(x)|.
```

Because successive logistic iterates are dependent, this discrepancy is used descriptively rather than as an independent-sample hypothesis test.

### 6.2 One-sided FFT periodogram

For a real discrete voltage signal,

```math
U_k=\sum_{n=0}^{L-1}u_n e^{-2\pi\mathrm{i}kn/L},
\qquad
f_k=\frac{k f_s}{L}.
```

The one-sided rectangular-window periodogram uses

```math
S_{uu}(f_k)=c_k\frac{|U_k|^2}{f_s L},
```

where $`c_k=2`$ for positive-frequency bins with a negative-frequency counterpart and $`c_k=1`$ at DC and at Nyquist when $`L`$ is even. Its unit is mV²/Hz. The numerical normalization is checked through Parseval's identity:

```math
\sum_kS_{uu}(f_k)\Delta f
=\frac{1}{L}\sum_n u_n^2,\qquad
\Delta f=\frac{f_s}{L}=100\ {\mathrm{Hz}}
```

for the archived sampling configuration. Within the 20–120 kHz analysis band, the spectral centroid and RMS bandwidth are

```math
f_c=\frac{\sum_k f_k S_{uu}(f_k)}{\sum_kS_{uu}(f_k)},
\qquad
B_{\mathrm{RMS}}=\sqrt{\frac{\sum_k(f_k-f_c)^2S_{uu}(f_k)}
{\sum_kS_{uu}(f_k)}}.
```

The sums in these two expressions are restricted to the stated band. The band peak, centroid and nominal frequency are different quantities; the peak of a noisy, finite, multi-packet signal need not coincide with the prescribed frequency. No FFT-derived value replaces the historical nominal-frequency column.

### 6.3 Distribution and convergence analysis

The insulation observation includes a nonnegative clipping operation and may have probability mass at zero. The verifier therefore reports the empirical zero-point mass separately from the positive subdensity:

```math
p_0=\frac{1}{N_{\mathrm{MC}}}\sum_{j=1}^{N_{\mathrm{MC}}}\mathbf{1}(q_{{\mathrm{obs}},j}=0),
```

where the indicator function equals 1 when the condition is true and 0 otherwise. Common histogram edges allow comparison across conditions, with the normalization check

```math
p_0+\sum_j h_j\,\Delta q_j=1.
```

The Monte Carlo study uses 24 independently seeded replicates for each of the 12 medium/field combinations. For each replicate, sample prefixes of lengths 100, 500, 1000, 2000, 4000, 8000, 16000, 32000 and 64000 are compared against the numerical quadrature reference. For finite-variance independent sampling, the expected standard-error scale is $`N^{-1/2}`$.

The sampling-rate study uses the same underlying packet parameters and random amplitude/timing draws at 250 kHz, 500 kHz, 1 MHz, 2 MHz, 5 MHz and 10 MHz, with background noise disabled. Relative differences in MAV, RMS and peak amplitude are calculated against the 10 MHz numerical reference. The high-rate reference is an approximation, not an exact physical solution.

## 7. Running the system

Install the dependencies from the repository root. The recorded environment uses Python 3.13.5 with NumPy 2.3.5, pandas 2.2.3, Matplotlib 3.10.8 and SciPy 1.17.0.

```bash
python -m pip install -r requirements.txt
```

Run regression and numerical self-checks without the full supplementary analysis:

```bash
python src/refine.py --check-only --out output/checks
```

Run the complete supplementary analysis:

```bash
python src/refine.py --out output/refinement
```

Use a new output directory when comparing runs. The verifier runs the original scripts in a temporary working directory and protects the archived input directories. If running the original scripts directly, use a separate working directory, because they write relative to the current directory.

```bash
mkdir outputs
cd outputs
python ../src/partial3.py
python ../src/partial4.py
```

For direct execution in a headless environment, configure Matplotlib's backend as Agg before running the scripts. The supplementary verifier configures this backend itself.

<div align="center">

| Generated file under the output directory | Content |
| :---: | :---: |
| `manifest.json` | Package versions, input SHA-256 hashes, regression status and run mode |
| `results/regression.csv` | Historical data comparison |
| `results/signal_features.csv` | MAV, CV, actual variance, waveform peak and overlap diagnostics |
| `results/event_windows.csv` | Known packet centers and selected peak indices |
| `results/spectral_features.csv` | FFT-derived peak, centroid, bandwidth and RMS |
| `results/logistic_convergence.csv` | Empirical moments and CDF discrepancy |
| `results/insulation_statistics.csv` | Sample statistics and quadrature references |
| `results/monte_carlo_convergence.csv` | Replicate RMSE and estimated standard errors |
| `results/sampling_convergence.csv` | Discretization sensitivity |
| `results/figure3_mapping_decomposition.csv` | Signal mappings and fixed disturbances |
| `results/figure4_mapping_decomposition.csv` | Insulation mappings and fixed disturbances |
| `results/perturbation_sweep.csv` | Scaling analysis including zero and original disturbance |
| `results/pdf_*.csv`, `results/cdf_*.csv` | Positive subdensities, zero mass and empirical CDFs |

</div>

The complete run also generates local PNG, PDF and SVG visualizations. Generated plots are not embedded in this README. The schematic with the ambiguous original equipment label is explicitly a draft.

## License

See [LICENSE](LICENSE).
