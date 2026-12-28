# stochastic-pde-pinn-benchmark
# Numerical Solvers for Option Pricing: FDM, Monte Carlo, and PINNs

This repository compares three numerical methods for pricing European call options under the 1D Black–Scholes PDE and the 2D Heston stochastic volatility model: **Finite Difference Methods (FDM)**, **Monte Carlo (MC)**, and **Physics-Informed Neural Networks (PINNs)**. It also includes a calibration test on real S&P 500 (`SPY`) option prices.

The main goal was to implement each solver from scratch in Python, check how they behave numerically (stability, convergence, and error near the payoff kink), and see where a neural solver actually makes sense compared to classical methods.

## Results Summary

### 1. 1D Black–Scholes Benchmark ($S \in [50, 150],\, K = 100,\, T = 1,\, r = 0.05,\, \sigma = 0.20$)

| Solver | Max Abs Error ($) | Relative $L^2$ Error | Compute / Train Time | Query Time (21 pts) |
| :--- | :---: | :---: | :---: | :---: |
| **FDM (Crank–Nicolson + Rannacher)** | 0.0051 | 0.006% | 25.4 ms | < 0.1 ms |
| **MC (Control Variate, $10^5$ paths)** | 0.0360 | 0.069% | 55.4 ms | 55.4 ms |
| **PINN (4-layer PyTorch MLP, Adam)** | 1.1393 | 2.806% | 62.8 s | 1.40 ms |

In 1D, Crank–Nicolson with Rannacher smoothing is clearly the best option—it is both faster and much more accurate. The PINN took about a minute to train and still had noticeable error near the strike kink ($S = K$), though once trained it evaluates quickly without a grid.

### 2. Calibration on `SPY` Call Options

| Model | Fitted Parameters | Price RMSE ($) |
| :--- | :--- | :---: |
| **Black–Scholes** | $\sigma = 0.1300$ | 1.2510 |
| **Heston (2D)** | $\kappa = 15.000,\; \theta = 0.0411,\; \xi = 1.788,\; \rho = -0.703,\; v_0 = 0.0116$ | 0.1520 |

Fitting the Heston model lowered the pricing RMSE by 87.9% compared to constant-volatility Black–Scholes and captured the downward-sloping implied volatility skew ($\rho = -0.703$). One practical issue that showed up in the fit: the parameters violate the Feller condition ($2\kappa\theta - \xi^2 \approx -1.96 < 0$), with $\kappa$ hitting the upper bound of 15.0. That is fairly common for short-dated index options and is why the Monte Carlo code uses Full Truncation Euler to keep variance non-negative.

## Repository Contents

```text
stochastic-pde-pinn-benchmark/
├── notebooks/
│   ├── 01_fdm_stability_convergence.ipynb   # Explicit, Implicit, CN, Rannacher smoothing, CFL test
│   ├── 02_mc_vs_fdm_heston.ipynb            # Variance reduction, Heston Fourier vs. MC, IV skew
│   ├── 03_pinn_benchmark.ipynb              # PyTorch PINN training and 3-way comparison
│   └── 04_real_market_calibration.ipynb     # Least-squares calibration on SPY options
├── paper/
│   └── technical_report.pdf                 # Write-up of equations, plots, and error notes
└── README.md
