import numpy as np
import pymc as pm
import arviz as az
import matplotlib.pyplot as plt
import pandas as pd
import json
import os
from scipy.stats import spearmanr

# ----------------
# Functions to Fit
# ----------------

def sigmoid(x, gamma, s, t):
    '''
    Smooth sigmoid transition function
    '''
    return gamma * (1 + np.exp((x - s)/t))**(-1) - gamma/2


def step(x, gamma, s, t): 
    '''
    Approximate sharp step function using tiny sigmoid width
    '''
    return gamma * (1 + np.exp((x - s)/(t)))**(-1) - gamma/2

# def step(x, gamma, s):
#     '''
#     Approximate sharp step function using tiny sigmoid width
#     '''
#     return gamma * (1 + np.exp((x - s)/1e-2))**(-1) - gamma/2

def linear(x, m, b):
    '''
    Linear function.
    '''
    return m * x + b

def fixed_step(x, gamma, t, s=None): 
    '''
    Step function with fixed step location.
    '''

    if s is None:
        s = np.median(x)
    return gamma * (1 + np.exp((x - s)/(t)))**(-1) - gamma/2

# -------------------
# PyMC Implementation
# -------------------

def extract_all_valid(obj):
    """Recursively extract all non-nan floats from any nested structure."""
    if isinstance(obj, (list, np.ndarray)):
        result = []
        for v in obj:
            result.extend(extract_all_valid(v))
        return result
    try:
        f = float(obj)
        return [] if np.isnan(f) else [f]
    except (TypeError, ValueError):
        return []


def fit_model_smc(x, y, x_err, y_err, draws=4000, chains=4, funct='linear', step_cut=None, correlation_threshold=0.01):
    
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    # Compute Spearman r to determine expected direction of relation
    r_spearman, _ = spearmanr(x, y)
    gamma_sign = -np.sign(r_spearman)

    t_scale = np.std(x)*1e-4
    

    with pm.Model() as model:

        mu_x    = pm.Normal("mu_x",    mu=np.mean(x), sigma=np.std(x))
        sigma_x = pm.HalfNormal("sigma_x", sigma=np.std(x))

        # Non-centred parameterisation
        x_true_offset = pm.Normal("x_true_offset", mu=0, sigma=1, shape=len(x))
        # x_true = pm.Deterministic("x_true", mu_x + sigma_x * x_true_offset)
        x_true = mu_x + sigma_x * x_true_offset

        x_low   = np.percentile(x, 5)
        x_high  = np.percentile(x, 95)
        x_scale = np.std(x)

        if funct == 'linear':
            gamma_scale = 0.1 / x_scale
            gamma = pm.Normal("gamma", mu=0, sigma=gamma_scale)
            beta  = pm.Normal("beta",  mu=0, sigma=1)
            mu_model = linear(x_true, gamma, beta)

        elif funct == 'step':
            gamma = pm.Normal("gamma", mu=0,   sigma=0.5)
            s = pm.Uniform("s", lower=x_low, upper=x_high)   
            mu_model = step(x_true, gamma, s, t=t_scale)

        elif funct == 'fixed_step':
            gamma = pm.Normal("gamma", mu=0,   sigma=0.5)
            mu_model = fixed_step(x_true, gamma, t=t_scale, s = step_cut)

        elif funct == 'sigmoid':
            gamma_abs = pm.HalfNormal("gamma_abs", sigma=0.5)
            gamma = pm.Deterministic("gamma", gamma_sign * gamma_abs)
            # s = pm.TruncatedNormal("s", mu=float(np.median(x)), sigma=0.5 * x_scale, lower=x_low, upper=x_high)
            s = pm.Uniform("s",    lower=x_low, upper=x_high)
            t = pm.TruncatedNormal("t", mu=0.3 * x_scale, sigma=0.2 * x_scale, lower=0.01 * x_scale, upper=x_scale)
            mu_model = sigmoid(x_true, gamma, s, t)

        else:
            raise ValueError("Invalid model type. Choose 'linear', 'step', or 'sigmoid'.")

        sigma_int = pm.HalfNormal("sigma_int", sigma=np.std(y))
        sigma_tot = pm.math.sqrt(y_err**2 + sigma_int**2)

        pm.Normal("y_obs", mu=mu_model, sigma=sigma_tot, observed=y)
        pm.Normal("x_obs", mu=x_true,  sigma=x_err,     observed=x)
        
        trace = pm.sample_smc(
                draws=draws,
                chains=chains,
                kernel=pm.smc.kernels.MH,
                correlation_threshold=correlation_threshold,
                return_inferencedata=True,
                compute_convergence_checks=False
            )

    log_Z_raw = trace.sample_stats["log_marginal_likelihood"].values
    raw_obj = np.array(log_Z_raw, dtype=object)
    # print(f"log_Z raw shape: {raw_obj.shape}")

    # Detect structure: if elements are lists/objects, iterate over them directly
    # If it's a clean numeric array, iterate over rows
    if raw_obj.ndim == 2 and not isinstance(raw_obj.flat[0], list):
        # Clean 2D float array — shape (chains, stages)
        chains_iter = raw_obj
    elif raw_obj.ndim == 2 and isinstance(raw_obj.flat[0], list):
        # Shape (1, chains) where each element is a list of stage values
        chains_iter = raw_obj.flatten()
    elif raw_obj.ndim == 1:
        chains_iter = raw_obj[np.newaxis, :]
    else:
        chains_iter = raw_obj

    log_Z_per_chain = []
    for i, chain in enumerate(chains_iter):
        valid = extract_all_valid(chain)
        # print(f"Chain {i} valid log Z values: {valid}")
        if len(valid) == 0:
            raise ValueError(f"Chain {i}: all log_Z values are NaN — SMC failed.")
        log_Z_per_chain.append(valid[-1])

    log_Z_per_chain = np.array(log_Z_per_chain)

    log_Z = float(np.mean(log_Z_per_chain))
    log_Z_err = float(np.std(log_Z_per_chain))

    return trace, log_Z, log_Z_err


def save_trace(trace, log_Z, log_Z_err, filename='harsh_output', dir="traces"):
    os.makedirs(dir, exist_ok=True)
    base = f"{dir}/{filename}"
    nc_path = f"{base}.nc"
    json_path = f"{base}_logZ.json"

    # Remove existing file before writing to avoid h5py lock conflicts
    if os.path.exists(nc_path):
        os.remove(nc_path)
        print(f"Removed existing file: {nc_path}")

    posterior_idata = az.InferenceData(posterior=trace.posterior)
    posterior_idata.to_netcdf(nc_path)
    print(f"Saved posterior: {nc_path}")

    log_Z_data = {
        "log_Z": log_Z,
        "log_Z_err": log_Z_err,
    }
    with open(json_path, "w") as f:
        json.dump(log_Z_data, f, indent=2)
    print(f"Saved log Z: {json_path}")

    return None

def load_trace(filename, dir="traces"):
    """Load posterior trace and log Z from saved files."""
    base = f"{dir}/{filename}"
    trace = az.from_netcdf(f"{base}.nc")
    with open(f"{base}_logZ.json", "r") as f:
        log_Z_data = json.load(f)
    return trace, log_Z_data["log_Z"], log_Z_data["log_Z_err"]

# -------------------
# Summary and Plots
# -------------------

def bestfit(trace):
    """
    Extract best-fit parameters as median with asymmetric
    16th/84th percentile uncertainties, matching ChainConsumer's
    default summary statistic.
    
    Returns
    -------
    DataFrame with index ['median', 'err_lo', 'err_hi'] and
    one column per parameter.
    """
    fit_dict = {}
    for var in trace.posterior.data_vars:
        samples = trace.posterior[var].values.flatten()
        median  = float(np.median(samples))
        err_lo  = float(median - np.percentile(samples, 16))
        err_hi  = float(np.percentile(samples, 84) - median)
        fit_dict[var] = (median, err_lo, err_hi)

    return pd.DataFrame(fit_dict, index=['median', 'err_lo', 'err_hi'])

def bayes_factors(logZ_vals):
    
    # make a list of tuples with pairs of keys
    pairs = [(k1, k2) for i, k1 in enumerate(logZ_vals.keys()) for k2 in list(logZ_vals.keys())[i+1:]]
    bfs = {}
    for pair in pairs:
        k1, k2 = pair
        logZ1, logZ1_err = logZ_vals[k1]
        logZ2, logZ2_err = logZ_vals[k2]
        bf = 2 * (logZ1 - logZ2)
        bf_err = 2 * np.sqrt(logZ1_err**2 + logZ2_err**2)
        bfs[f"{k1} vs {k2}"] = (bf, bf_err)
        if bf > 0:
            print(f"2logZ for {k1} vs {k2}: {bf:.3f} +/- {bf_err:.3f} (favoring {k1})")
        else:
            print(f"2logZ for {k1} vs {k2}: {bf:.3f} +/- {bf_err:.3f} (favoring {k2})")

    optimal_model = max(logZ_vals, key=lambda k: logZ_vals[k][0])
    
    print(f"The optimal model is: {optimal_model}")

def plot_fit(x, y, x_err, y_err, trace, funct='linear', n_draws=2000, xlabel='x', ylabel='y', title='HARSH Fit', step_cut=None):
    '''
    Plot data with best-fit model and uncertainty region.
    '''
    x_grid = np.linspace(np.min(x), np.max(x), 300)
    posterior = trace.posterior

    t_scale = np.std(x)*1e-4

    plt.figure(figsize=(8, 6))
    plt.errorbar(x, y, xerr=x_err, yerr=y_err, fmt='o', alpha=0.5)

    # --------------------------------------------------------
    # Draw posterior samples
    # --------------------------------------------------------

    n_total = len(posterior["sigma_int"].values.flatten())

    idx = np.random.choice(n_total, min(n_draws, n_total), replace=False)

    y_lines = []

    if funct == 'linear':
        gamma_fit, _ = bestfit(trace)['gamma']
        beta_fit, _ = bestfit(trace)['beta']
        y_med = linear(x_grid, gamma_fit, beta_fit)
        gamma = posterior["gamma"].values.flatten()
        beta = posterior["beta"].values.flatten()

        for i in idx:
            y_model = (gamma[i] * x_grid + beta[i])

            y_lines.append(y_model)
        
        
        
    
    elif funct == 'step':
        gamma_fit, _ = bestfit(trace)['gamma']
        s_fit, _ = bestfit(trace)['s']
        y_med = step(x_grid, gamma_fit, s_fit, t=t_scale)
        gamma = posterior["gamma"].values.flatten()
        s = posterior["s"].values.flatten()


        for i in idx:
            y_model = step(x_grid, gamma[i], s[i], t=t_scale)
            # y_model = step(x_grid, gamma[i], s[i])

            y_lines.append(y_model)

    elif funct == 'fixed_step':
        gamma_fit, _ = bestfit(trace)['gamma']
        y_med = fixed_step(x_grid, gamma_fit, s=step_cut, t=t_scale)
        gamma = posterior["gamma"].values.flatten()

        for i in idx:
            y_model = fixed_step(x_grid, gamma[i], s=step_cut, t=t_scale)
            y_lines.append(y_model)

    elif funct == 'sigmoid':
        gamma_fit, _ = bestfit(trace)['gamma']
        s_fit, _ = bestfit(trace)['s']
        t_fit, _ = bestfit(trace)['t']
        y_med = sigmoid(x_grid, gamma_fit, s_fit, t_fit)
        gamma = posterior["gamma"].values.flatten()
        s = posterior["s"].values.flatten()
        t = posterior["t"].values.flatten()

        for i in idx:
            y_model = sigmoid(x_grid, gamma[i], s[i], t[i])

            y_lines.append(y_model)

    else:
        raise ValueError("Invalid model type. Choose 'linear', 'step', 'fixed_step', or 'sigmoid'.")
    y_lines = np.array(y_lines)

    

    y_lo = np.percentile(y_lines, 2.5, axis=0)
    y_hi = np.percentile(y_lines, 97.5, axis=0)

    plt.plot(x_grid, y_med, color='black', lw=2, label='Median fit', zorder=10)
    plt.fill_between(x_grid, y_lo, y_hi, color='gray', alpha=0.5, label='$95\%$ confidence interval', zorder=5)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

def compute_loo(trace):
    """
    Compute exact LOO (leave-one-out cross-validation).
    """

    loo = az.loo(trace, pointwise=False)

    return loo.elpd_loo, loo.p_loo, loo

def compare_models_smc(results):
    """
    Compare models fitted with fit_model_smc.

    Parameters
    ----------
    results : dict[str, (trace, log_Z)]
        e.g. {"linear": (trace_lin, logZ_lin), "sigmoid": (trace_sig, logZ_sig)}

    Returns
    -------
    evidence_df : DataFrame  — models ranked by log Z
    bf_matrix   : DataFrame  — pairwise log10 Bayes factors
    best_model  : str
    """
    log_Z_values = {name: logZ for name, (_, logZ) in results.items()}

    # ── Evidence table ───────────────────────────────────────────────────────
    evidence_df = (
        pd.DataFrame([{"model": k, "log_Z": v} for k, v in log_Z_values.items()])
        .sort_values("log_Z", ascending=False)
        .reset_index(drop=True)
    )
    evidence_df.insert(0, "rank", evidence_df.index + 1)

    # ── Pairwise log10 Bayes factors ─────────────────────────────────────────
    names = list(log_Z_values)
    bf_matrix = pd.DataFrame(index=names, columns=names, dtype=float)

    for m1 in names:
        for m2 in names:
            log10_BF = (log_Z_values[m1] - log_Z_values[m2]) / np.log(10)
            bf_matrix.loc[m1, m2] = round(log10_BF, 3)

    best_model = max(log_Z_values, key=log_Z_values.get)

    # ── Print ────────────────────────────────────────────────────────────────
    print("=" * 55)
    print("  MODEL EVIDENCE SUMMARY  (SMC log Z)")
    print("=" * 55)
    print(evidence_df.to_string(index=False))
    print()
    print("Pairwise log₁₀ BF  [row vs col = log₁₀(Z_row / Z_col)]")
    print(bf_matrix.to_string())
    print()
    print(f"  Best model : {best_model}")
    print(f"  log Z      : {log_Z_values[best_model]:.2f}")
    print("=" * 55)

    return evidence_df, bf_matrix, best_model

