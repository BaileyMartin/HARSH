import numpy as np
import os
import tempfile
os.environ['PYTENSOR_FLAGS'] = f'compiledir={tempfile.mkdtemp(prefix="pytensor_")}'
import pymc as pm
import arviz as az
import matplotlib.pyplot as plt
import pandas as pd
import json
from scipy.stats import spearmanr
import pytensor.tensor as pt

# os.environ['PYTENSOR_FLAGS'] = 'compiledir=/tmp/pytensor_fresh'

# ----------------
# Functions to Fit
# ----------------

def sigmoid(x, gamma, s, t):
    '''Numpy version — for plotting and corrections outside PyMC.'''
    exponent = np.clip((x - s) / t, -500, 500)
    return gamma * (1 + np.exp(exponent))**(-1) - gamma/2

def sigmoid_pymc(x, gamma, s, t):
    '''Sigmoid — works for both numpy and PyTensor.'''
    try:
        exponent = pm.math.clip((x - s) / t, -500, 500)
        return gamma * (1 + pm.math.exp(exponent))**(-1) - gamma/2
    except Exception:
        exponent = np.clip((x - s) / t, -500, 500)
        return gamma * (1 + np.exp(exponent))**(-1) - gamma/2


def step(x, gamma, s, t):
    '''Numpy version — for plotting and corrections outside PyMC.'''
    exponent = np.clip((x - s) / t, -500, 500)
    return gamma * (1 + np.exp(exponent))**(-1) - gamma/2

def step_pymc(x, gamma, s, t):
    '''PyTensor version — for use inside PyMC model context only.'''
    exponent = pm.math.clip((x - s) / t, -500, 500)
    return gamma * (1 + pm.math.exp(exponent))**(-1) - gamma/2

# def step(x, gamma, s):
#     '''
#     Approximate sharp step function using tiny sigmoid width
#     '''
#     return gamma * (1 + np.exp((x - s)/1e-2))**(-1) - gamma/2

def linear(x, m, x0):
    '''
    Linear function.
    '''
    return m * (x - x0)

def linear_centred(x, m):
    '''
    Linear function.
    '''
    return m * x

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
def trim_chains(trace, log_Z_per_chain, n_trim=1):
    """
    Remove chains with the largest and smallest log Z values,
    returning a trimmed trace and robust log Z estimate.

    Parameters
    ----------
    trace           : InferenceData — full trace with all chains
    log_Z_per_chain : array — log Z value per chain
    n_trim          : int — number of chains to remove from each end (default 1)

    Returns
    -------
    trimmed_trace   : InferenceData — trace with outlier chains removed
    log_Z_trimmed   : float — mean log Z of remaining chains
    log_Z_std       : float — std of remaining chains
    kept_chains     : array — indices of retained chains
    """
    log_Z_arr   = np.array(log_Z_per_chain)
    n_chains    = len(log_Z_arr)

    # Sort by log Z and identify chains to remove
    sorted_idx  = np.argsort(log_Z_arr)
    remove_idx  = set(sorted_idx[:n_trim]) | set(sorted_idx[-n_trim:])
    kept_chains = np.array([i for i in range(n_chains) if i not in remove_idx])

    # print(f"All chain log Z values: {np.round(log_Z_arr, 3)}")
    # print(f"Removed chains (indices): {sorted(remove_idx)}")
    # print(f"  Lowest:  chain {sorted_idx[0]} (log Z = {log_Z_arr[sorted_idx[0]]:.3f})")
    # print(f"  Highest: chain {sorted_idx[-1]} (log Z = {log_Z_arr[sorted_idx[-1]]:.3f})")
    # print(f"Kept chains: {kept_chains}")

    # Trim the posterior
    trimmed_posterior = trace.posterior.isel(chain=kept_chains)
    trimmed_trace     = az.InferenceData(posterior=trimmed_posterior)

    log_Z_kept    = log_Z_arr[kept_chains]
    log_Z_trimmed = float(np.mean(log_Z_kept))
    log_Z_std     = float(np.std(log_Z_kept))

    # print(f"\nlog Z (all chains):     {np.mean(log_Z_arr):.3f} ± {np.std(log_Z_arr):.3f}")
    # print(f"log Z (trimmed chains): {log_Z_trimmed:.3f} ± {log_Z_std:.3f}")

    return trimmed_trace, log_Z_trimmed, log_Z_std, kept_chains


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


def fit_model_smc(x, y, x_err, y_err, draws=4000, chains=4, funct='linear',
                  step_cut=None, correlation_threshold=0.01):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    y_scale = float(np.std(y))
    y_mean  = float(np.mean(y))

    # --- All other models use the full hierarchical structure ---
    r_spearman, _ = spearmanr(x, y)
    t_scale = float(np.std(x)) * 1e-3

    with pm.Model():
        mu_x    = pm.Normal("mu_x",    mu=float(np.mean(x)), sigma=float(np.std(x)))
        sigma_x = pm.HalfNormal("sigma_x", sigma=float(np.std(x)))

        x_true_offset = pm.Normal("x_true_offset", mu=0, sigma=1, shape=len(x))
        x_true = mu_x + sigma_x * x_true_offset
        # x_centred = x_true - mu_x

        x_low   = float(np.percentile(x, 5))
        x_high  = float(np.percentile(x, 95))
        x_scale = float(np.std(x))

        if funct == 'null':
            mu_model = 0.0

        elif funct == 'linear':
            gamma_scale = y_scale / x_scale
            gamma    = pm.Normal("gamma", mu=0, sigma=gamma_scale)
            x0       = pm.Normal("x0", mu=float(np.median(x)), sigma=x_scale)
            # mu_model = linear_centred(x_centred, gamma)
            mu_model = linear(x_true, gamma, x0)

        elif funct == 'step':
            gamma    = pm.Normal("gamma", mu=0, sigma=y_scale)
            s        = pm.TruncatedNormal("s", mu=float(np.median(x)),
                                           sigma=2*x_scale,
                                           lower=x_low, upper=x_high)
            mu_model = step_pymc(x_true, gamma, s, t=t_scale)

        elif funct == 'fixed_step':
            gamma    = pm.Normal("gamma", mu=0, sigma=y_scale)
            mu_model = fixed_step(x_true, gamma, t=t_scale, s=step_cut)

        elif funct == 'sigmoid':
            gamma    = pm.Normal("gamma", mu=0, sigma=y_scale)
            s        = pm.TruncatedNormal("s", mu=float(np.median(x)),
                                           sigma=2*x_scale,
                                           lower=x_low, upper=x_high)
            t        = pm.TruncatedNormal("t", mu=x_scale, sigma=2*x_scale,
                                           lower=t_scale)
            mu_model = sigmoid_pymc(x_true, gamma, s, t)

        else:
            raise ValueError("Invalid model type.")

        sigma_int = pm.HalfNormal("sigma_int", sigma=y_scale)
        sigma_tot = pm.math.sqrt(y_err**2 + sigma_int**2)

        pm.Normal("y_obs", mu=mu_model, sigma=sigma_tot, observed=y)
        pm.Normal("x_obs", mu=x_true,  sigma=x_err,     observed=x)

        trace = pm.sample_smc(
            draws=draws, chains=chains,
            kernel=pm.smc.kernels.MH,
            correlation_threshold=correlation_threshold,
            return_inferencedata=True,
            compute_convergence_checks=False
        )

    # --- log Z extraction ---
    log_Z_raw = trace.sample_stats["log_marginal_likelihood"].values
    raw_obj   = np.array(log_Z_raw, dtype=object)

    if raw_obj.ndim == 2 and not isinstance(raw_obj.flat[0], list):
        chains_iter = raw_obj
    elif raw_obj.ndim == 2 and isinstance(raw_obj.flat[0], list):
        chains_iter = raw_obj.flatten()
    elif raw_obj.ndim == 1:
        chains_iter = raw_obj[np.newaxis, :]
    else:
        chains_iter = raw_obj

    log_Z_per_chain = []
    for i, chain in enumerate(chains_iter):
        valid = extract_all_valid(chain)
        if len(valid) == 0:
            raise ValueError(f"Chain {i}: all log_Z values are NaN — SMC failed.")
        log_Z_per_chain.append(valid[-1])

    log_Z_per_chain = np.array(log_Z_per_chain)

    if chains >= 6:
        trace, log_Z, log_Z_err, _ = trim_chains(trace, log_Z_per_chain, n_trim=1)
    else:
        log_Z     = float(np.mean(log_Z_per_chain))
        log_Z_err = float(np.std(log_Z_per_chain))

    return trace, log_Z, log_Z_err

def fit_model_smc_multilinear(dataset, props, y_col, y_err_col,
                               draws=4000, chains=8,
                               correlation_threshold=0.01):
    """
    Fit a linear combination of multiple host properties to Hubble residuals.

    Model: Delta_mu = sum_i gamma_i * (x_true_i - x0_i)

    Parameters
    ----------
    dataset    : DataFrame — full combined sample
    props      : list of str — property column names to combine
    y_col      : str — Hubble residual column name
    y_err_col  : str — Hubble residual uncertainty column name

    Returns
    -------
    trace, log_Z, log_Z_err, good_data
    """

    if len(dataset) < 10:
        raise ValueError(f"Too few objects ({len(dataset)}) after cuts for {props}")

    y     = np.asarray(dataset[y_col],     dtype=float)
    y_err = np.asarray(dataset[y_err_col], dtype=float)

    # Prepare x arrays
    x_list     = [np.asarray(dataset[p],         dtype=float) for p in props]
    x_err_list = [np.asarray(dataset[p+'_err'],  dtype=float) for p in props]

    n_objects    = len(y)
    n_properties = len(props)
    y_scale      = float(np.std(y))

    with pm.Model():

        mu_model = 0.0

        for k, (prop, x, x_err) in enumerate(zip(props, x_list, x_err_list)):

            x_mean  = float(np.mean(x))
            x_std   = float(np.std(x))
            x_low   = float(np.percentile(x, 5))
            x_high  = float(np.percentile(x, 95))
            x_scale = x_std

            # Hierarchical x_true for this property
            mu_x_k    = pm.Normal(f"mu_x_{prop}",
                                   mu=x_mean, sigma=x_std)
            sigma_x_k = pm.HalfNormal(f"sigma_x_{prop}",
                                       sigma=x_std)
            offset_k  = pm.Normal(f"x_true_offset_{prop}",
                                   mu=0, sigma=1, shape=n_objects)
            x_true_k  = mu_x_k + sigma_x_k * offset_k

            # Slope for this property
            gamma_scale_k = y_scale / x_scale
            gamma_k = pm.Normal(f"gamma_{prop}", mu=0, sigma=gamma_scale_k)

            # Fitted pivot point
            x0_k = pm.Normal(f"x0_{prop}", mu=x_mean, sigma=x_scale)

            # Add contribution
            mu_model = mu_model + linear(x_true_k, gamma_k, x0_k)

            # x_obs likelihood
            pm.Normal(f"x_obs_{prop}", mu=x_true_k, sigma=x_err, observed=x)

        sigma_int = pm.HalfNormal("sigma_int", sigma=y_scale)
        sigma_tot = pm.math.sqrt(y_err**2 + sigma_int**2)
        pm.Normal("y_obs", mu=mu_model, sigma=sigma_tot, observed=y)

        trace = pm.sample_smc(
            draws=draws, chains=chains,
            kernel=pm.smc.kernels.MH,
            correlation_threshold=correlation_threshold,
            return_inferencedata=True,
            compute_convergence_checks=False
        )

    # log Z extraction
    log_Z_raw = trace.sample_stats["log_marginal_likelihood"].values
    raw_obj   = np.array(log_Z_raw, dtype=object)

    if raw_obj.ndim == 2 and not isinstance(raw_obj.flat[0], list):
        chains_iter = raw_obj
    elif raw_obj.ndim == 2 and isinstance(raw_obj.flat[0], list):
        chains_iter = raw_obj.flatten()
    elif raw_obj.ndim == 1:
        chains_iter = raw_obj[np.newaxis, :]
    else:
        chains_iter = raw_obj

    log_Z_per_chain = []
    for i, chain in enumerate(chains_iter):
        valid = extract_all_valid(chain)
        if len(valid) == 0:
            raise ValueError(f"Chain {i}: all log_Z values are NaN — SMC failed.")
        log_Z_per_chain.append(valid[-1])

    log_Z_per_chain = np.array(log_Z_per_chain)

    if chains >= 6:
        trace, log_Z, log_Z_err, _ = trim_chains(
            trace, log_Z_per_chain, n_trim=1
        )
    else:
        log_Z     = float(np.mean(log_Z_per_chain))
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

    t_scale = np.std(x)*1e-3

    plt.figure(figsize=(8, 6))
    plt.errorbar(x, y, xerr=x_err, yerr=y_err, fmt='o', alpha=0.5)

    # --------------------------------------------------------
    # Draw posterior samples
    # --------------------------------------------------------

    n_total = len(posterior["sigma_int"].values.flatten())

    idx = np.random.choice(n_total, min(n_draws, n_total), replace=False)

    y_lines = []

    if funct == 'linear':
        gamma_fit, _, _ = bestfit(trace)['gamma']
        x0_fit, _, _ = bestfit(trace)['x0']
        y_med = linear(x_grid, gamma_fit, x0_fit)
        gamma = posterior["gamma"].values.flatten()
        x0 = posterior["x0"].values.flatten()

        for i in idx:
            y_model = linear(x_grid, gamma[i], x0[i])
            y_lines.append(y_model)
        
        
        
    
    elif funct == 'step':
        gamma_fit, _, _ = bestfit(trace)['gamma']
        s_fit, _, _ = bestfit(trace)['s']
        y_med = step(x_grid, gamma_fit, s_fit, t=t_scale)
        gamma = posterior["gamma"].values.flatten()
        s = posterior["s"].values.flatten()


        for i in idx:
            y_model = step(x_grid, gamma[i], s[i], t=t_scale)
            # y_model = step(x_grid, gamma[i], s[i])

            y_lines.append(y_model)

    elif funct == 'fixed_step':
        gamma_fit, _, _ = bestfit(trace)['gamma']
        y_med = fixed_step(x_grid, gamma_fit, s=step_cut, t=t_scale)
        gamma = posterior["gamma"].values.flatten()

        for i in idx:
            y_model = fixed_step(x_grid, gamma[i], s=step_cut, t=t_scale)
            y_lines.append(y_model)

    elif funct == 'sigmoid':
        gamma_fit, _, _ = bestfit(trace)['gamma']
        s_fit, _, _ = bestfit(trace)['s']
        t_fit, _, _ = bestfit(trace)['t']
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