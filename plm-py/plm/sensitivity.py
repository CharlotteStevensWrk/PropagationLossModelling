"""
Module: sensitivity
Description: Polynomial chaos expansion surrogate fitting via chaospy and Sobol sensitivity index computation via SALib.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class ParamBound:
    name: str
    low: float
    high: float
    unit: str = ""


@dataclass
class ParameterSpace:
    params: List[ParamBound]

    @property
    def n_params(self):
        return len(self.params)

    @property
    def names(self):
        return [p.name for p in self.params]

    @property
    def bounds(self):
        return [(p.low, p.high) for p in self.params]


ELEPHANT_ISLAND_PARAMS = ParameterSpace(params=[
    ParamBound("delta_T", -2.0, 2.0, "\u00b0C"),
    ParamBound("delta_S", -0.5, 0.5, "PSU"),
    ParamBound("z_source", 1.0, 100.0, "m"),
    ParamBound("seabed_scale", 0.85, 1.15, ""),
    ParamBound("wind_scale", 0.5, 2.0, ""),
    ParamBound("ice_bias", -0.15, 0.15, ""),
])


def generate_lhs_samples(space: ParameterSpace, n_samples: int = 32,
                         seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = space.n_params
    samples = np.zeros((n_samples, n))
    for j in range(n):
        perm = rng.permutation(n_samples)
        for i in range(n_samples):
            samples[perm[i], j] = (i + rng.uniform()) / n_samples
    for j in range(n):
        lo, hi = space.bounds[j]
        samples[:, j] = lo + samples[:, j] * (hi - lo)
    return samples


def glq_frequencies(event_type, n_nodes: int = 3,
                    freq_cap: float = None) -> np.ndarray:
    from .types import EVENT_BANDWIDTHS
    f_low, f_high = EVENT_BANDWIDTHS[event_type]
    if freq_cap is not None:
        f_high = min(f_high, freq_cap)
        f_low = min(f_low, f_high)
    nodes, _ = np.polynomial.legendre.leggauss(n_nodes)
    log_low, log_high = np.log(f_low), np.log(f_high)
    log_freqs = 0.5 * (log_high - log_low) * nodes + 0.5 * (log_high + log_low)
    return np.sort(np.exp(log_freqs))


def glq_frequencies_and_weights(event_type, n_nodes: int = 3,
                                freq_cap: float = None):
    from .types import EVENT_BANDWIDTHS
    f_low, f_high = EVENT_BANDWIDTHS[event_type]
    if freq_cap is not None:
        f_high = min(f_high, freq_cap)
        f_low = min(f_low, f_high)
    nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
    log_low, log_high = np.log(f_low), np.log(f_high)
    log_freqs = 0.5 * (log_high - log_low) * nodes + 0.5 * (log_high + log_low)
    scaled_weights = weights * 0.5 * (log_high - log_low)
    order = np.argsort(log_freqs)
    return np.exp(log_freqs[order]), scaled_weights[order]


def broadband_frequencies(event_type, n_freqs: int = 8,
                          freq_cap: float = None) -> np.ndarray:
    from .types import EVENT_BANDWIDTHS
    f_low, f_high = EVENT_BANDWIDTHS[event_type]
    if freq_cap is not None:
        f_high = min(f_high, freq_cap)
        f_low = min(f_low, f_high)
    return np.geomspace(f_low, f_high, n_freqs)


def fit_pce_surrogate(samples: np.ndarray, responses: np.ndarray,
                      space: ParameterSpace, order: int = 3):
    import chaospy
    distributions = []
    for p in space.params:
        distributions.append(chaospy.Uniform(p.low, p.high))
    joint = chaospy.J(*distributions)
    expansion = chaospy.generate_expansion(order, joint)
    surrogate = chaospy.fit_regression(expansion, samples.T, responses)
    return surrogate, joint


def evaluate_pce(surrogate, params: np.ndarray) -> float:
    import chaospy
    val = surrogate(*params)
    return float(val)


def fit_bearing_surrogates(training_data: dict,
                           space: ParameterSpace,
                           order: int = 3) -> dict:
    surrogates = {}
    for bearing in sorted(training_data.keys()):
        surrogates[bearing] = {}
        freq_data = training_data[bearing]
        for freq in sorted(freq_data.keys()):
            samples, responses = freq_data[freq]
            try:
                surr, joint = fit_pce_surrogate(samples, responses, space, order)
                surrogates[bearing][freq] = (surr, joint)
            except Exception:
                surrogates[bearing][freq] = None
    return surrogates


def sobol_from_surrogates(surrogates: dict, space: ParameterSpace,
                          n_mc: int = 1024) -> dict:
    from SALib.sample import saltelli
    from SALib.analyze import sobol

    problem = {
        "num_vars": space.n_params,
        "names": space.names,
        "bounds": space.bounds,
    }

    param_values = saltelli.sample(problem, n_mc, calc_second_order=False)
    results = {}

    for bearing in sorted(surrogates.keys()):
        results[bearing] = {}
        for freq in sorted(surrogates[bearing].keys()):
            entry = surrogates[bearing][freq]
            if entry is None:
                continue
            surr, joint = entry
            y = np.zeros(len(param_values))
            for i, pv in enumerate(param_values):
                y[i] = evaluate_pce(surr, pv)
            si = sobol.analyze(problem, y, calc_second_order=False)
            results[bearing][freq] = {
                "S1": si["S1"].copy(),
                "ST": si["ST"].copy(),
                "S1_conf": si["S1_conf"].copy(),
                "ST_conf": si["ST_conf"].copy(),
                "names": space.names,
            }

    return results


def build_training_data_from_runs(pe_results: list,
                                  samples: np.ndarray) -> dict:
    training = {}
    for idx, result in enumerate(pe_results):
        planview = result["planview_tl"]
        freq = result["freq"]
        ranges = result["ranges"]
        ntheta = planview.shape[1]

        ir_mid = len(ranges) // 2

        for itheta in range(ntheta):
            bearing = itheta
            if bearing not in training:
                training[bearing] = {}
            if freq not in training[bearing]:
                training[bearing][freq] = ([], [])
            training[bearing][freq][0].append(samples[idx])
            training[bearing][freq][1].append(planview[ir_mid, itheta])

    for bearing in training:
        for freq in training[bearing]:
            s_list, r_list = training[bearing][freq]
            training[bearing][freq] = (
                np.array(s_list), np.array(r_list))

    return training


def serialise_surrogates(surrogates: dict, sobol_results: dict,
                         filepath: str):
    import pickle
    with open(filepath, "wb") as f:
        pickle.dump({"surrogates": surrogates, "sobol": sobol_results}, f)


def load_surrogates(filepath: str) -> Tuple[dict, dict]:
    import pickle
    with open(filepath, "rb") as f:
        data = pickle.load(f)
    return data["surrogates"], data["sobol"]
