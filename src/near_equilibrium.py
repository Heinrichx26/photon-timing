import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import expm, expm_frechet
from threadpoolctl import threadpool_limits

from network_sample import network

ROOT = Path(__file__).resolve().parents[1]


def moments(dynamics, rates, law, times, step):
    odd = dynamics - np.diag(2 * rates)
    kernels = [expm(time * odd) for time in times]
    incoming = np.array([law @ kernel for kernel in kernels])
    outgoing = np.array([kernel.sum(axis=1) for kernel in kernels]).T
    metric = np.linalg.solve(outgoing.T, incoming)
    bridge = incoming @ expm(step * dynamics) @ outgoing
    return odd, metric, bridge, outgoing


def match(odd, metric, law):
    root = np.sqrt(law)
    sym = (metric + metric.T) / 2 / root[:, None] / root[None, :]
    values, vectors = np.linalg.eigh(sym)
    assert min(values) > 0
    transform = ((vectors * np.sqrt(values)) @ vectors.T) * root[None, :] / root[:, None]
    raw = transform @ odd @ np.linalg.inv(transform)
    flux = (raw * law[:, None] + raw.T * law[None, :]) / 2
    matched = flux / law[:, None]
    assert matched[~np.eye(len(law), dtype=bool)].min() > 0 and matched.sum(axis=1).max() < 0
    error = max(abs(law @ expm(time * odd) @ np.ones(len(law)) - law @ expm(time * matched) @ np.ones(len(law)))
                for time in np.geomspace(1.e-4, 4, 12))
    assert error < 2.e-10
    return float(error), float(abs(matched - odd).max())


def cycles(size):
    basis = []
    for left, right in combinations(range(1, size), 2):
        cycle = np.zeros((size, size))
        for first, second in ((0, left), (left, right), (right, 0)):
            cycle[first, second] = 1
            cycle[second, first] = -1
        basis.append(cycle)
    return np.array(basis)


def sensitivity(base, rates, law, times, step, basis):
    odd, _, _, outgoing = moments(base, rates, law, times, step)
    flow = base * law[:, None]
    off = ~np.eye(len(base), dtype=bool)
    normalized = basis[:, off] * np.sqrt(2 / flow[off])
    covariance = normalized @ normalized.T
    columns = []
    middle = expm(step * base)
    for direction in basis:
        change = direction / law[:, None]
        right = np.array([expm_frechet(time * odd, time * change, compute_expm=False).sum(axis=1) for time in times]).T
        derivative = expm_frechet(step * base, step * change, compute_expm=False)
        linear = outgoing.T @ (law[:, None] * (middle @ right + derivative @ outgoing)) - right.T @ (law[:, None] * (middle @ outgoing))
        columns.append((linear - linear.T).ravel())
    jacobian = np.array(columns).T
    normalized_jacobian = np.linalg.solve(np.linalg.cholesky(covariance), jacobian.T).T
    _, singular, rotation = np.linalg.svd(normalized_jacobian, full_matrices=False)
    assert singular.min() > 1.e-9
    directions = np.linalg.solve(np.linalg.cholesky(covariance).T, rotation.T).T
    return singular, directions, jacobian


def test(random, size, amplitudes, exhaustive):
    base, rates = network(random, size, True)
    law = np.linalg.solve(base.T + np.ones_like(base), np.ones(size))
    flow = law[:, None] * base
    assert abs(flow - flow.T).max() < 1.e-13
    flow = (flow + flow.T) / 2
    base = flow / law[:, None]
    times = np.r_[0., np.geomspace(.05, 1., size - 1)]
    step = .22
    basis = cycles(size)
    singular, directions, jacobian = sensitivity(base, rates, law, times, step, basis)
    off = ~np.eye(size, dtype=bool)
    rows = []
    for position in range(len(directions)) if exhaustive else sorted({0, len(directions) - 1}):
        coefficients = directions[position]
        current = np.einsum('i,ijk->jk', coefficients, basis)
        scale = np.max(abs(current[off] / flow[off]))
        for amplitude in amplitudes:
            strength = amplitude / scale
            observed = flow + strength * current
            dynamics = observed / law[:, None]
            ratio = strength * current[off] / flow[off]
            sigma = float(np.sum(2 * strength * current[off] * np.arctanh(ratio)))
            odd, metric, bridge, outgoing = moments(dynamics, rates, law, times, step)
            assert np.allclose(metric @ odd, odd.T @ metric, atol=1.e-10)
            assert abs(metric @ np.ones(size) - law).max() < 1.e-10
            derivative = metric @ dynamics - dynamics.T @ metric
            commutator = 2 * metric * (rates[None, :] - rates[:, None])
            assert abs(derivative - commutator).max() < 1.e-9
            assert np.linalg.det(outgoing) != 0
            error, distance = match(odd, metric, law)
            asymmetry = (bridge - bridge.T).ravel()
            normalized = float(asymmetry @ asymmetry / sigma)
            relative_linear = float(np.linalg.norm(asymmetry / strength - jacobian @ coefficients) / singular[position])
            rows.append({'mode': position, 'amplitude': amplitude, 'sigma': sigma, 'four_point_norm2_over_sigma': normalized,
                         'linear_limit': float(singular[position]**2), 'relative_linear_error': relative_linear,
                         'two_point_error': error, 'reference_distance_over_sqrt_sigma': float(distance / np.sqrt(sigma))})
    return {'size': size, 'directions': len(basis), 'singular_values': singular.tolist(), 'measurements': rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['smoke', 'full'])
    mode = parser.parse_args().mode
    random = np.random.default_rng(122603)
    amplitudes = [1.e-3, 1.e-4, 1.e-5] if mode == 'smoke' else [1.e-3, 3.e-4, 1.e-4, 3.e-5, 1.e-5]
    examples = [test(random, size, amplitudes, mode == 'full') for size in (3, 4, 5) for _ in range(1 if mode == 'smoke' else 8)]
    records = [row for entry in examples for row in entry['measurements']]
    summary = {'networks': len(examples), 'cases': len(records), 'min_singular_value': min(min(entry['singular_values']) for entry in examples),
               'max_pair_error': max(row['two_point_error'] for row in records),
               'max_local_relative_error': max(row['relative_linear_error'] for row in records if row['amplitude'] == min(amplitudes)),
               'max_reference_distance_over_sqrt_sigma': max(row['reference_distance_over_sqrt_sigma'] for row in records),
               'sigma_range': [min(row['sigma'] for row in records), max(row['sigma'] for row in records)]}
    print(summary)
    assert summary['max_local_relative_error'] < .002 and all(row['four_point_norm2_over_sigma'] > 0 for row in records)
    destination = ROOT / 'results' / f'near_equilibrium_{mode}.json'
    destination.write_text(json.dumps({'seed': 122603, 'summary': summary, 'cases': examples}, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
