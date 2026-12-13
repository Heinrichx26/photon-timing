import argparse
import csv
import json
from itertools import product, combinations
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]


def word_law(initial, generators, acceptor):
    rows = initial[None, :]
    for step in [None, *generators]:
        if step is not None:
            rows = rows @ step
        rows = (rows[:, None, :] * np.stack((1 - acceptor, acceptor))).reshape(-1, initial.size)
    return rows.sum(axis=1)


def model(occupation, flow):
    cyclic = np.roll(np.eye(3), 1, axis=1)
    rates = np.array([.25, 1., 4.])
    hidden = (cyclic + cyclic.T) / 2 - np.eye(3) + flow * (cyclic - cyclic.T) / 2
    toggle = np.array([[-occupation, occupation], [1 - occupation, occupation - 1]])
    dynamics = np.kron(hidden, np.eye(2)) + np.kron(np.diag(rates), toggle)
    stationary = np.tile([1 - occupation, occupation], 3) / 3
    return dynamics, stationary, hidden, rates


def check(parameters, flow, lags, blink_speed):
    occupation = parameters['p_high']
    bright = parameters['p_bright']
    low = parameters['E_low']
    contrast = parameters['E_high'] - low
    dynamics, stationary, hidden, rates = model(occupation, flow)
    on_off = blink_speed * np.array([[-bright, bright], [1-bright, bright-1]])
    joint = np.kron(dynamics, np.eye(2)) + np.kron(np.eye(6), on_off)
    law = np.kron(stationary, [1-bright, bright])
    visible = np.tile([0., 1.], 3)
    emission = np.kron(low + contrast * visible, [0., 1.])
    assert np.max(abs(law @ joint)) < 1.e-11
    sample = np.cumsum([0., *lags])
    residual = 0.
    for order in (2, 3, 4):
        for subset in combinations(sample, order):
            gaps = np.diff(subset)
            kernels = [expm(joint * gap) for gap in gaps]
            forward = word_law(law, kernels, emission)
            backward = word_law(law, kernels[::-1], emission).reshape((2,)*order).T.ravel()
            if order < 4:
                residual = max(residual, abs(forward - backward).max())
    latent = [expm(dynamics * gap) for gap in lags]
    delta = word_law(stationary, latent, visible) - word_law(stationary, latent[::-1], visible).reshape((2,)*4).T.ravel()
    transfer = contrast**4 * bright * np.prod(bright + (1 - bright) * np.exp(-blink_speed * np.array(lags)))
    residual = max(residual, np.max(abs(forward - backward - transfer * delta)))
    odd = hidden - np.diag(rates)
    first, middle, last = [expm(odd * gap) for gap in lags]
    center = expm(hidden * lags[1])
    prediction = (occupation * (1-occupation))**2 * (first @ center @ last - last @ center @ first).sum() / 3
    residual = max(residual, abs(prediction - delta[-1]))
    parity = np.array([(-1)**sum(word) for word in product((0, 1), repeat=4)])
    residual = max(residual, abs(abs(parity @ (forward - backward)) - abs(forward - backward).sum())/2)
    assert residual < 3.e-12 and forward.min() > 0
    return float(residual), float(abs(delta).sum()/2), float(abs(forward-backward).sum()/2)


def timing_mask():
    offsets = np.array([0, 20, 50, 100, 130, 150])
    left = 500 * 2**np.arange(len(offsets))
    right = offsets - left
    masks = [np.sort((left[:, None] + sign * right).ravel()) for sign in [1, -1]]
    differences = [np.sort(np.subtract.outer(mask, mask).ravel()) for mask in masks]
    assert np.array_equal(*differences)
    frequencies = np.linspace(0, 1, 501)
    powers = [abs(np.exp(2j*np.pi*frequencies[:, None]*mask/100).sum(axis=1))**2 for mask in masks]
    assert np.max(abs(powers[0]-powers[1])) < 1.e-8
    counts = [[len(group) for group in np.split(mask, np.where(np.diff(mask)>200)[0]+1)] for mask in masks]
    assert sorted(counts[0]) == [1]*30+[6] and sorted(counts[1]) == [1]*6+[2]*15
    return {'times': [(mask/100).tolist() for mask in masks], 'group_sizes': counts,
            'frequencies': frequencies.tolist(), 'power': [power.tolist() for power in powers]}


def run(mode):
    with (ROOT/'data/chung_table1.csv').open(encoding='utf-8-sig') as handle:
        inputs = [{name: float(value) for name, value in row.items()} for row in csv.DictReader(handle)]
    rows = []
    examples = []
    settings = [(.5, (.2, .3, 1.), 1.)] if mode == 'smoke' else list(product(
        [-.8, -.2, 0., .2, .8], [(.2, .3, 1.), (.1, 1., .7), (.5, .4, .5)], [.01, 1., 100.]))
    for entry in inputs[2:3] if mode == 'smoke' else inputs:
        contrast = entry['E_high'] - entry['E_low']
        bright = entry['p_bright']
        row = dict(entry, fast_limit=(contrast*bright)**4, slow_limit=contrast**4*bright,
                   relaxation_us=1000 / entry['relaxation_per_ms'])
        rows.append(row)
        for flow, lags, speed in settings:
            error, latent, colors = check(entry, flow, lags, speed)
            if flow == 0 or lags[0] == lags[2]:
                assert colors < 1.e-12
            else:
                assert colors > 1.e-10 and row['fast_limit'] <= colors/latent <= row['slow_limit']
            examples.append(dict(concentration=entry['denaturant_M'], flow=flow, lags=lags,
                                 speed=speed, error=error, latent=latent, colors=colors))
    answer = dict(calibrations=rows, checks=examples, masks=timing_mask())
    (ROOT/'results').mkdir(exist_ok=True)
    (ROOT/f'results/photon_transfer_{mode}.json').write_text(json.dumps(answer, indent=2, allow_nan=False),encoding='utf-8')
    print(len(examples), max(item['error'] for item in examples), [(row['fast_limit'], row['slow_limit']) for row in rows])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    with threadpool_limits(limits=1):
        run(parser.parse_args().mode)
