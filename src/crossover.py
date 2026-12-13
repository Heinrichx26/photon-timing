import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import expm, expm_frechet, eig, eigh, qr
from scipy.optimize import least_squares
from scipy.special import expit, logit, softmax
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
EDGES = [(0, 1), (1, 2), (2, 0)]
OBS = np.tile([0., 1.], 3)
GATES = np.array([0., .25, 1., 3.])
WIDTH = 1/16


def initial(population, tilt):
    return np.r_[0., 0., np.log([.08, .17, .28]), np.log([.25, 1., 4.]),
                 logit(population)+tilt*np.array([-1., 0., 1.])]


def network(values, drive):
    stationary = softmax(np.r_[values[:2], 0.])
    weights = np.exp(values[2:5])/3
    flips = np.exp(values[5:8])
    occ = expit(values[8:])
    probability = stationary @ occ
    layer = np.array([1-probability, probability])
    law = (stationary[:, None]*np.column_stack((1-occ, occ))).ravel()
    flow = np.zeros((6, 6))
    current = drive*min(weights)
    for edge, (left, right) in enumerate(EDGES):
        for value in (0, 1):
            row, col = 2*left+value, 2*right+value
            flow[row, col] = layer[value]*(weights[edge]+current)
            flow[col, row] = layer[value]*(weights[edge]-current)
    for index in range(3):
        row = 2*index
        flow[row, row+1] = flow[row+1, row] = stationary[index]*flips[index]*occ[index]*(1-occ[index])
    generator = flow/law[:, None]
    generator -= np.diag(generator.sum(axis=1))
    assert np.max(abs(law @ generator)) < 2.e-14
    sigma = float(np.sum(2*current*np.log((weights+current)/(weights-current))))
    return law, generator, sigma


def coordinates(values, drive, reference=None):
    law, generator, _ = network(values, drive)
    root = np.sqrt(law)
    symmetric = root[:, None]*generator/root[None, :]
    if drive == 0:
        eigenvalues, basis = eigh(symmetric)
    else:
        spectrum, vectors = eig(symmetric)
        assert np.max(abs(spectrum.imag)) < 1.e-12
        order = np.argsort(spectrum.real)
        eigenvalues, basis = spectrum.real[order], vectors.real[:, order]
    if reference is None:
        return basis
    signs = np.sign((reference*basis).sum(axis=0))
    assert np.min(abs((reference*basis).sum(axis=0))) > .8
    basis = basis*signs
    amplitude = (root*OBS) @ basis
    if drive:
        other = np.linalg.solve(basis,root*OBS)
        products = amplitude[:-1]*other[:-1]
        assert min(products) > -1.e-20
        amplitude[:-1] = np.sign(amplitude[:-1])*np.sqrt(np.maximum(0.,products))
    return np.r_[law @ OBS, eigenvalues[:-1], amplitude[1:-1]]


def reversible(values, drive):
    basis = coordinates(values,0.)
    target = coordinates(values,drive,basis)
    def difference(candidate):
        return coordinates(candidate,0.,basis)-target
    step = 1.e-5
    jacobian = np.array([(difference(values+step*delta)-difference(values-step*delta))/(2*step)
                         for delta in np.eye(len(values))]).T
    columns = qr(jacobian,pivoting=True)[2][:len(target)]
    def unpack(active):
        parameters = values.copy()
        parameters[columns] = active
        return parameters
    fit = least_squares(lambda active:difference(unpack(active)),values[columns],method='lm',
                        gtol=2.e-14,ftol=1.e-14,xtol=1.e-14,max_nfev=600)
    assert np.max(abs(fit.fun)) < 2.e-11
    return network(unpack(fit.x),0.), float(np.linalg.svd(fit.jac,compute_uv=False)[-1])


def gate_kernel(generator, width):
    return expm_frechet(generator*width,np.diag(OBS),compute_expm=False)


def words(model, times, low, high, width=WIDTH):
    law, generator, _ = model
    assert min(np.diff(times)) >= width
    acceptor = low*expm(width*generator)+(high-low)*gate_kernel(generator,width)
    donor = expm(width*generator)-acceptor
    emissions = np.stack([donor,acceptor])
    rows = law[None, :]
    for idx, time in enumerate(times):
        if idx:
            rows = rows @ expm(generator*(time-times[idx-1]-width))
        rows = np.einsum('ij,bjk->ibk',rows,emissions).reshape(-1,6)
    probabilities = rows.sum(axis=1)
    assert probabilities.min() > 0 and abs(probabilities.sum()-1.) < 1.e-12
    return probabilities.reshape((2,)*len(times))


def coefficients(model, match, times, low, high):
    forward = words(model,times,low,high)
    reverse = words(model,-times[::-1],low,high).T
    equilibrium = words(match,times,low,high)
    assert np.max(abs(equilibrium-words(match,-times[::-1],low,high).T)) < 1.e-12
    size = len(times)
    losses = np.zeros((size+1, 2))
    error = 0.
    for count in range(1,size+1):
        for missing in combinations(range(size),size-count):
            direct, mirror, reference = [value.sum(axis=missing) for value in (forward,reverse,equilibrium)]
            if count<=2:
                error = max(error,np.max(abs(direct-reference)),np.max(abs(mirror-reference)))
                continue
            diff = np.sqrt(direct)-np.sqrt(mirror)
            losses[count,0] += np.sum(diff**2)/4
            losses[count,1] += np.sum((np.sqrt(direct)-np.sqrt(reference))**2+(np.sqrt(mirror)-np.sqrt(reference))**2)/4
    assert error < 5.e-11
    return losses, float(error)


def evaluate(losses, chance):
    degrees = np.arange(len(losses))
    exposure = chance**degrees*(1-chance)**degrees[::-1]
    achievable, necessary = -np.log1p(-(exposure @ losses))
    return [float(achievable/2),float(2*necessary)]


def certificate(population, tilt, drive, low, high):
    values = initial(population,tilt)
    model = network(values,drive)
    match, singular = reversible(values,drive)
    losses, error = coefficients(model,match,GATES,low,high)
    if tilt==0:
        assert losses[3].max() < 1.e-20
        losses[3] = 0.
    else:
        assert losses[3].min() > 1.e-24
    assert losses[4].min() > 1.e-24
    return dict(tilt=tilt,drive=drive,sigma=model[2],low=low,high=high,coeff=losses.tolist(),
                pair_error=error, fit_singular=singular, rates=[dict(chance=2.**(-power),
                bounds=evaluate(losses,2.**(-power))) for power in range(1,31)])


def bounds_summary(sample):
    bounds = np.array([row['bounds'] for row in sample['rates']])
    slopes = np.log2(bounds[-2]/bounds[-1])
    coeff = np.array(sample['coeff'])[:,0]
    return (sample['tilt'],slopes.tolist(),float(coeff[3]/(coeff[3]+coeff[4])),bounds[0].tolist())


def ordering(calibration,model,match):
    low, high = calibration['E_low'],calibration['E_high']
    placement = np.array([[0,1,4,10,12,17],[0,1,8,11,13,17]])
    assert np.array_equal(*[np.sort(np.subtract.outer(row,row).ravel()) for row in placement])
    grids = [row*3./17 for row in placement]
    grids += [np.linspace(0,3,6)]
    rates = []
    for grid in grids:
        losses,_ = coefficients(model,match,grid,low,high)
        rates.append(evaluate(losses,.5))
    return dict(concentration=calibration['denaturant_M'],gates=[row.tolist() for row in grids],bounds=rates)


def run(mode):
    with (ROOT/'data/chung_table1.csv').open(encoding='utf8') as handle:
        calibrations = [{key:float(value) for key,value in row.items()} for row in csv.DictReader(handle)]
    sample = calibrations[2]
    center,low,high = sample['p_high'], sample['E_low'], sample['E_high']
    tilts = [0.,2.**-5] if mode=='smoke' else [0.]+[2.**-power for power in range(3,10)]
    curves = [certificate(center,tilt,1/16,low,high) for tilt in tilts]
    for curve in curves:
        print(bounds_summary(curve))
    drives, contrasts, geometry = [], [], []
    for tilt in tilts[:2]:
        for power in range(4,6 if mode=='smoke' else 10):
            drives.append(certificate(center,tilt,2.**-power,low,high))
        for power in range(0,2 if mode=='smoke' else 5):
            half = (high-low)*2.**(-power-1)
            contrasts.append(certificate(center,tilt,1/16,.5-half,.5+half))
    for calibration in calibrations[2:3] if mode=='smoke' else calibrations:
        values = initial(calibration['p_high'],0.)
        model = network(values,1/16)
        match,_ = reversible(values,1/16)
        geometry.append(ordering(calibration,model,match))
    print('geometry',geometry[len(geometry)//2]['bounds'])
    rows = curves+drives+contrasts
    print('pair residual',max(row['pair_error'] for row in rows),'minimum fit singular',min(row['fit_singular'] for row in rows))
    report = dict(curves=curves,drives=drives,contrasts=contrasts,geometry=geometry)
    (ROOT/f'results/crossover_{mode}.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    with threadpool_limits(limits=1):
        run(parser.parse_args().mode)
