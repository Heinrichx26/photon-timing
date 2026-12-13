import argparse
import csv
import json
from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from crossover import ROOT, WIDTH, initial, network, words
from local_information import Scores


def grid_times(left, right):
    return np.array([0., left, left+1., left+1.+right])


def parity_map(parameters, gaps):
    model = network(initial(parameters['p_high'], 0.), 1/16)
    low, high = parameters['E_low'], parameters['E_high']
    parity = np.array([(-1)**sum(word) for word in product((0, 1), repeat=4)])
    laws = np.array([[words(model, grid_times(left,right),low,high,WIDTH).ravel()
                      for left in gaps] for right in gaps])
    reflected = laws.transpose(1,0,2).reshape(len(gaps),len(gaps),2,2,2,2).transpose(0,1,5,4,3,2).reshape(laws.shape)
    response = (laws-reflected) @ parity/2
    error = abs(abs(response)-abs(laws-reflected).sum(axis=2)/2).max()
    assert error < 1.e-13 and abs(response+response.T).max()<1.e-13
    assert abs(response.diagonal()).max() < 1.e-13 and response.max() > 1.e-8
    oriented = response[np.triu_indices(len(gaps),1)]
    assert np.all(oriented*oriented[0]>0)
    return response, float(error)


def small_shifts(scores, mode):
    offsets = 2.**-np.arange(3,7 if mode=='smoke' else 13)
    weights = np.array([(-1)**sum(word) for word in product((0,1), repeat=4)])
    information, efficiencies = [], []
    for offset in offsets:
        probabilities, derivative = scores.law_and_score(grid_times(1-offset,1+offset))
        slope = derivative @ weights
        assert np.max(abs(derivative-slope*weights/16)) < 1.e-13
        exact = np.sum(derivative**2/probabilities)
        efficiency = 256/np.sum(1/probabilities)
        assert np.isclose(slope**2/efficiency,exact,rtol=1.e-6,atol=0.)
        information.append(float(exact))
        efficiencies.append(float(efficiency))
    ratios = np.array(information[:-1])/np.array(information[1:])
    assert abs(ratios[-1]-4.) < .01
    return dict(offsets=offsets.tolist(),information=information,ratios=ratios.tolist(),
                parity_efficiency=efficiencies)


def run(mode):
    with (ROOT/'data/chung_table1.csv').open(encoding='utf8') as handle:
        rows = [{name:float(value) for name,value in row.items()} for row in csv.DictReader(handle)]
    gaps = np.linspace(.125,1.875,9 if mode=='smoke' else 71)
    response, residual = parity_map(rows[2],gaps)
    shifts = np.linspace(0,.875,5 if mode=='smoke' else 71)
    profiles = []
    for row in rows:
        scores = Scores(row,0.)
        times = [grid_times(1-shift,1+shift) for shift in shifts]
        conditional = np.array([scores.info(sample) for sample in times])
        assert conditional[0] < 1.e-24 and conditional[1:].min() > 1.e-18
        assert scores.check(times[-1]) < 1.e-11
        profiles.append(dict(concentration=row['denaturant_M'],conditional=conditional.tolist(),
                             local=small_shifts(scores,mode)))
    result = dict(gaps=gaps.tolist(),parity=response.tolist(),residual=residual,
                  shifts=shifts.tolist(),profiles=profiles)
    print('spacing',response.shape,residual,response.min(),response.max(),
          [max(entry['conditional']) for entry in profiles])
    print('halving ratios', [entry['local']['ratios'][-1] for entry in profiles])
    (ROOT/f'results/spacing_{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    with threadpool_limits(limits=1):
        run(parser.parse_args().mode)
