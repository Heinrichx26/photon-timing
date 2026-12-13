import argparse
import csv
import json

import numpy as np
from scipy.linalg import expm, sqrtm
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

from crossover import GATES, ROOT, WIDTH, initial, network, words


def make_match(center,drive):
    driven = network(initial(center,0.),drive)
    hidden = driven[1][::2,::2]+driven[1][::2,1::2]
    rates = np.array([.25,1.,4.])
    odd = hidden-np.diag(rates)
    root = np.ones(3)/np.sqrt(3.)
    basis = np.column_stack([expm(time*odd) @ root for time in (0.,.25,1.)])
    reverse = np.column_stack([expm(time*odd.T) @ root for time in (0.,.25,1.)])
    metric = np.linalg.solve(basis.T,reverse.T)
    transform = sqrtm((metric+metric.T)/2)
    symmetric = transform @ odd @ np.linalg.inv(transform)
    assert np.max(abs(symmetric-symmetric.T))<1.e-12
    symmetric = (symmetric+symmetric.T)/2
    generator = (hidden+hidden.T)/2
    skew = np.zeros((3,3))
    off = ~np.eye(3,dtype=bool)
    skew[off] = generator[off]/np.subtract.outer(rates,rates)[off]
    toggle = np.array([[-center,center],[1-center,center-1]])
    def model(angle):
        rotation = expm(angle*skew)
        new_root = rotation @ root
        projected = rotation @ symmetric @ rotation.T
        trial = projected*new_root[None,:]/new_root[:,None]
        switches = -trial.sum(axis=1)
        assert min(new_root)>0 and min(switches)>0 and min(trial[off])>0
        law = np.kron(new_root**2,[1-center,center])
        full = np.kron(trial+np.diag(switches),np.eye(2))+np.kron(np.diag(switches),toggle)
        flux = law[:,None]*full
        assert abs(flux-flux.T).max()<1.e-13
        return law,full,0.
    return driven,model


def check(calibration,drive):
    center = calibration['p_high']
    low,high = calibration['E_low'],calibration['E_high']
    driven,model = make_match(center,drive)
    times = np.arange(4.)
    goal = words(driven,times,0.,1.,WIDTH).ravel()[-1]
    def gap(angle):
        return words(model(angle),times,0.,1.,WIDTH).ravel()[-1]-goal
    step = 1.e-5
    derivative = (gap(step)-gap(-step))/(2*step)
    assert derivative < -1.e-8
    angle = brentq(gap,-.035,.035,xtol=1.e-13)
    match = model(angle)
    difference = words(driven,times,low,high)-words(match,times,low,high)
    error = float(abs(difference).max())
    aligned = words(driven,GATES,low,high)
    mirror = words(driven,-GATES[::-1],low,high).T
    signal = float(abs(aligned-mirror).sum()/2)
    assert error < 1.e-12 and (drive==0 or signal>1.e-10)
    return dict(concentration=calibration['denaturant_M'],drive=drive,angle=angle,
                derivative=derivative,max_word_error=error,shifted_distance=signal)


def run(mode):
    with (ROOT/'data/chung_table1.csv').open(encoding='utf8') as handle:
        calibrations = [{key:float(value) for key,value in row.items()} for row in csv.DictReader(handle)]
    data = [check(setting,drive) for setting in (calibrations if mode=='full' else calibrations[2:3])
            for drive in ([0.,1/16,-1/16,1/32,1/64,1/128] if mode=='full' else [0.,1/16])]
    print('mirror:',len(data),max(row['max_word_error'] for row in data),
          max(row['derivative'] for row in data),data[1])
    (ROOT/f'results/mirror_match_{mode}.json').write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    with threadpool_limits(limits=1):
        run(parser.parse_args().mode)
