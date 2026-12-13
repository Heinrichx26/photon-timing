import argparse
import csv
import json
from itertools import combinations

import numpy as np
from scipy.linalg import expm, expm_frechet
from threadpoolctl import threadpool_limits

from crossover import GATES, OBS, ROOT, WIDTH, initial, network, words


class Scores:
    def __init__(self, calibration, tilt, contrast_scale=1.):
        center = calibration['p_high']
        self.high = calibration['E_high']
        self.low = calibration['E_low']
        if contrast_scale != 1.:
            half = (self.high-self.low)*contrast_scale/2
            self.high, self.low = .5+half, .5-half
        self.values = initial(center,tilt)
        self.law, generator, _ = network(self.values,0.)
        tangent = network(self.values,.5)[1]-network(self.values,-.5)[1]
        self.block = np.block([[generator,tangent],[np.zeros_like(generator),generator]])
        timed = WIDTH*self.block
        bright = expm_frechet(timed,np.diag(np.tile(OBS,2)),compute_expm=False)
        acceptor = self.low*expm(timed)+(self.high-self.low)*bright
        self.emissions = np.stack([expm(timed)-acceptor,acceptor])
        self.kernels = {}

    def law_and_score(self, times):
        rows = np.r_[self.law,np.zeros(6)][None,:]
        for index, time in enumerate(times):
            if index:
                gap = float(time-times[index-1]-WIDTH)
                assert gap >= 0
                if gap not in self.kernels:
                    self.kernels[gap] = expm(gap*self.block)
                rows = rows @ self.kernels[gap]
            rows = np.stack([rows @ operator for operator in self.emissions],axis=1).reshape(-1,12)
        probs, deriv = rows.reshape(-1,2,6).sum(axis=2).T
        assert probs.min()>0 and abs(probs.sum()-1.) < 1.e-10 and abs(deriv.sum())<1.e-11
        return probs, deriv

    def info(self,times):
        probs,deriv = self.law_and_score(times)
        return float(np.sum(deriv**2/probs))

    def check(self,times):
        probs, deriv = self.law_and_score(times)
        step = 2.**-7
        def evaluate(drive):
            return words(network(self.values,drive),times,self.low,self.high).ravel()
        def central(delta):
            return (evaluate(delta)-evaluate(-delta))/(2*delta)
        estimate = (4*central(step/2)-central(step))/3
        mirrored, opposite = self.law_and_score(-times[::-1])
        shape = (2,)*len(times)
        assert np.max(abs(deriv+opposite.reshape(shape).T.ravel())) < 1.e-13
        assert np.max(abs(probs-mirrored.reshape(shape).T.ravel())) < 1.e-13
        error = float(np.max(abs(deriv-estimate)))
        assert error < 1.e-11
        return error


def coefficients(score,times,barrier):
    sums = np.zeros(len(times)+1)
    for count in range(1,len(times)+1):
        sums[count] = sum(score.info(times[list(keep)]) for keep in combinations(range(len(times)),count))
    zero_orders = 4 if barrier else 3
    assert max(sums[:zero_orders]) < 1.e-24
    sums[:zero_orders] = 0.
    return sums


def matched_times(separation):
    offsets = GATES[[0,2,3,1]]
    left = np.array([0.,3.,8.,12.])*separation
    right = offsets-left
    alternatives = [np.sort((left[:,None]+sign*right).ravel()) for sign in (1,-1)]
    lags = [np.sort(np.subtract.outer(times,times).ravel()) for times in alternatives]
    assert np.array_equal(*lags)
    return [times-times.min() for times in alternatives]


def compare(score,separation):
    plus,minus = matched_times(separation)
    groups = [np.split(mask,np.where(np.diff(mask)>3.)[0]+1) for mask in (plus,minus)]
    if separation>=8:
        assert [max(map(len,entry)) for entry in groups]==[4,2]
    info_plus, info_minus = score.info(plus), score.info(minus)
    core = score.info(GATES)
    assert info_plus>=core*(1-1.e-7) and info_minus>0
    return dict(separation=separation,plus=info_plus,minus=info_minus,core=core,
                ratio_bound=core/(16*info_minus),plus_times=plus.tolist(),minus_times=minus.tolist())


def run(mode):
    with (ROOT/'data/chung_table1.csv').open(encoding='utf8') as handle:
        calibrations = [{key:float(value) for key,value in row.items()} for row in csv.DictReader(handle)]
    central = calibrations[2]
    tilts = [0.,1/32] if mode=='smoke' else [0.]+[2.**-index for index in range(2,12)]
    curves = []
    for tilt in tilts:
        score = Scores(central,tilt)
        info = coefficients(score,GATES,tilt==0)
        scale = info[3]/(info[3]+info[4])
        curves.append(dict(tilt=tilt,coeff=info.tolist(),cross=scale,error=score.check(GATES)))
    geometry, calibration_rows = [], []
    for row in calibrations[2:3] if mode=='smoke' else calibrations:
        score = Scores(row,0.)
        concentration = row['denaturant_M']
        comparison = [compare(score,spacing) for spacing in ([8] if mode=='smoke' else [4,5,6,7,8,9,10,11,12,14,16])]
        geometry.append(dict(concentration=concentration,examples=comparison))
        direct = score.info(GATES)
        uniform = score.info(np.arange(4.))
        single = score.info(GATES[:3])
        assert uniform < 1.e-24 and single < 1.e-24
        calibration_rows.append(dict(concentration=concentration,info=direct,
                                     attempt_scale=16/direct,uniform=uniform))
    contrast = []
    for tilt in [0.,1/16]:
        for power in range(1,3 if mode=='smoke' else 6):
            score = Scores(central,tilt,2.**-power)
            info = coefficients(score,GATES,tilt==0)
            contrast.append(dict(tilt=tilt,power=power,info=info[4 if tilt==0 else 3]))
    summary = dict(curves=curves,geometry=geometry,calibration=calibration_rows,contrast=contrast)
    print('triples, quartet, crossing:',[(item['tilt'],item['coeff'][3:],item['cross']) for item in curves[::max(1,len(curves)//4)]])
    print('derivative error',max(item['error'] for item in curves))
    print('costs',[(item['concentration'],item['attempt_scale']) for item in calibration_rows])
    print('spacing, minimum ratio:',[(item['separation'],min(group['examples'][index]['ratio_bound'] for group in geometry)) for index,item in enumerate(comparison)])
    print('contrast exponents:',[np.log2(left['info']/right['info']) for left,right in zip(contrast,contrast[1:]) if left['tilt']==right['tilt']])
    (ROOT/f'results/local_information_{mode}.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    with threadpool_limits(limits=1):
        run(parser.parse_args().mode)
