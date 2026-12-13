import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT/'article/figures'
BLUE, RED, TEAL = '#154E7E', '#BB4526', '#007864'
mpl.rcParams.update({'font.size': 7.5, 'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans',
                     'axes.linewidth': .65, 'xtick.major.width': .65, 'ytick.major.width': .65,
                     'axes.spines.right': False, 'axes.spines.top': False, 'xtick.direction': 'out',
                     'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.labelpad': 2., 'axes.axisbelow': True})


def panels():
    canvas, axes = plt.subplots(1, 2, figsize=(3.42,1.88))
    canvas.subplots_adjust(left=.135,right=.968,bottom=.22,top=.834,wspace=.57)
    for label, axis in zip(['(a)', '(b)'],axes):
        axis.text(-.12,1.067,label,transform=axis.transAxes,weight='bold',va='bottom')
        axis.tick_params(length=2.3,pad=2,labelsize=6.5)
        axis.grid(axis='y',color='#DADFE4',lw=.45)
    return canvas,axes


def export(canvas,name):
    TARGET.mkdir(exist_ok=True,parents=True)
    for suffix in ('pdf','svg'):
        canvas.savefig(TARGET/f'{name}.{suffix}',bbox_inches='tight',pad_inches=.04)
    plt.close(canvas)


def response(report):
    canvas,(first,second) = panels()
    gaps = np.asarray(report['gaps'])
    values = np.asarray(report['parity'])*1.e6
    palette = mpl.colors.LinearSegmentedColormap.from_list('parity',[BLUE,'#F8F8F5',RED])
    first.grid(False)
    heat = first.contourf(gaps,gaps,values,levels=np.linspace(-1.7,1.7,137),cmap=palette)
    heat.set_edgecolor('face')
    heat.set_linewidth(.22)
    first.plot(gaps,2-gaps,color='#232526',ls='--',lw=.75)
    first.plot([1.],[1.],marker='o',mfc='white',mec='black',ms=3.1,mew=.65)
    first.set(xlabel='First gap $u$',ylabel='Last gap $v$',xticks=[.5,1.,1.5],yticks=[.5,1.,1.5])
    legend = first.inset_axes([.24,1.075,.76,.05])
    bar = canvas.colorbar(heat,cax=legend,orientation='horizontal',ticks=[-1.5,0,1.5])
    bar.outline.set_visible(False)
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor('face')
    bar.ax.set_xticklabels(['−1.5','0','1.5'])
    bar.ax.xaxis.set_ticks_position('top')
    bar.ax.tick_params(length=0,pad=1,labelsize=6.2)
    displacement = np.array(report['shifts'])
    profiles = np.array([row['conditional'] for row in report['profiles']])*1.e9
    second.fill_between(displacement,profiles.min(axis=0),profiles.max(axis=0),color='#CEE0EA')
    second.plot(displacement,profiles[2],color=BLUE,lw=1.35)
    second.set(xlabel=r'Shift $\delta$',ylabel=r'$10^9 A_4$',xlim=(0,.875),ylim=(0,1.65),xticks=[0,.4,.8],yticks=[0,.5,1.,1.5])
    export(canvas,'response')


def costs(report):
    canvas,(first,second) = panels()
    chance = np.geomspace(1.e-7,1.,360)
    curves = report['curves']
    by_tilt = {row['tilt']:row for row in curves}
    for tilt,label,color,style,height in [(0.,'0',BLUE,'-',3.84),(1/32,'1/32',TEAL,'-.',3.65),
                                         (1/8,'1/8',RED,'--',3.41)]:
        row = by_tilt[tilt]
        triple, quartet = row['coeff'][3:]
        slope = 3+chance*(quartet-triple)/(triple+chance*(quartet-triple))
        first.semilogx(chance,slope,style,color=color,lw=1.25)
        first.plot([2.3e-7,1.8e-6],[height,height],style,color=color,lw=1.05)
        first.text(2.7e-6,height,'$h='+label+'$',va='center',fontsize=6.5)
    first.set(xlabel='Gate occupancy $q$',ylabel=r'$d\ln\mathcal{I}/d\ln q$',xlim=(1.e-7,1.),ylim=(2.91,4.12),
              xticks=[1.e-7,1.e-4,1.],yticks=[3.,3.5,4.])
    series = report['geometry']
    spacing = [entry['separation'] for entry in series[0]['examples']]
    bounds = np.array([[entry['ratio_bound'] for entry in item['examples']] for item in series])
    second.set_yscale('log')
    second.fill_between(spacing,bounds.min(axis=0),bounds.max(axis=0),color='#B9DCD1')
    second.axhline(1,color='#677480',ls='--',lw=.65)
    second.plot(spacing,bounds.min(axis=0),'o-',ms=2.45,lw=.95,color=TEAL)
    second.set(xticks=[4,8,12,16],yticks=[.1,1,10,100],xlabel='Separation $S$',ylabel='Record ratio bound')
    for axis in (first,second):
        axis.minorticks_off()
    export(canvas,'colors')


if __name__=='__main__':
    response(json.loads((ROOT/'results/spacing_full.json').read_text(encoding='utf8')))
    costs(json.loads((ROOT/'results/local_information_full.json').read_text(encoding='utf8')))
