"""Construct the six-channel signed design and check its pair-only obstruction."""
from output_paths import OUTPUT_ROOT
from itertools import combinations
import json
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import sympy as sp
from correlated_certificate import certify

ROOT = OUTPUT_ROOT

def sensor_scores():
    q=sp.Rational(1,10)
    h=sp.Matrix([[1,-q,q],[-q,1,q],[q,q,1]])
    c=[sp.Rational(4,5)]*3;d=sp.ones(3,1)/5
    # Row realization using three private and three signed pair channels.
    m=sp.zeros(6,3)
    for i in range(3):m[i,i]=sp.sqrt(sp.Rational(4,5))
    for k,(i,j) in enumerate(combinations(range(3),2),3):
        m[k,i]=sp.sqrt(q);m[k,j]=sp.sign(h[i,j])*sp.sqrt(q)
    b=sp.Matrix([sp.sqrt(sp.Rational(4,5))]*3+[0]*3)
    assert m.T*m==h and list(m.T*b)==c
    result=[]
    for ell in (sp.Rational(11,20),sp.Rational(3,5)):
        scores={}
        for size in (2,3):
            for s in combinations(range(3),size):
                u=(sp.eye(size)-ell*h.extract(s,s)).inv()*d.extract(s,[0])
                scores[','.join(str(i+1) for i in s)]=str(u.dot(u))
        surviving=[s for s,v in scores.items() if sp.Rational(v)<=sp.Rational(9,25)]
        res=certify([[str(h[i,j]) for j in range(3)] for i in range(3)],[str(x) for x in c],1,'3/5',str(ell),str(ell))
        assert surviving == (['1,2'] if ell==sp.Rational(11,20) else [])
        assert res['status']==('stationary_witness' if surviving else 'global')
        result.append({'step':str(ell),'squared_norms':scores,'surviving':surviving,'solver':res['status']})
    return result


def plot_sensor():
    step=np.linspace(.29,.65,401)
    negative=2/(25*(1-.9*step)**2)
    positive=2/(25*(1-1.1*step)**2)
    triple=(211*step**2-500*step+300)/((4*step-5)**2*(11*step-10)**2)
    left=(1-np.sqrt(2)/3)/1.1
    right=(1-np.sqrt(2)/3)/.9
    fig,ax=plt.subplots(figsize=(6.8,2.83),layout='constrained')
    ax.axvspan(left,right,color='#e8efec')
    ax.plot(step,triple,color='#795c7a',label='Triple',lw=1.7,ls='-.')
    ax.plot(step,positive,color='#b15320',label='Pairs 13 and 23',lw=1.7,ls='--')
    ax.plot(step,negative,color='#194b6c',label='Pair 12',lw=2)
    ax.axhline(9/25,color='#333333',lw=1,ls=':')
    ax.text(.295,.385,r'$\alpha^2$',fontsize=9)
    ax.scatter([.55,.60],[3200/10201,200/529],s=26,color='#194b6c',zorder=5)
    ax.set(xlim=(.29,.65),ylim=(.1,1.03),xlabel='Lower step',ylabel='Squared resolvent norm')
    ax.legend(loc='upper left',frameon=False,fontsize=8)
    ax.xaxis.set_major_locator(MultipleLocator(.05))
    for loc in ('right','top'):
        ax.spines[loc].set_visible(False)
    fig.savefig(ROOT/'figures/signed_sensor.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


if __name__ == '__main__':
    for directory in ("figures", "results"):
        (ROOT / directory).mkdir(parents=True, exist_ok=True)
    rows = sensor_scores()
    plot_sensor()
    (ROOT/'results/signed_sensors.json').write_text(json.dumps(rows,indent=2)+'\n')
