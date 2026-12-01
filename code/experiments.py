"""Correlated certificate benchmarks, scope checks, and threshold regressions."""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
from output_paths import OUTPUT_ROOT
from random import Random
from statistics import median
from time import perf_counter
import json
import os
import platform
import sys
import tracemalloc

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp

from correlated_certificate import certify, decide, validate, strict_window
from check_gram import critical_candidates
from proximal_sets import owl_prox_dc
from run_validation import member, score_square

ROOT = OUTPUT_ROOT


def timed(f):
    times=[]
    for _ in range(3):
        start=perf_counter()
        answer=f()
        times.append(perf_counter()-start)
    return answer,median(times)


def dense(n):
    h=[[Q(1) if i==j else Q((-1)**((i*j+i+j)%3),10*n) for j in range(n)] for i in range(n)]
    return h,[Q(4,5)]*n,Q(9,10)


def singular(n):
    h=[[Q(i==j) for j in range(n)] for i in range(n)]
    for offset in range(0,n,4):
        for i in range(4):
            j=(i+1)%4
            h[offset+i][offset+j]=h[offset+j][offset+i]=Q(-1,2)
    return h,[Q(3,5)*s for s in ([1,1,-1,-1]*(n//4))],Q(3,10)


def baseline(h,c):
    gain=[max(Q(0),Q(3,5)-1+abs(v)) for v in c]
    return -max(g*g/h[i][i] for i,g in enumerate(gain))/2


def exhaustive(data,step):
    """Evaluate all admitted supports (no pruning) and count comparisons."""
    n=len(data.c)
    signed=[[v*(1 if data.c[i]*data.c[j]>=0 else -1) for j,v in enumerate(row)]
            for i,row in enumerate(data.H)]
    tested=retained=0
    for k in range(2,n+1):
        for S in combinations(range(n),k):
            if sum(data.d[i]**2 for i in S) >= data.alpha**2:
                continue
            tested+=1
            retained+=int(score_square(signed,data.d,step,S)<=data.alpha**2)
    return tested,retained


def benchmarks():
    rows=[]
    for family,generator,sizes in [('mixed',dense,(8,10,16,32,64,128)),
                                    ('singular',singular,(8,16,32,64,128))]:
        for n in sizes:
            h,c,step=generator(n)
            data,prep=timed(lambda:validate(h,c,1,Q(3,5),step))
            answer,search=timed(lambda:decide(data,step))
            optimum,direct=timed(lambda:baseline(h,c))
            assert optimum==data.value and answer['status']=='global'
            tracemalloc.start()
            memory_data=validate(h,c,1,Q(3,5),step)
            decide(memory_data,step)
            _,peak=tracemalloc.get_traced_memory()
            tracemalloc.stop()
            row=dict(family=family,n=n,validation_s=prep,pair_s=search,axis_s=direct,
                     allocated_peak_KiB=peak/1024,pairs=answer['tested_pairs'],
                     min_abs_predicate=str(answer['min_abs_pair_predicate']))
            if n<=10:
                (count,surv),sec=timed(lambda:exhaustive(data,step))
                assert not surv
                row.update(exhaustive_s=sec,exhaustive_count=count)
            rows.append(row)
    return rows


def elimination_and_early_exit():
    n = 8
    h = [[Q(i==j)+Q(1,2) for j in range(n)] for i in range(n)]
    c = [Q(3,5)]*n
    # H has eigenvalues 1,5 and negative dominance margins: PSD validation uses elimination.
    assert all(row[i] < sum(abs(v) for j,v in enumerate(row) if j!=i)
               for i,row in enumerate(h))
    data, validation = timed(lambda:validate(h,c,1,Q(3,5),Q(1,10)))
    rows = []
    for lower, expected, tested in ((Q(1,100),'stationary_witness',1),(Q(1,10),'global',28)):
        result, elapsed = timed(lambda:decide(data,lower))
        assert result['status']==expected and result['tested_pairs']==tested
        rows.append(dict(lower=str(lower),status=expected,pairs=tested,
                         validation_s=validation,decision_s=elapsed))
    return rows


def write_benchmark_table(rows):
    lines = []
    for row in rows:
        exhaustive_ms = f"{1000*row['exhaustive_s']:.2f}" if 'exhaustive_s' in row else '--'
        lines.append(
            f"{row['family'].capitalize()} & {row['n']} & {row['pairs']:,} & "
            f"{1000*row['validation_s']:.2f} & {1000*row['pair_s']:.2f} & "
            f"{exhaustive_ms} & {1000*row['axis_s']:.2f} & "
            f"{row['allocated_peak_KiB']:,.0f}" + r"\\"
        )
    (ROOT/'results/benchmark_table.tex').write_text('\n'.join(lines)+'\n')


def gaussian_screen():
    rng=np.random.default_rng(20261126)
    rows=[]
    for m in (16,32,64,128,256,512,1024):
        counts=[0,0,0]; values=[]
        for _ in range(100):
            M=rng.standard_normal((m,64))
            M/=np.linalg.norm(M,axis=0)
            H=M.T@M
            hmin=float(H.diagonal().min())
            np.fill_diagonal(H,0)
            gamma=float(np.max(np.abs(H))); values.append(gamma)
            raw=M.T@rng.standard_normal(m)
            for j,k in enumerate((1.5,2,3)):
                c=(1-.6/k)*raw/max(abs(raw))
                d=1-max(abs(c))
                counts[j]+=int(hmin>gamma*((.6/d)**2-1))
        rows.append(dict(rows=m,median_coherence=float(np.median(values)),eligible=counts))
    return rows


def template_trial():
    rng=Random(27112026)
    raw_draws = []
    rows=[]
    for n in (16,64,96):
        h=[[Q(i==j)+Q(1,25) for j in range(n)] for i in range(n)]
        # H=I+11'/25. For this PSD matrix the top eigenvalue is 1+n/25.
        step=Q(9,10)/(1+Q(n,25))
        counts=Counter(); witnesses=Counter(); target_matches=0
        for _ in range(60):
            source,alias=rng.sample(range(n),2)
            amplitude=Q(rng.randint(65,99),100)
            obs=[Q(0)]*n
            obs[source]=amplitude
            obs[alias]=Q(rng.randint(42,60),100)
            # Observation: true template, plus clutter in a local sensor.
            c=[v+amplitude/25 for v in obs]
            result=certify(h,c,1,Q(3,5),step,step)
            raw_draws.append(dict(dimension=n, replicate=len(raw_draws)%60,
                                  source=source, interference_channel=alias,
                                  amplitude=str(amplitude), interference=str(obs[alias]),
                                  step=str(step), status=result['status'],
                                  witness=result.get('witness'), global_indices=result.get('global_indices')))
            counts[result['status']]+=1
            if result['status']=='stationary_witness':
                witnesses[result['witness']['kind']]+=1
            if result['status']!='outside_hypotheses':
                target_matches+=int(tuple(result['global_indices'])==(source,))
        rows.append(dict(n=n,step=str(step),counts=dict(counts),axis_witnesses=witnesses["axis"],
                         pair_witnesses=witnesses["pair"],source_matches=target_matches))
    (ROOT / 'results' / 'sensor_draws.json').write_text(json.dumps(raw_draws, indent=2, default=str) + '\n')
    return rows


def exact_fixtures():
    H=sp.eye(2); d=sp.Matrix([sp.Rational(3,5),sp.Rational(4,5)-sp.Rational(1,10**10)])
    pts,_=critical_candidates(H,sp.ones(2,1)-d,sp.S.One,sp.S.One,(0,1))
    assert len(pts)==1
    z=1-sp.sqrt(d.dot(d))
    H=sp.diag(1,sp.Rational(36,25))
    c=sp.Matrix([sp.Rational(71,90),-sp.Rational(71,75)])
    pts,_=critical_candidates(H,c,sp.S.One,sp.S.One,(0,1))
    cutoff=sp.Rational(35,54)
    checks=[]
    for delta in (-sp.Rational(1,10**12),0,sp.Rational(1,10**12),sp.Rational(1,10**8)):
        step=cutoff+delta
        h=[[str(H[i,j]) for j in range(2)] for i in range(2)]
        answer=certify(h,[str(v) for v in c],1,1,str(step),str(step))
        fixed=pts[0].fixed(H,c,1,1,step)
        assert fixed==(delta<=0)==(answer['status']=='stationary_witness')
        xf=np.array([7/18,-14/27])
        y=xf-float(step)*(np.asarray(H,float)@xf-np.asarray(c,float).ravel())
        approximate=member(xf,y,float(step),1.,1.)
        assert approximate is None
        checks.append(dict(offset=str(delta),fixed=fixed,geometric_screen=approximate,
                           min_abs_predicate=str(answer['min_abs_pair_predicate'])))
    r=2.**-40
    family=owl_prox_dc([1,1],1,.5+r,[.5,.5])
    assert family.cardinality==2 and all(family.contains(x) for x in family.finite_points())
    assert family.contains(family.select()) and not family.contains([r/2,r/2])
    assert not family.contains([0,0]) and owl_prox_dc([1,1],1,.5,[.5,.5]).contains([0,0])
    empty=certify([[1,0],[0,10]],['1/2','4/5'],1,'3/5','1/20','1/20',window=True)
    assert empty['status']=='stationary_witness' and not empty['strict_window']['exists']
    # Both positive-gain axes are global; the pair alone blocks every allowable step.
    pair_block = validate([[1,0,0],[0,1,0],[0,0,5]],
                          ['4/5','4/5',0],1,'3/5','1/10')
    blocked = strict_window(pair_block)
    assert blocked == {'exists':False, 'blocking_support':[0,1]}
    # An irrational top eigenvalue exercises exact spectral sign decisions.
    irrational = validate([[1,'1/12'],['1/12','5/4']],['3/5']*2,1,'3/5','1/3')
    assert strict_window(irrational) == {'exists':False, 'blocking_support':[1]}
    feasible = validate(irrational.H,['13/20','31/50'],1,'3/5','1/3')
    assert strict_window(feasible)['exists']
    outside=certify([[1,'1/4'],['1/4',1]],['4/5']*2,1,'3/5','1/8','1/8')
    assert outside['status']=='outside_hypotheses'
    pair_data=validate([[1,0],[0,1]],['3/5','3/5'],1,'3/5','1/2')
    assert strict_window(pair_data)['exists']
    singular_h,singular_c,ell=singular(4)
    sg=validate(singular_h,singular_c,1,'3/5',ell)
    assert strict_window(sg)['exists']
    indefinite=certify([[1,2],[2,1]],['1/10']*2,1,1,'1/10','1/10')
    assert indefinite['status']=='outside_hypotheses' and 'indefinite' in indefinite['reason']
    assert certify([[1]],[1],2,2,1,1)['status']=='outside_hypotheses'
    return dict(near_birth_pairs=len(critical_candidates(sp.eye(2),sp.ones(2,1)-d,1,1,(0,1))[0]),
                near_birth_cutoff=float(z),endpoint=checks,owl_count=family.cardinality,
                empty_window=empty, pair_blocked_window=blocked)


def gap_figure():
    delta=np.geomspace(1e-7,.25,140)
    lam=.25+delta
    # D=2*lambda/5 just above the cutoff for example (32), throughout this range.
    gap=(.16*(lam+.25)*delta)/(2*lam)
    lower=.04*delta/lam
    assert np.all(lower<=gap)
    fig,ax=plt.subplots(figsize=(5.6,2.6),layout='constrained')
    ax.loglog(delta,gap,label='Exact retaining gap',color='#19476a',lw=2)
    ax.loglog(delta,lower,'--',label='Guaranteed escape budget',color='#a54b22',lw=1.6)
    ax.set(xlabel=r'Step excess $\lambda-\lambda_*$',ylabel='Proximal objective error')
    ax.legend(frameon=False); ax.grid(alpha=.2,which='major')
    fig.savefig(ROOT/'figures/escape_budget.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


if __name__=='__main__':
    (ROOT/'figures').mkdir(parents=True, exist_ok=True); (ROOT/'results').mkdir(parents=True, exist_ok=True)
    gap_figure()
    result=dict(python=sys.version.split()[0],platform=platform.platform(),numpy=np.__version__,
                threads=os.getenv('OPENBLAS_NUM_THREADS'),fixtures=exact_fixtures(),
                benchmarks=benchmarks(), elimination=elimination_and_early_exit(), gaussian=gaussian_screen(),templates=template_trial())
    (ROOT/'results/experiments.json').write_text(json.dumps(result,indent=2,default=str)+'\n')
    write_benchmark_table(result['benchmarks'])
    print('Completed correlated benchmarks, scope checks and boundary regressions.')
