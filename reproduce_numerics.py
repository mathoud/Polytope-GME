"""Reproduce every numerical value, table, and data figure of
"Polytope Measure of Genuine Multipartite Entanglement" by Masoud Gharahi.

This script was developed with the assistance of GPT-6.1 Sol (OpenAI)
and independently verified by the author, Masoud Gharahi.

Run: python3 reproduce_numerics.py --samples 10000
     python3 reproduce_numerics.py --examples-only    (named examples only, ~1 s)
Requires Python 3.10+, NumPy, SciPy, and Matplotlib. Results are written beside
this script. Party 1 is the most significant computational-basis bit, and bit i
of a cut mask labels party i+1. All volumes use the Euclidean metric induced on
the zero-sum subspace.

Named examples (paper_examples): Eq. (bipartite-measure); Eq. (tripartite-measure)
and the Heron identity; the three-qubit table (GHZ_3, psi_1..psi_4); the
four-qubit table (HS_4, Cl_4, GHZ_4, W_4, two Bell pairs); Eq. (four-qubit-maximum)
and the normalized value 0.9989; the independent blocks; Eq. (network-volume) for
the two four-party Bell networks and random weighted graphs; Eq. (ghz-volume).
Haar-random states (random_experiment) and the W-state filter (locc_experiment)
reproduce the corresponding appendix tables and figures.
"""
from pathlib import Path
from functools import lru_cache
from itertools import permutations, combinations
from math import factorial, comb, sqrt, cos, sin, pi, log2
import argparse
import csv
import json
import sys
import numpy as np
import scipy
from scipy.spatial import ConvexHull
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
EIG_TOL = 1e-14
RANK_TOL = 1e-10
ROUND_DECIMALS = 12

def binary_entropy(p):
    p = np.clip(np.asarray(p, dtype=float), 0, 1)
    out = np.zeros_like(p)
    interior = (p > 0) & (p < 1)
    out[interior] = -p[interior]*np.log2(p[interior]) - (1-p[interior])*np.log2(1-p[interior])
    return float(out) if out.ndim == 0 else out

@lru_cache(None)
def setup(n):
    full = (1 << n)-1
    cuts = []
    for mask in range(1, full):
        other = full ^ mask
        if (mask.bit_count(), mask) > (other.bit_count(), other):
            continue
        I = [i for i in range(n) if mask & (1 << i)]
        J = [i for i in range(n) if i not in I]
        cuts.append((mask, other, I+J, 2**len(I)))
    orders = np.array(list(permutations(range(n))))
    prefixes = np.zeros((len(orders), n+1), dtype=int)
    for k in range(n):
        prefixes[:, k+1] = prefixes[:, k] | (1 << orders[:, k])
    U = np.zeros((n, n-1))
    for j in range(n-1):
        U[:j+1, j] = 1/sqrt((j+1)*(j+2))
        U[j+1, j] = -(j+1)/sqrt((j+1)*(j+2))
    assert np.allclose(U.T@U, np.eye(n-1))
    assert np.allclose(U.T@np.ones(n), 0)
    return cuts, orders, prefixes, U

def cut_entropies(psi, n):
    psi = np.asarray(psi, dtype=complex)
    if psi.shape != (2**n,) or abs(np.vdot(psi, psi)-1) > 1e-12:
        raise ValueError('Input must be a normalized n-qubit state.')
    E = np.zeros(2**n)
    tensor = psi.reshape([2]*n)
    for mask, other, axes, rows in setup(n)[0]:
        matrix = tensor.transpose(axes).reshape(rows, -1)
        rho = matrix@matrix.conj().T
        eigenvalues = np.linalg.eigvalsh(rho)
        if eigenvalues.min() < -1e-12:
            raise ArithmeticError('Negative density-matrix eigenvalue.')
        eigenvalues = eigenvalues[eigenvalues > EIG_TOL]
        E[mask] = E[other] = -np.dot(eigenvalues, np.log2(eigenvalues))
    return E

def greedy_vertices(E, n):
    _, orders, prefixes, _ = setup(n)
    increments = E[prefixes[:, 1:]]-E[prefixes[:, :-1]]
    vertices = np.empty_like(increments)
    vertices[np.arange(len(orders))[:, None], orders] = increments
    return np.unique(np.round(vertices, ROUND_DECIMALS), axis=0)

def hull_volume(E, n, check_simplices=False):
    vertices = greedy_vertices(E, n)
    if np.linalg.matrix_rank(vertices, tol=RANK_TOL) < n-1:
        return 0.0, 0.0
    projected = vertices@setup(n)[3]
    if n == 2:
        return float(np.ptp(projected[:, 0])), 0.0
    hull = ConvexHull(projected)
    error = 0.0
    if check_simplices:
        # The product of singular values is sqrt(det(Gram)), evaluated
        # stably even for degenerate simplices in a triangulated facet.
        gram_volume = sum(np.prod(np.linalg.svd(vertices[idx], compute_uv=False))/factorial(n-1)
                          for idx in hull.simplices)
        error = abs(gram_volume-hull.volume)
        assert error < 2e-9
    return float(hull.volume), float(error)

def closed_volume(E, n):
    s = np.array([E[1 << i] for i in range(n)])
    T = s.sum()
    if n == 3:
        volume = sqrt(3)*(T*T-2*np.dot(s, s))
    elif n == 4:
        value = T**3-np.sum((T-2*s)**3)
        for j in (1, 2, 3):
            mask = 1 | (1 << j)
            eta = T/2-E[mask]
            delta = 2*(s[0]+s[j])-T
            value += 3*eta*delta**2-4*eta**3
        volume = value/3
    else:
        raise ValueError('Closed formulas here are for n=3,4.')
    if volume < -1e-10:
        raise ArithmeticError('Negative volume.')
    return float(max(volume, 0))

def reference_volume(n):
    return sqrt(n)/factorial(n-1)*sum((-1)**k*comb(n,k)*max(n-2*k,0)**(n-1) for k in range(n+1))

def w_profile(n, a):
    weights = np.array([a]*(n-1)+[1-(n-1)*a])
    E = np.zeros(2**n)
    for mask in range(1, 2**n-1):
        E[mask] = binary_entropy(sum(weights[i] for i in range(n) if mask & (1 << i)))
    return E

def w_state(n, a):
    psi = np.zeros(2**n, complex)
    for j in range(n):
        psi[1 << (n-1-j)] = sqrt(a if j < n-1 else 1-(n-1)*a)
    return psi

def verify_named_cases():
    errors = []
    for n in (2,3,4,5):
        psi = np.zeros(2**n, complex); psi[0] = psi[-1] = 1/sqrt(2)
        vol, _ = hull_volume(cut_entropies(psi,n),n,True)
        exact = sqrt(n)*comb(2*n-2,n-1)/factorial(n-1)
        errors.append(abs(vol-exact))
    n=4
    omega = np.exp(2j*np.pi/3)
    hs = np.zeros(16,complex); hs[[3,12,5,10,6,9]] = np.array([1,1,omega,omega,omega**2,omega**2])/sqrt(6)
    cl = np.zeros(16,complex); cl[[0,3,12,15]] = [.5,.5,.5,-.5]
    bell = np.zeros(16,complex); bell[[0,3,12,15]] = .5
    product = np.zeros(16,complex); product[0]=1
    for psi, exact in [(hs,32/3-4*(1-.5*np.log2(3))**3),(cl,28/3),(bell,0),(product,0)]:
        E=cut_entropies(psi,4)
        errors.extend([abs(hull_volume(E,4,True)[0]-exact), abs(closed_volume(E,4)-exact)])
    assert max(errors)<2e-9
    return max(errors)

def random_experiment(n, samples):
    seed = 20261114+n
    rng = np.random.Generator(np.random.PCG64(seed))
    states = rng.normal(size=(samples,2**n))+1j*rng.normal(size=(samples,2**n))
    states /= np.linalg.norm(states,axis=1)[:,None]
    np.savez_compressed(OUT/f'haar_states_{n}qubits.npz',states=states,seed=seed)
    rows=[]; max_difference=0.0; max_gram_error=0.0
    ref=reference_volume(n)
    for i,psi in enumerate(states):
        E=cut_entropies(psi,n)
        volume=closed_volume(E,n)
        hull,gram_error=hull_volume(E,n,i<100)
        max_difference=max(max_difference,abs(hull-volume))
        max_gram_error=max(max_gram_error,gram_error)
        rows.append([i,volume,volume**(1/(n-1)),(volume/ref)**(1/(n-1)),float(min(E[1:-1])),*E[1:-1]])
    assert max_difference<2e-9
    with (OUT/f'haar_{n}qubits.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['sample','volume','G','G_normalized','minimum_cut_entropy']+[f'E_mask_{m}' for m in range(1,2**n-1)]); writer.writerows(rows)
    values=np.array(rows)[:,3]
    stats={'n':n,'samples':samples,'seed':seed,'reference_volume':ref,
           'normalized_mean':float(values.mean()),'normalized_std':float(values.std(ddof=1)),
           'normalized_min':float(values.min()),'normalized_q05':float(np.quantile(values,.05)),
           'normalized_median':float(np.median(values)),'normalized_q95':float(np.quantile(values,.95)),
           'normalized_max':float(values.max()),'max_formula_hull_volume_error':max_difference,
           'max_gram_hull_volume_error':max_gram_error}
    print(json.dumps(stats),flush=True)
    return stats,values

def locc_experiment():
    records=[]; curves=[]
    for n in (3,4,5):
        r=1/(2*(n-1)); p=n*r
        E=w_profile(n,r); EW=w_profile(n,1/n)
        assert np.max(np.abs(E-cut_entropies(w_state(n,r),n)))<1e-12
        vol,error=hull_volume(E,n,True); vw,_=hull_volume(EW,n,True)
        G=vol**(1/(n-1)); GW=vw**(1/(n-1))
        psi=w_state(n,r).reshape(-1,2)
        Kplus=np.diag([1,sqrt(2*r)]); Kminus=np.diag([0,sqrt(1-2*r)])
        assert np.allclose(Kplus.T@Kplus+Kminus.T@Kminus,np.eye(2))
        success=(psi@Kplus.T).reshape(-1)
        failure=(psi@Kminus.T).reshape(-1)
        assert abs(np.vdot(success,success)-p)<1e-12
        assert np.allclose(success/sqrt(p),w_state(n,1/n))
        assert np.count_nonzero(abs(failure)>1e-12)==1
        assert np.min(E[1:-1]-p*EW[1:-1])>0
        record={'n':n,'r':r,'success_probability':p,'input_volume':vol,'input_G':G,'W_volume':vw,
                'success_G':GW,'failure_G':0.0,'average_G':p*GW,'average_loss':G-p*GW,
                'average_to_input_ratio':p*GW/G,'minimum_cut_slack':float(np.min(E[1:-1]-p*EW[1:-1])),
                'gram_hull_error':error}
        records.append(record); print(json.dumps(record),flush=True)
        curve=[]
        for prob in np.linspace(0,1,201):
            entropy=w_profile(n,prob/n)
            volume=closed_volume(entropy,n) if n in (3,4) else hull_volume(entropy,n)[0]
            value=volume**(1/(n-1))
            assert value-prob*GW>-2e-9
            curve.append([prob,value,prob*GW,GW])
        curve=np.array(curve)
        np.savetxt(OUT/f'locc_W{n}_curve.csv',curve,delimiter=',',header='success_probability,input_G,average_output_G,conditional_success_G',comments='')
        curves.append(curve)
    with (OUT/'locc_W_examples.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    return records,curves

def figures(samples,curves,records):
    plt.rcParams.update({'font.family':'serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'ps.fonttype':42,'mathtext.fontset':'stix','axes.labelsize':10})
    blue='#367fa8'; orange='#d98b34'
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.55),layout='constrained')
    for ax,n,values,color in zip(axes,(3,4),samples,(blue,orange)):
        ax.hist(values,bins=np.linspace(0,1,41),density=True,color=color,alpha=.8,edgecolor='white',linewidth=.35)
        ax.set(xlim=(0,1.02),xlabel=rf'$\widehat{{\mathcal{{G}}}}_{n}$',ylabel='Probability density')
        ax.set_title(f'({"a" if n==3 else "b"}) {n} qubits',loc='left',fontsize=10)
        ax.axvline(values.mean(),color='#243744',lw=1.1,ls='--')
        ax.text(.04,.92,f'{len(values):,} Haar states\nmean = {values.mean():.4f}',transform=ax.transAxes,va='top',fontsize=8.5)
    fig.savefig(OUT/'haar_polytope_distributions.pdf');fig.savefig(OUT/'haar_polytope_distributions.png',dpi=200);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(7.05,2.75),sharey=True,layout='constrained')
    for ax,n,curve,record in zip(axes,(3,4,5),curves,records):
        GW=record['success_G']
        ax.plot(curve[:,0],curve[:,1]/GW,color=blue,lw=1.7,label='Input')
        ax.plot(curve[:,0],curve[:,2]/GW,color=orange,lw=1.5,ls='--',label='Mean output')
        ax.axhline(1,color='#89949b',lw=.8,ls=':')
        p=record['success_probability']
        ax.plot([p,p],[p,record['input_G']/GW],color='#243744',lw=.9)
        ax.scatter([p,p],[p,record['input_G']/GW],s=17,c=[orange,blue],zorder=4)
        ax.set(xlim=(0,1),ylim=(0,1.07),xlabel=r'Success probability $p_+=na$')
        ax.set_title(rf'({chr(94+n)}) $n={n}$',loc='left',fontsize=10)
        ax.set_xticks([0,.5,1]);ax.grid(axis='y',alpha=.12)
    axes[0].set_ylabel(r'Measure / $\mathcal{G}_n(W_n)$')
    axes[0].legend(frameon=False,fontsize=8,loc='lower right')
    fig.savefig(OUT/'locc_W_family.pdf');fig.savefig(OUT/'locc_W_family.png',dpi=200);plt.close(fig)

RECORDS = []


def check(label, value, expected, tol):
    error = abs(value-expected)
    RECORDS.append({'check': label, 'value': float(value), 'paper': float(expected),
                    'abs_error': float(error), 'tolerance': tol})
    status = 'ok' if error <= tol else 'FAIL'
    print(f'{status:4s} {label:52s} {value:14.8f}   paper {expected:.6g}')
    assert error <= tol, label


def ket(n, amplitudes):
    psi = np.zeros(2**n, complex)
    for bits, amplitude in amplitudes.items():
        psi[int(bits, 2)] = amplitude
    return psi/np.linalg.norm(psi)


def measure_in_span(vertices):
    """Dimension and intrinsic volume of a centrally symmetric polytope."""
    _, singular, vt = np.linalg.svd(vertices)
    dim = int(np.sum(singular > RANK_TOL))
    if dim == 0:
        return 0, 0.0
    coords = vertices@vt[:dim].T
    if dim == 1:
        return 1, float(np.ptp(coords[:, 0]))
    return dim, float(ConvexHull(coords).volume)


def concurrence_squares(psi, n):
    tensor = psi.reshape([2]*n)
    values = []
    for i in range(n):
        m = np.moveaxis(tensor, i, 0).reshape(2, -1)
        rho = m@m.conj().T
        values.append(float(2*(1-np.real(np.trace(rho@rho)))))
    return np.array(values)


def bipartite():
    theta = 0.37
    psi = ket(2, {'00': cos(theta), '11': sin(theta)})
    E = cut_entropies(psi, 2)
    G2, _ = hull_volume(E, 2)
    check('G_2 = 2 sqrt2 S(rho_1)', G2, 2*sqrt(2)*binary_entropy(cos(theta)**2), 1e-10)


def three_qubits():
    ref = reference_volume(3)
    check('reference area, three qubits', ref, 3*sqrt(3), 1e-12)
    c5, s5, c8, s8 = cos(pi/5), sin(pi/5), cos(pi/8), sin(pi/8)
    states = {
        'GHZ3': ket(3, {'000': 1, '111': 1}),
        'psi1': ket(3, {'100': .5, '010': .5, '001': 1/sqrt(2)}),
        'psi2': ket(3, {'000': .5, '100': .5, '111': 1/sqrt(2)}),
        'psi3': ket(3, {'000': s5, '100': c5, '111': 1}),
        'psi4': ket(3, {'000': c8, '111': s8}),
    }
    # Paper values: (s_1,s_2,s_3), min C_i^2, F_123, normalized G_3.
    table = {
        'GHZ3': ((1, 1, 1), 1, 1, 1),
        'psi1': ((0.811, 0.811, 1), 0.750, 0.645, 0.865),  # F = sqrt(5/12)
        'psi2': ((0.601, 1, 1), 0.500, 0.559, 0.825),
        'psi3': ((0.455, 1, 1), 0.345, 0.393, 0.733),
        'psi4': ((0.601, 0.601, 0.601), 0.500, 0.250, 0.601),
    }
    rows = {}
    for name, psi in states.items():
        E = cut_entropies(psi, 3)
        s = np.array([E[1 << i] for i in range(3)])
        area_hull, _ = hull_volume(E, 3, True)
        area = closed_volume(E, 3)
        check(f'{name}: hull area = Eq. (tripartite-measure)', area_hull, area, 1e-10)
        ell = np.sqrt(s); p = ell.sum()/2
        heron = sqrt(max(p*np.prod(p-ell), 0))
        check(f'{name}: G_3 = 4 3^(1/4) A_H(sqrt s)', sqrt(area), 4*3**.25*heron, 1e-10)
        c2 = concurrence_squares(psi, 3)
        q = c2.sum()/2
        fill = sqrt(16/3*max(q*np.prod(q-c2), 0))
        Ghat = sqrt(area/ref)
        s_paper, c_paper, f_paper, g_paper = table[name]
        for i in range(3):
            check(f'{name}: s_{i+1}', s[i], s_paper[i], 5e-4)
        check(f'{name}: min_i C_i^2', c2.min(), c_paper, 5e-4)
        check(f'{name}: F_123', fill, f_paper, 5e-4)
        check(f'{name}: normalized G_3', Ghat, g_paper, 5e-4)
        rows[name] = {'s': s.tolist(), 'min_C2': float(c2.min()), 'F123': fill,
                      'G3_normalized': Ghat, 'vertices': greedy_vertices(E, 3).tolist()}
    check('GHZ3: G_3 = 3^(3/4)', sqrt(closed_volume(cut_entropies(states['GHZ3'], 3), 3)), 3**.75, 1e-12)
    check('psi4: normalized G_3 = H_2(cos^2 pi/8)', rows['psi4']['G3_normalized'], binary_entropy(c8**2), 1e-12)
    check('H_2(1/4)', binary_entropy(.25), 0.811, 5e-4)
    check('H_2(sin^2 pi/10)', binary_entropy(sin(pi/10)**2), 0.455, 5e-4)
    return rows


def four_qubits():
    ref = reference_volume(4)
    check('reference volume, four qubits', ref, 32/3, 1e-12)
    omega = np.exp(2j*pi/3)
    t_star = 1+.5*log2(3)
    check('t_* = log2(2 sqrt3)', t_star, log2(2*sqrt(3)), 1e-15)
    states = {
        'HS4': ket(4, {'0011': 1, '1100': 1, '0101': omega, '1010': omega,
                       '0110': omega**2, '1001': omega**2}),
        'Cl4': ket(4, {'0000': 1, '0011': 1, '1100': 1, '1111': -1}),
        'GHZ4': ket(4, {'0000': 1, '1111': 1}),
        'W4': ket(4, {'0001': 1, '0010': 1, '0100': 1, '1000': 1}),
        'Bell12_Bell34': ket(4, {'0000': 1, '0011': 1, '1100': 1, '1111': 1}),
    }
    table = {  # singleton value, (t_12, t_13, t_14), G_4^3
        'HS4': (1, (t_star,)*3, 10.631),
        'Cl4': (1, (1, 2, 2), 28/3),
        'GHZ4': (1, (1, 1, 1), 20/3),
        'W4': (binary_entropy(.25), (1, 1, 1), 4.730),
        'Bell12_Bell34': (1, (0, 2, 2), 0),
    }
    rows = {}
    for name, psi in states.items():
        E = cut_entropies(psi, 4)
        single, balanced, volume_paper = table[name]
        for i in range(4):
            check(f'{name}: s_{i+1}', E[1 << i], single, 1e-12)
        for j, b in zip((1, 2, 3), balanced):
            check(f'{name}: t_1{j+1}', E[1 | (1 << j)], b, 1e-12)
        hull, _ = hull_volume(E, 4, True)
        closed = closed_volume(E, 4)
        check(f'{name}: hull volume = Eq. (four-volume)', hull, closed, 1e-10)
        tol = 1e-10 if name in ('Cl4', 'GHZ4', 'Bell12_Bell34') else 5e-4
        check(f'{name}: G_4^3', closed, volume_paper, tol)
        rows[name] = {'cut_entropies': E[1:-1].tolist(), 'G4_cubed': closed,
                      'G4_normalized': (closed/ref)**(1/3),
                      'vertices': greedy_vertices(E, 4).tolist()}
    bound = 32/3-4*(2-t_star)**3
    check('HS4 volume = Eq. (four-qubit-maximum) bound', rows['HS4']['G4_cubed'], bound, 1e-10)
    check('HS4: Eq. (equal-singletons)', 4/3*(8-3*(2-t_star)**3), bound, 1e-12)
    check('HS4: normalized G_4', rows['HS4']['G4_normalized'], 0.9989, 5e-5)
    return rows


def independent_blocks():
    ghz3 = ket(3, {'000': 1, '111': 1})
    phi = ket(2, {'00': 1, '11': 1})
    zero = np.array([1, 0], complex)
    cases = {  # state, expected dimension n - r, expected intrinsic measure
        'Bell12_Bell34': (np.kron(phi, phi), 2, 8.0),            # square of side 2 sqrt2
        '0 x GHZ3_234': (np.kron(zero, ghz3), 2, 3*sqrt(3)),    # hexagon
        '00 x Phi+_34': (np.kron(np.kron(zero, zero), phi), 1, 2*sqrt(2)),
        '0000': (ket(4, {'0000': 1}), 0, 0.0),
    }
    for name, (psi, dim_paper, measure_paper) in cases.items():
        E = cut_entropies(psi, 4)
        dim, measure = measure_in_span(greedy_vertices(E, 4))
        check(f'{name}: dimension', dim, dim_paper, 0)
        check(f'{name}: intrinsic measure', measure, measure_paper, 1e-10)
        check(f'{name}: G_4', hull_volume(E, 4)[0], 0, 0)


def network_profile(n, edges):
    E = np.zeros(2**n)
    for mask in range(1, 2**n-1):
        E[mask] = sum(w for (i, j), w in edges.items() if bool(mask >> i & 1) != bool(mask >> j & 1))
    return E


def laplacian_minor(n, edges):
    L = np.zeros((n, n))
    for (i, j), w in edges.items():
        L[i, i] += w; L[j, j] += w; L[i, j] -= w; L[j, i] -= w
    return float(np.linalg.det(L[1:, 1:]))


def tree_sum(n, edges):
    total = 0.0
    items = list(edges.items())
    for subset in combinations(items, n-1):
        parent = list(range(n))
        def find(a):
            while parent[a] != a:
                a = parent[a]
            return a
        acyclic = True
        for (i, j), _ in subset:
            ri, rj = find(i), find(j)
            if ri == rj:
                acyclic = False; break
            parent[ri] = rj
        if acyclic:
            total += np.prod([w for _, w in subset])
    return float(total)


def networks():
    # Parties 1..4 are indices 0..3; weights count Bell pairs (bits).
    first = {(0, 1): 2, (0, 2): 2, (1, 3): 2}
    second = {(0, 1): 3, (0, 2): 1, (1, 3): 1, (2, 3): 1}
    profiles = []
    for name, edges, volume_paper, trees_paper in (('tree 2,2,2', first, 128, 8),
                                                   ('four-cycle 3,1,1,1', second, 160, 10)):
        E = network_profile(4, edges)
        profiles.append(E)
        check(f'{name}: singleton entropies (4,4,2,2)', np.max(np.abs([E[1 << i] for i in range(4)]-np.array([4, 4, 2, 2]))), 0, 0)
        check(f'{name}: spanning-tree sum', tree_sum(4, edges), trees_paper, 1e-12)
        check(f'{name}: spanning-tree sum = det L^(r)', laplacian_minor(4, edges), trees_paper, 1e-10)
        check(f'{name}: G_4^3 from Eq. (network-volume)', 2**3*sqrt(4)*laplacian_minor(4, edges), volume_paper, 1e-9)
        check(f'{name}: G_4^3 from Eq. (four-volume)', closed_volume(E, 4), volume_paper, 1e-9)
        check(f'{name}: G_4^3 from greedy-vertex hull', hull_volume(E, 4, True)[0], volume_paper, 1e-9)
    print('     balanced triples (t12,t13,t14):',
          [tuple(int(E[1 | (1 << j)]) for j in (1, 2, 3)) for E in profiles])
    a, b = (np.sort(E[1:-1]) for E in profiles)
    check('two networks: equal multisets of cut entropies', np.max(np.abs(a-b)), 0, 0)
    concurrence = lambda k: sqrt(2*(1-2.0**(-k)))
    ca, cb = (np.array([concurrence(k) for k in E[1:-1]]) for E in profiles)
    check('two networks: equal minimum concurrence', ca.min(), cb.min(), 0)
    check('two networks: equal geometric mean of concurrences', np.prod(ca)**(1/len(ca)), np.prod(cb)**(1/len(cb)), 1e-15)
    rng = np.random.Generator(np.random.PCG64(20261129))
    worst = 0.0
    for n in (4, 5):
        pairs = list(combinations(range(n), 2))
        for _ in range(200):
            edges = {e: float(rng.uniform(.1, 2)) for e in pairs if rng.random() < .7}
            E = network_profile(n, edges)
            exact = 2**(n-1)*sqrt(n)*laplacian_minor(n, edges) if edges else 0.0
            hull = hull_volume(E, n)[0]
            worst = max(worst, abs(hull-exact)/max(1, exact))
    check('random weighted graphs n=4,5: hull vs Eq. (network-volume), rel.', worst, 0, 1e-9)


def ghz_family():
    for n in range(2, 7):
        psi = np.zeros(2**n, complex); psi[0] = psi[-1] = 1/sqrt(2)
        hull, _ = hull_volume(cut_entropies(psi, n), n)
        check(f'GHZ_{n}: Eq. (ghz-volume)', hull, sqrt(n)*comb(2*n-2, n-1)/factorial(n-1), 1e-9)


def paper_examples():
    bipartite()
    three = three_qubits()
    four = four_qubits()
    independent_blocks()
    networks()
    ghz_family()
    print(f'All {len(RECORDS)} named-example checks passed.', flush=True)
    return {'checks': RECORDS, 'three_qubit_table': three, 'four_qubit_table': four}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--samples',type=int,default=10000)
    parser.add_argument('--examples-only',action='store_true',help='run only the named-state checks')
    args=parser.parse_args()
    software={'python':sys.version.split()[0],'numpy':np.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__}
    validation=verify_named_cases()
    examples=paper_examples()
    if args.examples_only:
        (OUT/'paper_examples.json').write_text(json.dumps({'software':software,**examples},indent=2)+'\n')
        return
    experiments=[random_experiment(n,args.samples) for n in (3,4)]
    records,curves=locc_experiment()
    figures([v for _,v in experiments],curves,records)
    result={'software':software,
            'numerical_parameters':{'eigenvalue_threshold':EIG_TOL,'rank_absolute_tolerance':RANK_TOL,'vertex_decimal_places':ROUND_DECIMALS},
            'named_case_max_volume_error':validation,'haar':[s for s,_ in experiments],'locc':records,
            'paper_examples':examples}
    (OUT/'numerical_results.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    main()
