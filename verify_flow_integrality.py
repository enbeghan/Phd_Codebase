# Numerical check of the flow theorem: single resource type, q=1.
# Network: for each hour h and node n: in(n,h) -> mid(n,h) [cap cfix, lower L(n,h)]
# mid -> out via two parallel arcs: reward arc cap creq cost -Mpen, free arc cost 0
# stay: out(n,h)->in(n,h+1) cost 0; move: out(n,h)->hubin(h) cost cmove ; hubin->hubout cap Mmax ; hubout -> in(n',h+1) cost 0
# supply at in(n,0) = b_n ; sink from out(n,H-1).
import numpy as np, itertools
from scipy.optimize import linprog
from scipy.sparse import lil_matrix
def build(N,H,b,creq,cfix,Mmax,L,cmove=1.0,M=100.0,q=None):
    arcs=[]  # (tail, head, lo, hi, cost)
    V={}
    def v(k):
        if k not in V: V[k]=len(V)
        return V[k]
    for h in range(H):
        for n in range(N):
            arcs.append((v(('in',n,h)),v(('mid',n,h)),L[n][h],cfix[n],0.0))
            arcs.append((v(('mid',n,h)),v(('out',n,h)),0,creq[n][h],-M))
            arcs.append((v(('mid',n,h)),v(('out',n,h)),0,None,0.0))
        if h<H-1:
            arcs.append((v(('hin',h)),v(('hout',h)),0,Mmax,0.0))
            for n in range(N):
                arcs.append((v(('out',n,h)),v(('in',n,h+1)),0,None,0.0))
                arcs.append((v(('out',n,h)),v(('hin',h)),0,None,cmove))
                arcs.append((v(('hout',h)),v(('in',n,h+1)),0,None,0.0))
    S=v('S'); T=v('T')
    for n in range(N):
        arcs.append((S,v(('in',n,0)),b[n],b[n],0.0))
        arcs.append((v(('out',n,H-1)),T,0,None,0.0))
    nV=len(V); A=lil_matrix((nV,len(arcs)))
    for j,(t,hd,lo,hi,c) in enumerate(arcs):
        A[t,j]-=1; A[hd,j]+=1
    rhs=np.zeros(nV); tot=sum(b); rhs[S]=-tot; rhs[T]=tot
    res=linprog([a[4] for a in arcs],A_eq=A.tocsr(),b_eq=rhs,bounds=[(a[2],a[3]) for a in arcs],method='highs')
    return res
rng=np.random.default_rng(3); frac=0; runs=0; nvars=[]
for it in range(200):
    N=int(rng.integers(3,11)); H=int(rng.integers(6,13))
    b=rng.integers(0,5,N); creq=rng.integers(0,6,(N,H)); cfix=rng.integers(3,9,N)
    L=np.zeros((N,H),int); L[0,1:4]=np.minimum(1,b.sum())  # 'ward-round' lower bound
    res=build(N,H,b,creq,cfix,int(rng.integers(1,6)),L)
    if res.status!=0: continue
    runs+=1; nvars.append(len(res.x))
    if np.max(np.abs(res.x-np.round(res.x)))>1e-7: frac+=1
print("feasible LPs",runs,"fractional vertex solutions",frac,"vars min/max",min(nvars),max(nvars))
