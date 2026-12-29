"""Exact finite indexing, Hermitian multiplicity, and Leray witnesses."""
from fractions import Fraction as Q
import hashlib,json
from pathlib import Path
import tarskian as t

products=[]
def mul(a,b):
    a,b=int(a),int(b)
    assert a>=0 and b>=0
    products.append((a,b,a*b))
    return a*b
def eq(a,b):
    a,b=Q(a),Q(b)
    assert a==b
    # Python Fraction performs signed arithmetic; checked engine independently
    # replays finite unsigned cross-products of magnitudes, not a DFT proof.
    assert mul(abs(a.numerator),b.denominator)==mul(abs(b.numerator),a.denominator)

ind=0; paired=0
for n in range(1,129):
    ks=[i if i<(n+1)//2 else i-n for i in range(n)]
    assert ks==[next(k for k in range(-n//2-1,n//2+1) if k%n==i and -(n//2)<=k<=(n-1)//2) for i in range(n)]
    assert sorted(k%n for k in ks)==list(range(n))
    ind+=n
    # Padding injects every retained signed mode into padded DFT index.
    m=3*n//2
    assert len({k%m for k in ks})==n
    if n%2: assert ks[n//2]==n//2
    w=[1 if iz==0 or (n%2==0 and iz==n//2) else 2 for iz in range(n//2+1)]
    assert sum(w)==n
    for j,weight in enumerate(w):
        assert weight==len({j,(-j)%n})
        paired+=1
        mul(weight,n)
# Physical k=(2,1,0), arbitrary integer vector (1,2,0).
k=(2,1,0);u=(Q(1),Q(2),Q(0))
k2=sum(v*v for v in k); dot=sum(a*b for a,b in zip(k,u))
proj=tuple(a-Q(b)*dot/k2 for a,b in zip(u,k))
assert proj==(Q(-3,5),Q(6,5),Q(0))
eq(sum(a*b for a,b in zip(k,proj)),0)
eq(sum(a*a for a in u),sum(a*a for a in proj)+dot*dot/k2)
# For the real cosine on a 5³ grid, retained z=2 coefficient N/2 is doubled.
ntot=mul(mul(5,5),5)
energy=Q(1,2)*2*Q(ntot,2)**2/ntot**2
eq(energy,Q(1,4))
# Odd dealiased cos(2x)cos(x): low Fourier coefficients = N/4 each.
eq(Q(ntot,4),Q(125,4))
# Non-unit box L=π, mode (3,3,0) has k²=72 and shell index round(sqrt(72))=8.
eq(mul(6,6)+mul(6,6),72)
assert 7**2<72<9**2
# Conjugacy compatibility on z=0, excluding even Nyquist faces.
orbits=0
for n in (5,8,9):
    def mode(i): return i if i<n//2+n%2 else i-n
    for i in range(n):
        for j in range(n):
            if n%2==0 and (i==n//2 or j==n//2): continue
            k=(mode(i),mode(j),0)
            p=((-i)%n,(-j)%n,0)
            kp=(mode(p[0]),mode(p[1]),0)
            assert kp==tuple(-v for v in k)
            k2=sum(v*v for v in k)
            if not k2: continue
            # Exact projection P(-k)=P(k), acting on real and imaginary parts.
            def project_exact(v,a):
                dot=sum(x*y for x,y in zip(v,a))
                return tuple(x-y*Q(dot,k2) for x,y in zip(a,v))
            re=(Q(1),Q(-2),Q(3));im=(Q(-3),Q(4),Q(2))
            for x,y in zip(project_exact(k,re),project_exact(kp,re)):eq(x,y)
            for x,y in zip(project_exact(k,im),project_exact(kp,tuple(-v for v in im))):eq(x,-y)
            orbits+=1
# Physical k²=2 is not the square of rounded shell 1.
nu=Q(1,8);energy=Q(1,4)
eq(2*nu*2*energy,nu)
eq(2*nu*1*energy,nu/2)
print("Checked indexing",ind,"plane contracts",paired,"unsigned replay products",len(products))
ctx=t.context_new();N=len(products)
a,b,o=(t.alloc(ctx,N) for _ in range(3));p=t.program_new(ctx); assert all((ctx,a,b,o,p))
for op,arg in [(1,0),(2,0),(5,0)]: assert t.program_push(ctx,p,op,arg)==0
assert t.program_seal(ctx,p)==0
for i,(x,y,want) in enumerate(products): assert t.set(ctx,a,i,x)==t.set(ctx,b,i,y)==0
assert t.wait(ctx,t.submit(ctx,p,a,b,o))==0
for i,(_,_,want) in enumerate(products): assert t.get(ctx,o,i)==want
for h in (a,b,o):assert t.free(ctx,h)==0
assert t.program_drop(ctx,p)==t.context_drop(ctx)==0
d={"schema":"vonkarman-spectral-contract-v1","dimensions":list(range(1,129)),"full_index_cases":ind,"r2c_plane_cases":paired,
   "leray":{"physical_k":[2,1,0],"input":[str(v) for v in u],"correct":[str(v) for v in proj],"old":["7/10","21/10","0"]},
   "odd_real_cosine_energy":{"correct":"1/4","old":"1/8"},
   "odd_dealiased_low_coefficient":{"correct":"125/4","old":"125/8"},
   "non_unit_box_shell":{"physical_squared_magnitude":72,"correct_shell":8},
   "real_plane_projector_cases":orbits,"exact_modal_dissipation":"1/8","shell_center_approximation":"1/16","tarskian_checked_unsigned_products":N,"scope":"Finite exact indexing and arithmetic witnesses, not a proof of the FFT implementation or fluid solution."}
f=Path("vonkarman-spectral-contract-receipt.json");f.write_text(json.dumps(d,indent=2)+"\n")
print(hashlib.sha256(f.read_bytes()).hexdigest())
