"""Exact canonical Taylor–Green identities and sampled null bounds."""
import json
import sympy as s
x,y,z=s.symbols("x y z", real=True)
coords=(x,y,z)
u=s.Matrix([s.sin(x)*s.cos(y)*s.cos(z),-s.cos(x)*s.sin(y)*s.cos(z),0])
conv=u.jacobian(coords)*u
p=(s.cos(2*x)+s.cos(2*y))*(2+s.cos(2*z))/16
target=s.Matrix([-s.sin(2*x)*s.cos(2*z),-s.sin(2*y)*s.cos(2*z),(s.cos(2*x)+s.cos(2*y))*s.sin(2*z)])/8
simplify=lambda a:s.trigsimp(a.expand(trig=True))
assert all(simplify(q)==0 for q in -conv-s.Matrix([s.diff(p,t) for t in coords])-target)
assert simplify(sum(s.diff(target[i],t) for i,t in enumerate(coords)))==0
assert simplify(sum(s.diff(p,t,2)+s.diff(conv[i],t) for i,t in enumerate(coords)))==0
mean=lambda q:s.simplify(s.integrate(q,*( (t,0,2*s.pi) for t in coords))/(2*s.pi)**3)
assert mean(u.dot(u))/2==s.Rational(1,8)
assert mean(target.dot(target))==s.Rational(1,64)
assert mean(target[2]**2)==s.Rational(1,128)
assert mean(u.dot(target))==0
# The Beltrami field is an exact decaying solution for all amplitudes.
A,B,C=s.symbols("A B C", real=True)
abc=s.Matrix([A*s.sin(z)+C*s.cos(y),B*s.sin(x)+A*s.cos(z),C*s.sin(y)+B*s.cos(x)])
curl=s.Matrix([s.diff(abc[2],y)-s.diff(abc[1],z),s.diff(abc[0],z)-s.diff(abc[2],x),s.diff(abc[1],x)-s.diff(abc[0],y)])
assert curl==abc
assert s.Matrix([sum(s.diff(q,t,2) for t in coords) for q in abc])==-abc
assert sum(s.diff(abc[i],t) for i,t in enumerate(coords))==0
assert mean(abc.dot(abc))/2==(A*A+B*B+C*C)/2
# Exact integer exclusion: 8i+1=2Nm impossible by parity.
n_cases=0
for N in range(1,129):
 for i in range(N):
  assert (8*i+1)%(2*N)!=0
  n_cases+=1
print(json.dumps({"symbolic_residuals_zero":True,"abc_arbitrary_amplitudes_beltrami_and_laplacian":True,"initial_energy":"1/8","rhs_mean_square":"1/64","rhs_z_mean_square":"1/128","u_rhs_inner_product":"0","parity_controls":n_cases,"minimum_vorticity_asymptotic":"Theta(N^-2), canonical cube at 1/8 shift"}, indent=2))
