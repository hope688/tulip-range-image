import numpy as np
C=2*np.cos(np.deg2rad(2.))
def predict(x,h):
    # x has no row h. Keys are physical beam IDs.
    assert h not in x and 1<=h<=7
    a,b=x[h-1],x[h+1]
    both=(a>0)&(b>0)
    lin=np.where(both,(a+b)/2,np.maximum(a,b))
    a,b=a.astype(float),b.astype(float)
    mid=np.divide(C*a*b,a+b,out=np.zeros_like(a),where=both)
    plane=np.where(both,mid,lin)
    use=both&(abs(a-b)>.5)
    chosen=np.zeros_like(a);count=np.zeros_like(a,dtype=int)
    for s in [-1,1]:
        if h+3*s not in x: continue
        u,v,w=(x[h+j*s].astype(float) for j in (1,2,3))
        # for equally spaced rays q0+q2=2*cos(delta)*q1 where q=1/r
        with np.errstate(divide='ignore',invalid='ignore'):
            target=u*v/(C*v-u)
            third=u*v/(C*u-v)
        ok=use&(u>0)&(v>0)&(w>0)&(abs(third-w)<=.15)&(target>=2)&(target<=80)
        ok&=(target>=np.minimum(a,b)-.5)&(target<=np.maximum(a,b)+.5)
        chosen[ok]=target[ok];count+=ok
    edge=np.where(count==1,chosen,plane)
    return {'linear':lin,'plane':plane,'edge':edge}
