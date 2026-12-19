"""Placement and interpolation on the nine simulated elevations."""
import numpy as np

angles=np.arange(-15,2,2,dtype=float)
grid=-24.8+np.arange(16)*4*26.8/63
slots=np.array([6,7,8,9,10,12,13,14,15])
methods=['linear9','idw9','gauss9','edge9','linear10']
def require(ok,msg):
    if not ok: raise ValueError(msg)
def build(v):
    warp=np.zeros((16,1024),np.float32)
    warp[slots]=v
    maps={k:warp.copy() for k in methods}
    for s in range(6,16):
        a=grid[s]
        j=np.searchsorted(angles,a)
        require(0<j<9,'out of range')
        t=(a-angles[j-1])/2
        left,right=v[j-1],v[j]
        valid=(left>0)&(right>0)
        linear=(1-t)*left+t*right
        if s==11:
            maps['linear10'][s,valid]=linear[valid]
            continue
        require(np.array_equal(warp[s],left if t<.5 else right),'slot mismatch')
        w=t*t/(t*t+(1-t)**2)
        g=1/(1+np.exp(2*(1-2*t)))
        for k,x in [('linear9',linear),('linear10',linear),('idw9',(1-w)*left+w*right),
                    ('gauss9',(1-g)*left+g*right),('edge9',np.where(abs(left-right)<=1.,linear,warp[s]))]:
            maps[k][s,valid]=x[valid]
    for k,x in maps.items():
        require(np.isfinite(x).all() and x.min()>=0 and x.max()<=80.001,k)
        if k!='linear10': require(np.array_equal(x>0,warp>0),k+' mask')
    return maps


def place(values):
    if values.shape != (9, 1024) or not np.isfinite(values).all():
        raise ValueError('Expected nine finite range rows of 1024 columns')
    order = np.zeros((16,1024), np.float32)
    order[:9] = values
    warp = np.zeros_like(order)
    warp[slots] = values
    return dict(order9=order, warp9=warp, **build(values))


def register(prediction, shift, margin=3):
    if prediction.shape != (64,1024) or not 0 <= abs(shift) <= margin < 32:
        raise ValueError('Shift must fit inside the common evaluation margin')
    aligned = np.zeros_like(prediction)
    aligned[margin:64-margin] = prediction[margin-shift:64-margin-shift]
    return aligned
