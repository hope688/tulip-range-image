import numpy as np

def measure(p,g):
 if p.shape != (1024,) or g.shape != (1024,) or not np.isfinite(p).all(): raise ValueError('bad row')
 p=np.where((p>=2)&(p<=80),p,0.).astype(float)
 m=g>0;v=(p>0)&m
 err=abs(p-g)
 return [int(m.sum()),int(v.sum()),int(((err<=.1)&v).sum()),int(((err<=.5)&v).sum()),err[m].sum(),err[v].sum(),int(((p>0)&~m).sum())]
def project(p,j):
    x,y,z=p.T
    d=np.linalg.norm(p,axis=1)
    az=np.degrees(np.arctan2(x,y))
    col=(512-np.trunc((az-90)/.3515625).astype(int))%1024
    m=(d>=2)&(d<=80)
    im=np.full((16,1024),np.inf,'f')
    np.minimum.at(im,(j[m],col[m]),d[m]);im[~np.isfinite(im)]=0
    return im
