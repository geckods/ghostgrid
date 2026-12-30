"""Read-only parser of Assetto Corsa kn5 models: textures, materials, meshes in world coordinates (y up)."""
import struct,sys
from pathlib import Path
import numpy as np
class R:
    def __init__(s,b): s.b=b; s.p=0
    def u(s,f): v=struct.unpack_from('<'+f,s.b,s.p); s.p+=struct.calcsize('<'+f); return v if len(v)>1 else v[0]
    def st(s): n=s.u('I'); v=s.b[s.p:s.p+n].decode('utf8','replace'); s.p+=n; return v
def load(path):
    r=R(Path(path).read_bytes()); assert r.b[:6]==b'sc6969'; r.p=6; v=r.u('I'); 
    if v>5: r.u('I')
    T={}
    for _ in range(r.u('I')):
        r.u('I'); n=r.st(); k=r.u('I'); T[n]=r.b[r.p:r.p+k]; r.p+=k
    M=[]
    for _ in range(r.u('I')):
        m=dict(name=r.st(),shader=r.st()); m['blend'],m['atest']=r.u('BB'); m['depth']=r.u('I') if v>4 else 0; m['prop']={}
        for _ in range(r.u('I')): k=r.st(); a=r.u('f'); r.p+=36; m['prop'][k]=a
        m['tex']={}
        for _ in range(r.u('I')): k=r.st(); r.u('I'); m['tex'][k]=r.st()
        M.append(m)
    out=[]
    def node(P):
        c=r.u('I'); name=r.st(); nc=r.u('I'); act=r.u('B'); X=P
        if c==1: X=np.array(r.u('16f')).reshape(4,4)@P
        elif c in(2,3):
            shadow,vis,trans=r.u('BBB'); skin=c==3
            if skin:
                for _ in range(r.u('I')): r.st(); r.p+=64
            nv=r.u('I'); s=76 if skin else 44; V=np.frombuffer(r.b,np.uint8,nv*s,r.p).reshape(nv,s)[:,:32].copy().view('<f4'); r.p+=nv*s
            ni=r.u('I'); I=np.frombuffer(r.b,'<u2',ni,r.p).copy(); r.p+=ni*2; mat,layer=r.u('II'); lin,lout=r.u('ff'); rend=True
            if not skin: r.p+=16; rend=bool(r.u('B'))
            else: pass
            out.append(dict(name=name,mat=mat,pos=np.c_[V[:,:3],np.ones(nv)]@P[:,:3],nor=V[:,3:6]@P[:3,:3],uv=V[:,6:8],idx=I,render=rend and act and vis,trans=trans,lin=lin,lout=lout,active=act))
        for _ in range(nc): node(X)
    sys.setrecursionlimit(10000); node(np.eye(4)); return dict(version=v,tex=T,mat=M,mesh=out,left=len(r.b)-r.p)
