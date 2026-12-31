"""Assetto Corsa kn5 models: ``load`` reads textures, materials and meshes in world coordinates (y up); ``write`` makes a small new one."""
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
            nv=r.u('I'); s=76 if skin else 44; at=r.p; V=np.frombuffer(r.b,np.uint8,nv*s,r.p).reshape(nv,s)[:,:32].copy().view('<f4'); r.p+=nv*s
            ni=r.u('I'); I=np.frombuffer(r.b,'<u2',ni,r.p).copy(); r.p+=ni*2; mat,layer=r.u('II'); lin,lout=r.u('ff'); rend=True
            if not skin: r.p+=16; rend=bool(r.u('B'))
            else: pass
            out.append(dict(name=name,mat=mat,pos=np.c_[V[:,:3],np.ones(nv)]@P[:,:3],nor=V[:,3:6]@P[:3,:3],uv=V[:,6:8],idx=I,render=rend and act and vis,trans=trans,lin=lin,lout=lout,active=act,at=at,size=s,frame=P))
        for _ in range(nc): node(X)
    sys.setrecursionlimit(10000); node(np.eye(4)); return dict(version=v,tex=T,mat=M,mesh=out,left=len(r.b)-r.p)


def write(path, tex, mats, meshes, solid=None, empties=()):
    """A new model: ``tex`` {name: bytes}, ``mats`` dicts (name, shader, prop, tex, blend, atest), ``meshes`` dicts (name, mat, mesh = places, normals, uv, triangles),
    ``empties`` (name, 4x4 matrix, rows)."""
    import io
    from PIL import Image
    tex = dict(tex)
    for n, c in (solid or {}).items():
        f = io.BytesIO(); Image.new("RGBA", (4, 4), c).save(f, "PNG"); tex[n + ".png"] = f.getvalue()
    I = lambda *v: struct.pack("<%dI" % len(v), *v)
    S = lambda s: I(len(s.encode())) + s.encode()
    o = [b"sc6969", I(5, len(tex))]
    for n, b in tex.items():
        o += [I(1), S(n), I(len(b)), b]
    o.append(I(len(mats)))
    for m in mats:
        o += [S(m["name"]), S(m["shader"]), struct.pack("<BBI", m.get("blend", 0), m.get("atest", 0), 0), I(len(m["prop"]))]
        o += [S(k) + struct.pack("<f", v) + bytes(36) for k, v in m["prop"].items()]
        o += [I(len(m["tex"]))] + [S(k) + I(j) + S(v) for j, (k, v) in enumerate(m["tex"].items())]
    o += [I(1), S("root"), I(len(meshes) + len(empties)), b"\1", np.eye(4, dtype="<f4").tobytes()]
    for n, at in empties:                               # places without a shape: where the game puts cars
        o += [I(1), S(n), I(0), b"\1", np.asarray(at, "<f4").tobytes()]
    for m in meshes:
        P, N, U, tri = m["mesh"]
        assert len(P) < 65536
        T = np.cross(N, [0, 0, 1.0]); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-6)
        mid = (P.min(0) + P.max(0)) / 2
        o += [I(2), S(m["name"]), I(0), b"\1", bytes([m.get("shadow", 1), 1, m.get("trans", 0)]), I(len(P)), np.column_stack([P, N, U, T]).astype("<f4").tobytes(), I(len(tri)), np.asarray(tri, "<u2").tobytes(),
              I(m["mat"], m.get("layer", 0)), struct.pack("<ff", 0, 0), struct.pack("<4f", *mid, float(np.linalg.norm(P - mid, axis=1).max())), b"\1"]
    Path(path).write_bytes(b"".join(o))


def patch(path, out, meshes, drop=()):
    """The same model with the places of its points changed: ``meshes`` as ``load`` gave them, with new ``pos``."""
    b = bytearray(Path(path).read_bytes())
    for m in meshes:
        n = len(m["pos"])
        if not n: continue
        V = np.frombuffer(b, np.uint8, n * m["size"], m["at"]).reshape(n, m["size"])
        old = V[:, :12].copy().view("<f4")
        world = np.c_[old, np.ones(n)] @ m["frame"][:, :3]
        k = np.abs(world - m["pos"]).max(1) > 1e-4
        if k.any():
            new = (np.c_[m["pos"][k], np.ones(k.sum())] @ np.linalg.inv(m["frame"]))[:, :3]
            V[k, :12] = new.astype("<f4").copy().view(np.uint8).reshape(-1, 12)
            if m["size"] == 44:                            # its bounding ball: after the triangles, material, layer and two distances
                q = m["at"] + n * 44; q += 4 + 2 * struct.unpack_from("<I", b, q)[0] + 16
                P = V[:, :12].copy().view("<f4"); mid = (P.min(0) + P.max(0)) / 2
                struct.pack_into("<4f", b, q, *mid, float(np.linalg.norm(P - mid, axis=1).max()))
    Path(out).write_bytes(b)
