"""Shared utilities for structure-reference, trajectory and supplementary A/B studies."""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
from pathlib import Path
from contextlib import contextmanager, ExitStack
import csv, hashlib, json, os, random
import numpy as np

BASE=_PGD_ROOT
DATA=BASE/'four_generators_unified_earlystop_1000AI_20261126/data'
PAIRS=BASE/'structure_reference_pairsAI'
AB=BASE/'structure_AB45AI'
CURRENT=BASE/'data/runs/generators/original_flow_epoch200AI/run01/PGD_Diff/weightsAI/last.ckpt'
KW=dict(n_timestep=200,beta_schedule='linear',beta_start=1e-7,beta_end=.01,temperature=.1,
        learning_rate_struct=.001,learning_rate_seq=.001,learning_rate_cont=.001)
AA='ACDEFGHIKLMNPQRSTVWY'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()

def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write(p,rows):
    rows=list(rows)
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['empty']);w.writeheader();w.writerows(rows)

def dump(p,obj):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)

def newdir(name):
    p=(BASE/name).resolve();assert p.parent==BASE,'Use a simple new output folder name'
    p.mkdir(exist_ok=False);return p

def seed(n):
    import torch
    random.seed(n);np.random.seed(n);torch.manual_seed(n);torch.cuda.manual_seed_all(n)

def stable_seed(key,repeat=0,t=0):return (int(hashlib.sha256(key.encode()).hexdigest()[:8],16)+repeat*200+t)%2**32

def align(moving,anchor):
    x=np.asarray(moving,dtype=float);y=np.asarray(anchor,dtype=float)
    cx=x[:,0].mean(0);cy=y[:,0].mean(0)
    u,_,vh=np.linalg.svd((x[:,0]-cx).T@(y[:,0]-cy));d=np.eye(3);d[-1,-1]=np.sign(np.linalg.det(u@vh))
    return ((x-cx)@(u@d@vh)+cy).astype('float32')

def edge_set(e):return set(map(tuple,np.asarray(e).T.tolist()))
def jaccard(a,b):return len(a&b)/len(a|b) if a|b else 1.

def interval(values):
    x=np.asarray(values,dtype=float);assert np.isfinite(x).all()
    if len(x)<2:return float(x.mean()),None,None
    z=np.random.default_rng(2026).choice(x,size=(2000,len(x)),replace=True).mean(1)
    lo,hi=np.quantile(z,[.025,.975]);return float(x.mean()),float(lo),float(hi)

def verify_bundle():
    d=json.loads((PAIRS/'complete.json').read_text(encoding='utf-8'))
    for p,h in d['input_hashes'].items():assert sha(p)==h,'Structure input changed: '+p
    assert sha(PAIRS/'manifest.csv')==d['manifest_sha256']
    assert sha(PAIRS/'coordinatesAI.npz')==d['coordinates_sha256']
    return read(PAIRS/'manifest.csv')

@contextmanager
def native_model(checkpoint=None,esmc='full'):
    import sys,torch
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True);torch.set_num_threads(4)
    import original_flow_common as original
    os.chdir(BASE/'data/runs/generators/original_flow_epoch200AI/run01/PGD_Diff');sys.path.insert(0,str(original.REPOS['PGD_Diff']))
    checkpoint=Path(checkpoint).resolve() if checkpoint else CURRENT
    h=sha(checkpoint)
    with ExitStack() as stack:
        if esmc=='full':
            from esmc_feature_client import shared_client
            client=shared_client();stack.callback(client.close)
            import util.embed.sequence as features
            features.get_esmc_embedding_from_peptide=lambda s:np.asarray(client(s),dtype=np.float32)
        elif esmc=='zero':
            import util.embed.sequence as features
            features.get_esmc_embedding_from_peptide=lambda s:np.zeros((len(s),1152),dtype=np.float32)
        else:assert esmc=='none'
        from models.PGD_Diff import PGD_Diff
        import models.PGD_Diff as native
        native.tqdm=lambda x:x
        model=PGD_Diff.load_from_checkpoint(str(checkpoint),map_location='cuda',strict=True,**KW).cuda().eval()
        model.seq_constant_data=model.seq_constant_data.cuda()
        assert model.num_timestep==200
        try:yield model
        finally:assert sha(checkpoint)==h,'Checkpoint changed during evaluation'

_exclusions={}
def geometry(pos):
    """Broad backbone screen on raw CA,C,N,O coordinates; not MolProbity."""
    q=np.asarray(pos,float);assert q.ndim==3 and q.shape[1:]==(4,3)
    n=len(q);finite=bool(np.isfinite(q).all())
    if not finite:return dict(finite=0,bond_outlier_fraction=1.,angle_outlier_fraction=1.,peptide_breaks=n-1,close_contacts=-1,screen_valid=0)
    lengths=[np.linalg.norm(q[:,2]-q[:,0],axis=-1),np.linalg.norm(q[:,0]-q[:,1],axis=-1),np.linalg.norm(q[:,1]-q[:,3],axis=-1)]
    tests=[(lengths[0],1.30,1.60),(lengths[1],1.35,1.65),(lengths[2],1.10,1.40)]
    peptide=np.linalg.norm(q[:-1,1]-q[1:,2],axis=-1);tests.append((peptide,1.15,1.55))
    bad=sum(int(((v<lo)|(v>hi)).sum()) for v,lo,hi in tests);total=sum(len(v) for v,_,_ in tests)
    angles=[]
    for i,j,k,lo,hi in [(2,0,1,95,125),(0,1,3,105,135)]:
        u=q[:,i]-q[:,j];v=q[:,k]-q[:,j];den=np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1)
        a=np.degrees(np.arccos(np.clip(np.sum(u*v,axis=-1)/np.maximum(den,1e-30),-1,1)))
        angles.append((a,den,lo,hi))
    anglebad=sum(int(((a<lo)|(a>hi)|(den<1e-12)).sum()) for a,den,lo,hi in angles)
    if n not in _exclusions:
        adj=np.zeros((4*n,4*n),bool)
        for r in range(n):
            for a,b in [(2,0),(0,1),(1,3)]:adj[4*r+a,4*r+b]=adj[4*r+b,4*r+a]=True
            if r+1<n:adj[4*r+1,4*(r+1)+2]=adj[4*(r+1)+2,4*r+1]=True
        excluded=adj|((adj.astype('int32')@adj.astype('int32'))>0)|np.eye(4*n,dtype=bool)
        _exclusions[n]=np.triu(~excluded,k=1)
    xyz=q.reshape(-1,3);distance=np.linalg.norm(xyz[:,None]-xyz[None,:],axis=-1)
    clashes=int(((distance<1.5)&_exclusions[n]).sum());breaks=int((peptide>1.8).sum())
    return dict(finite=1,bond_outlier_fraction=bad/total,angle_outlier_fraction=anglebad/(2*n),peptide_breaks=breaks,
                close_contacts=clashes,close_contacts_per100_atoms=100*clashes/(4*n),screen_valid=int(bad==0 and anglebad==0 and breaks==0 and clashes==0))

def write_backbone(p,sequence,pos):
    from FigureS4_S5_structure_metrics import AA3
    names={v:k for k,v in AA3.items()};lines=['REMARK Raw model backbone; no relaxation; B-factor is not pLDDT.']
    serial=1
    for i,(aa,atoms) in enumerate(zip(sequence,pos),1):
        for name,xyz in zip(['CA','C','N','O'],atoms):
            x,y,z=xyz;lines.append(f'ATOM  {serial:5d} {name:^4s} {names[aa]:3s} A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {name[0]:>2s}')
            serial+=1
    Path(p).write_text('\n'.join(lines+['TER','END'])+'\n',encoding='utf-8')
