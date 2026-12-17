"""Exploratory curated-distribution benchmark: original centroid filter -> grouped split -> train augmentation.
Test contributes to curation; NOT an untouched estimate on original population.
"""
import os
os.environ.update(USE_TF='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
from pathlib import Path
import re,json,random,importlib.util,subprocess,hashlib
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from scipy.optimize import milp,Bounds,LinearConstraint
from Bio.Align import PairwiseAligner

HERE=Path(__file__).resolve().parent
import argparse
BASE=HERE.parent/'06_tissue'
OLD=BASE/'grouping'
RAW=BASE/'prefix_training_data.txt'
T=['blood','brain','breast','cervix','liver','lung','prostate','skin']
AA=set('ACDEFGHIKLMNPQRSTVWY')

def write(d,name):d.to_csv(OUT/name,index=False,encoding='utf-8-sig')
def fasta(seqs,path,prefix):path.write_text(''.join('>%s%05d\n%s\n'%(prefix,i,s) for i,s in enumerate(seqs)),encoding='utf-8')

def main():
    global OUT, SOURCE, DATA
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--tools',type=Path,required=True)
    args=parser.parse_args()
    OUT=SOURCE=args.output.resolve()
    DATA=OUT/'mlp_reference'
    OUT.mkdir(parents=True,exist_ok=False)
    parents=defaultdict(set);nraw=0
    for line in RAW.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():continue
        nraw+=1;m=re.fullmatch(r'\s*\[([^\]]+)\]\s*([A-Za-z]+)\s*',line);assert m
        s=m[2].upper();t=m[1].strip().lower()
        if 5<=len(s)<=50 and set(s)<=AA:parents[s].add(t)
    seqs=sorted(s for s in parents if parents[s]&set(T));assert len(seqs)==958
    with np.load(BASE/'curation/original958_ESM2_embeddings.npz',allow_pickle=False) as cached:
        if cached['sequences'].tolist()!=seqs: raise ValueError('ESM2 sequence order mismatch')
        X=cached['embeddings']
    # One vote per unique sequence-label membership; raw repeated rows do not overweight centroids.
    membership=np.array([[t in parents[s] for t in T] for s in seqs]);rows,cols=np.where(membership)
    scaler=StandardScaler().fit(X[rows]);Z=scaler.transform(X)
    centers=np.stack([Z[membership[:,j]].mean(0) for j in range(8)])
    distances=np.linalg.norm(Z[:,None,:]-centers[None,:,:],axis=-1);decisions=[];chosen={}
    for j,t in enumerate(T):
        members=np.flatnonzero(membership[:,j]);other=distances[:,[k for k in range(8) if k!=j]].min(1)
        passed=members[distances[members,j]<other[members]]
        ordered=passed[np.argsort(distances[passed,j],kind='stable')];keep=ordered[:max(1,int(.85*len(ordered)))] if len(ordered) else []
        kept=set(keep)
        for i in members:decisions.append(dict(sequence=seqs[i],tissue=t,own_distance=distances[i,j],nearest_other_distance=other[i],boundary_pass=bool(distances[i,j]<other[i]),retained=i in kept))
        for i in keep:
            assert seqs[i] not in chosen;chosen[seqs[i]]=t
    write(pd.DataFrame(decisions),'centroid_decisions.csv')
    old=pd.read_csv(OLD/'mother_split_manifest.csv').set_index('sequence')
    curated=pd.DataFrame([dict(sequence=s,length=len(s),selected_tissue=t,original_tissues=';'.join(sorted(parents[s])),group_id=old.loc[s,'group_id']) for s,t in sorted(chosen.items())])
    assert len(curated)>0
    groups=sorted(curated.group_id.unique());D=9;G=len(groups)
    counts=np.array([[int((curated.group_id==g).sum())]+[int(((curated.group_id==g)&(curated.selected_tissue==t)).sum()) for t in T] for g in groups],float).T
    desired=.2*counts.sum(1);objective=np.r_[np.zeros(G),1/np.maximum(desired,1),1/np.maximum(desired,1)]
    objective[G]=objective[G+D]=2/max(desired[0],1)
    fit=milp(objective,integrality=np.r_[np.ones(G),np.zeros(2*D)],bounds=Bounds(np.zeros(G+2*D),np.r_[np.ones(G),np.full(2*D,np.inf)]),constraints=LinearConstraint(np.c_[counts,np.eye(D),-np.eye(D)],desired,desired),options={'time_limit':30,'mip_rel_gap':.001})
    assert fit.x is not None
    testgroups={g for g,x in zip(groups,fit.x[:G]) if x>.5}
    curated['split']=np.where(curated.group_id.isin(testgroups),'test','train');write(curated,'curated_split_manifest.csv')
    train=curated[curated.split=='train'];test=curated[curated.split=='test'];write(train,'train_original.csv');write(test,'test_original.csv')
    # Native conservative augmenter; train only, no second centroid selection.
    augpath=HERE/'augment.py';spec=importlib.util.spec_from_file_location('native_aug',augpath);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    random.seed(2025);aug=module.ConservativeAugmenter(replace_prob=.15);expanded=[]
    for r in train.itertuples():
        for k in range(4):expanded.append(dict(sequence=r.sequence if k==0 else aug.augment(r.sequence),tissue=r.selected_tissue,parent_sequence=r.sequence,augmentation_index=k))
    d=pd.DataFrame(expanded);write(d,'train_augmentation_lineage.csv')
    general=set(pd.read_csv(HERE.parent/'04_benchmark/original_inputs/manifest.csv').sequence)
    # Preserve previous training policy: remove exact generic overlaps after augmentation.
    genericblocked=set(d.sequence)&general
    align=PairwiseAligner();align.mode='global';align.match_score=2;align.mismatch_score=-1;align.open_gap_score=-3;align.extend_gap_score=-.5
    def near(q,r):
        if q==r:return True
        if min(len(q),len(r))/max(len(q),len(r))<.8:return False
        co=align.align(q,r)[0].coordinates;matches=paired=0
        for k in range(co.shape[1]-1):
            qs,qe=int(co[0,k]),int(co[0,k+1]);rs,re_=int(co[1,k]),int(co[1,k+1])
            if qe>qs and re_>rs:paired+=qe-qs;matches+=sum(a==b for a,b in zip(q[qs:qe],r[rs:re_]))
        return matches/min(len(q),len(r))>=.9-1e-12 and min(paired/len(q),paired/len(r))>=.8-1e-12
    blocked={s for s in sorted(set(d.sequence)) if any(near(s,r) for r in test.sequence)}
    # Bidirectional CD-HIT-2D check. Remove training-side hits only, preserve test.
    from filter_tissue_against_general import parse_cdhit
    check=[]
    for iteration in range(30):
        candidates=sorted(set(d.sequence)-genericblocked-blocked);new=set()
        assert candidates
        tf=OUT/'test.fasta';qf=OUT/'train_check.fasta';fasta(test.sequence.tolist(),tf,'R');fasta(candidates,qf,'T')
        for direction,ref,query in [('forward',tf,qf),('reverse',qf,tf)]:
            dest=OUT/f'check_{iteration}_{direction}AI.fa'
            cmd=[str(args.tools/'cd-hit-2dAI.exe'),'-i',str(ref),'-i2',str(query),'-o',str(dest),'-c','.9','-n','2','-l','4','-G','1','-aS','.8','-aL','.8','-s2','0','-S2','999999','-g','1','-T','2','-M','2000','-d','0']
            with open(str(dest)+'.log','w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
            hits,_=parse_cdhit(Path(str(dest)+'.clstr'));found={candidates[int(s[1:])] for s in hits};new.update(found);check.append(dict(iteration=iteration,direction=direction,matches=len(found)))
        if not new:break
        blocked.update(new)
    else:raise RuntimeError('Cross check did not converge')
    labels=d.groupby('sequence').tissue.agg(lambda a:set(a));conflicts=set(labels[labels.map(len)>1].index)
    eligible=d[~d.sequence.isin(genericblocked|blocked|conflicts)]
    final=eligible.groupby(['sequence','tissue'],as_index=False).agg(parent_sequences=('parent_sequence',lambda a:';'.join(sorted(set(a)))))
    write(final,'train_augmented_final.csv')
    write(pd.DataFrame([dict(sequence=s,exact_general=s in genericblocked,test_neighbour=s in blocked,conflicting_augmented_labels=s in conflicts) for s in sorted(genericblocked|blocked|conflicts)]),'excluded_train_sequences.csv')
    counts=[]
    for t in T:counts.append(dict(tissue=t,raw_original_memberships=int(membership[:,T.index(t)].sum()),after_centroid=int((curated.selected_tissue==t).sum()),train_original=int((train.selected_tissue==t).sum()),test_original=int((test.selected_tissue==t).sum()),train_augmented_unique_before_exclusion=d[d.tissue==t].sequence.nunique(),train_final_unique=int((final.tissue==t).sum())))
    write(pd.DataFrame(counts),'counts.csv');fasta(final.sequence.tolist(),OUT/'train_final.fasta','TRAIN')
    report=dict(completed=True,raw_records=nraw,original_unique=958,after_centroid=len(curated),train_original=len(train),test_original=len(test),train_augmented_final=len(final),cross_checks=check,test_exact_general_overlap=len(set(test.sequence)&general),centroid_fit_scope='All958 original mother sequences before split; unique sequence-label weighted; eight target tissues; own centroid strictly nearest, retain closest85% of passing label memberships',split='Inherited similarity groups of958 mothers; grouped approximate80:20 by selected tissue; no ESM2-based split search',augmentation='Train only;3 conservative variants plus original;replace_prob0.15;seed2025;no second centroid filter',limitations=['Curated test contributes to centroid fitting/selection; not untouched generalization evidence.','Postfilter single label does not invalidate other original annotations.','Mutated sequences have inherited labels, no new activity validation.','Previous test split replaced for this exploratory experiment only; historical results preserved.'],source_sha256=hashlib.sha256(RAW.read_bytes()).hexdigest())
    (OUT/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(pd.DataFrame(counts).to_string(index=False),flush=True);print(json.dumps(report,indent=2),flush=True)

    prepare()

def prepare():
    if (DATA/'preparation_done.json').exists():return
    DATA.mkdir(exist_ok=False)
    mothers=pd.read_csv(SOURCE/'train_original.csv');children=pd.read_csv(SOURCE/'train_augmented_final.csv');test=pd.read_csv(SOURCE/'test_original.csv')
    group=mothers.set_index('sequence').group_id.to_dict();parent={g:g for g in set(group.values())}
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    for ps in children.parent_sequences:
        gs=[group[s] for s in ps.split(';')]
        for g in gs[1:]:parent[find(g)]=find(gs[0])
    mothers['family']=mothers.group_id.map(find)
    children['family']=children.parent_sequences.map(lambda s:find(group[s.split(';')[0]]))
    groups=sorted(mothers.family.unique());G=len(groups);D=9
    counts=np.array([[int((mothers.family==g).sum())]+[int(((mothers.family==g)&(mothers.selected_tissue==t)).sum()) for t in T] for g in groups],float).T
    desired=.1*counts.sum(1);cost=np.r_[np.zeros(G),1/np.maximum(desired,1),1/np.maximum(desired,1)]
    # Keep at least one real mother of every tissue outside development validation.
    constraints=[LinearConstraint(np.c_[counts,np.eye(D),-np.eye(D)],desired,desired),LinearConstraint(np.c_[counts,np.zeros((D,2*D))],np.zeros(D),counts.sum(1)-1)]
    solution=milp(cost,integrality=np.r_[np.ones(G),np.zeros(2*D)],bounds=Bounds(np.zeros(G+2*D),np.r_[np.ones(G),np.full(2*D,np.inf)]),constraints=constraints,options={'time_limit':30,'mip_rel_gap':.001})
    assert solution.x is not None
    held={g for g,x in zip(groups,solution.x[:G]) if x>.5}
    dev=mothers[mothers.family.isin(held)].copy();fit=children[~children.family.isin(held)].copy()
    assert len(dev)>0 and len(fit)>0
    fit['labels']=fit.tissue;fit['parent']=fit.parent_sequences
    dev['labels']=dev.selected_tissue;dev['parent']=dev.sequence
    test['target8_tissues']=test.selected_tissue
    assert not(set(fit.sequence)&set(dev.sequence)) and not(set(fit.sequence)&set(test.sequence)) and not(set(dev.sequence)&set(test.sequence))
    fit.to_csv(DATA/'train.csv',index=False);dev.to_csv(DATA/'development_original.csv',index=False);test.to_csv(DATA/'test_original_multilabel.csv',index=False)
    mothers['target8_tissues']=mothers.selected_tissue;mothers.to_csv(DATA/'eligible_original_mothers.csv',index=False)
    mothers['role']=np.where(mothers.family.isin(held),'validation','fit_parent');mothers.to_csv(DATA/'mother_development_split.csv',index=False)
    counts_out=pd.DataFrame([dict(tissue=t,fit_augmented=int(fit.labels.eq(t).sum()),development_real=int(dev.labels.eq(t).sum()),test_real=int(test.selected_tissue.eq(t).sum())) for t in T]);counts_out.to_csv(DATA/'counts.csv',index=False)
    report=dict(train_pool=len(children),n_fit=len(fit),n_real_development=len(dev),n_test=len(test),excluded_augmented_validation_family_records=len(children)-len(fit),seed=2025,scope='Exploratory centroid-curated task. Curation preceded all splits; validation/test are not untouched from feature selection. Real development mothers; no descendant of held validation family enters fitting.',counts=counts_out.to_dict('records'))
    (DATA/'preparation_done.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
