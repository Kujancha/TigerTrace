# Post-hoc analysis of the first Kaggle run (results_old/evaluation). Run from the repo root:
#   python analysis/first_run_analysis.py
# Bootstrap over test identities, 768->128 random projection, query-difficulty quartiles, concatenation.
# Exploratory: written after the test results were seen.
import json,sys,glob,os
import numpy as np
sys.path.insert(0,'src/tiger_reid')
import importlib.util
sp=importlib.util.spec_from_file_location('m','src/tiger_reid/metrics.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
E='results_old/evaluation/'
def load(n):
    d=np.load(E+n+'/embeddings.npz',allow_pickle=False)
    return d['embeddings'],[dict(filename=str(f),identity=str(i),role=str(r)) for f,i,r in zip(d['filenames'],d['identities'],d['roles'])]
P,rows=load('pretrained_features')
L=['triplet_hard','multi_similarity','proxy_anchor'];S=[42,43,44]
Z={}
for l in L:
    for s in S:
        z,r=load(f'{l}_seed{s}'); assert r==rows; Z[l,s]=z
print('files',[r['filename'] for r in rows[:12]],'n',len(rows),P.shape)
print('== training')
for l in L:
    for s in S:
        h=json.load(open(E+f'{l}_seed{s}/history.json')); e=json.load(open(E+f'{l}_seed{s}/evaluation.json'))
        b=max(h,key=lambda r:r['val_map'])
        print(l,s,'epochs',len(h),'best',b['epoch'],'val r1 %.3f map %.3f'%(b['val_rank1'],b['val_map']),'loss',['%.3f'%r['train_loss'] for r in h][:3],'..%.4f'%h[-1]['train_loss'],'valmap',['%.3f'%r['val_map'] for r in h],'TEST %.3f %.3f'%(e['summary']['rank1'],e['summary']['map']))
R0=m.retrieval(P,rows); R={k:m.retrieval(z,rows) for k,z in Z.items()}
f=lambda s:'r1 %.2f r5 %.2f map %.2f microR1 %.2f microMap %.2f'%tuple(100*s[k] for k in ['rank1','rank5','map','micro_rank1','micro_map'])
print('pre',f(R0['summary']))
for l in L: print(l,f({k:np.mean([R[l,s]['summary'][k] for s in S]) for k in R0['summary']}))
print('== identity bootstrap: method(mean seeds) - pretrained')
ids=sorted(R0['per_identity']); rng=np.random.default_rng(0); B=rng.integers(0,len(ids),(20000,len(ids)))
def pi(l,k): return np.mean([[R[l,s]['per_identity'][i][k] for i in ids] for s in S],0)
def ci(d): b=d[B].mean(1); return '%.2f [%.2f, %.2f]'%(100*d.mean(),*100*np.percentile(b,[2.5,97.5]))
for k in ['rank1','map']:
    p=np.array([R0['per_identity'][i][k] for i in ids])
    for l in L: d=pi(l,k)-p; print(k,l,ci(d),'better/worse/same ids',(d>1e-9).sum(),(d<-1e-9).sum(),(abs(d)<=1e-9).sum())
    print(k,'PA-triplet',ci(pi('proxy_anchor',k)-pi('triplet_hard',k)),'PA-MS',ci(pi('proxy_anchor',k)-pi('multi_similarity',k)))
print('== random projection of pretrained to 128 (20 draws)')
a=[m.retrieval(P@rng.standard_normal((768,128)).astype('f4'),rows)['summary'] for _ in range(20)]
print({k:'%.2f+-%.2f'%(100*np.mean([x[k] for x in a]),100*np.std([x[k] for x in a],ddof=1)) for k in ['rank1','rank5','map']})
print('== by query difficulty: pretrained cos-sim to best TRUE gallery image')
gi=[i for i,r in enumerate(rows) if r['role']=='gallery'];qi=[i for i,r in enumerate(rows) if r['role']=='query']
g=np.array([rows[i]['identity'] for i in gi]);q=np.array([rows[i]['identity'] for i in qi])
def sim(z): return z[qi]@z[gi].T
PN=P/np.linalg.norm(P,axis=1,keepdims=True)
SP=sim(PN);same=q[:,None]==g[None]
mx=np.where(same,SP,-9).max(1);mn=np.where(same,SP,9).min(1);neg=np.where(~same,SP,-9).max(1)
print('true-best quantiles',np.percentile(mx,[5,25,50,75,95]),'true-worst',np.percentile(mn,[5,25,50,75,95]),'best-negative',np.percentile(neg,[5,25,50,75,95]))
def qv(res,k): return np.array([ (x['rank']==1) if k=='r1' else x['ap'] for x in res['queries']],float)
qs=np.quantile(mx,[0,.25,.5,.75,1]); 
for j in range(4):
    M=(mx>=qs[j])&((mx<qs[j+1]) if j<3 else True)
    print('Q%d n=%d sim %.2f-%.2f'%(j+1,M.sum(),qs[j],qs[j+1]),'pre r1 %.1f ap %.1f'%(100*qv(R0,'r1')[M].mean(),100*qv(R0,'ap')[M].mean()),*['| %s %.1f %.1f'%(l,*[100*np.mean([qv(R[l,s],k)[M].mean() for s in S]) for k in ['r1','ap']]) for l in L])
print('== worst-case positive only (remove the most pretrained-similar true ref): R1 over remaining refs')
def hard(z,drop):
    z=z/np.linalg.norm(z,axis=1,keepdims=True);s=sim(z).copy();s[np.arange(len(q)),drop]=-9
    ok=g[s.argmax(1)]==q; return np.mean([ok[q==i].mean() for i in ids])*100
drop=np.where(same,SP,-9).argmax(1)
print('pre %.2f'%hard(P,drop),{l:'%.2f'%np.mean([hard(Z[l,s],drop) for s in S]) for l in L})
print('== concat pretrained + finetuned (exploratory)')
for l in L: print(l,f({k:np.mean([m.retrieval(np.hstack([PN,Z[l,s]]),rows)['summary'][k] for s in S]) for k in R0['summary']}))
