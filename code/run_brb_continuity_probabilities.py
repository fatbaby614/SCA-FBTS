"""Rebuild OOF pre-smoothing scores under the original five subject folds.
Single-epoch covariances may be cached. No transformations learned outside training folds.
Run from repository root with PYTHONPATH=code and one BLAS thread per worker.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse, json, time, hashlib
from importlib.metadata import version
import numpy as np
from scipy.ndimage import uniform_filter1d
from sklearn.feature_selection import SelectKBest,f_classif
from sklearn.svm import SVC
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
import algorithms_collection as alg
from data_loader_sleep import load_sleep_dataset
ROOT=Path('results/common')
REF={'sleep_edf':'sleep_edf/2ch/20261218_fast','isruc':'isruc/6ch/20261218_162957','dreams':'dreams/2ch/20261219_022329'}

def raw_oas(args,db,model,y,people):
    cache=ROOT/'band_analysis_oof/sleep_edf/cov_cache_20261218_fast.npz'
    if db=='sleep_edf' and cache.exists():
        desc=json.loads(cache.with_suffix('.json').read_text())
        assert desc['channel_subsets'][0]==[0,1] and desc['channel_names']==['EEG Fpz-Cz','EEG Pz-Oz']
        assert [tuple(x[:2]) for x in desc['bands']]==list(model.freq_bands)
        with np.load(cache) as dat:
            np.testing.assert_array_equal(dat['y'],y)
            np.testing.assert_array_equal(dat['subject'].astype(str),people)
            return [dat[f'cov_0_{i}'] for i in range(8)]
    base={'isruc':'ISRUC-SLEEP','dreams':'DREAMS/DatabasePatients','sleep_edf':'sleep-edf-database-expanded-1.0.0'}[db]
    people_arg={'isruc':list(range(1,41)),'dreams':list(range(27)),'sleep_edf':None}
    kwargs={'select_channels':['EEG Fpz-Cz','EEG Pz-Oz']} if db=='sleep_edf' else {}
    x,t,meta=load_sleep_dataset(db,data_path=str(args.data_root/base),subjects=people_arg[db],**kwargs)
    assert x.shape==(len(y),6 if db=='isruc' else 2,3000)
    np.testing.assert_array_equal(t,y)
    np.testing.assert_array_equal(meta.subject.astype(str),people)
    def band(bounds):
        lo,hi=bounds
        estimator=Covariances(estimator='oas')
        blocks=[]
        for j in range(0,len(x),256):
            filt=alg.apply_bandpass_filter(x[j:j+256],lo,hi,100)
            if j==0:
                np.testing.assert_array_equal(filt[0],alg.apply_bandpass_filter(x[0],lo,hi,100))
            blocks.append(estimator.transform(filt))
        print(db,bounds,'OAS',time.ctime(),flush=True)
        return np.concatenate(blocks)
    with ThreadPoolExecutor(args.jobs) as pool:return list(pool.map(band,model.freq_bands))

def main(args,db):
    ref=ROOT/'channel_analysis_oof'/REF[db]/'oof/all_channels.npz'
    with np.load(ref,allow_pickle=True) as dat:
        y,people,fold,arch=dat['y_true'].astype(np.int64),dat['subject'].astype(str),dat['fold'],dat['y_pred']
    assert np.array_equal(np.unique(fold),np.arange(5))
    model=alg.get_algorithm('SCA-FBTS',6 if db=='isruc' else 2,3000,5,fs=100)
    assert model.estimator=='oas' and model.metric=='riemann' and model.n_features==100 and model.class_weight=='balanced'
    print(db,len(y),time.ctime(),flush=True)
    cov=raw_oas(args,db,model,y,people)
    meta=dict(dataset=db,epochs=len(y),folds=5,seed=42,versions={s:version(s) for s in ['numpy','pyriemann','scipy','scikit-learn']},
              cov_sha256=[hashlib.sha256(np.ascontiguousarray(c).tobytes()).hexdigest() for c in cov],
              reference=ref.as_posix(),reference_sha=hashlib.sha256(ref.read_bytes()).hexdigest())
    (args.out/f'config_probability_{db}.json').write_text(json.dumps(meta,indent=2))
    def train(k):
        dest=args.out/f'prob_{db}_{k}.npz'
        train=np.flatnonzero(fold!=k);test=np.flatnonzero(fold==k)
        assert set(people[train]).isdisjoint(people[test])
        if dest.exists():
            with np.load(dest) as old:
                np.testing.assert_array_equal(test,old['test'])
                np.testing.assert_array_equal(arch[test],old['historical'])
            return
        st=time.monotonic()
        xtr=[];xte=[]
        for c in cov:
            mapper=TangentSpace(metric='riemann')
            xtr.append(mapper.fit_transform(c[train],y[train]))
            xte.append(mapper.transform(c[test]))
        X=np.hstack(xtr);Xt=np.hstack(xte)
        sf=SelectKBest(f_classif,k=min(X.shape[1],100))
        clf=SVC(kernel='rbf',C=1.0,class_weight='balanced',probability=True,random_state=42,cache_size=args.cache)
        print(db,k,'fit',len(train),time.ctime(),flush=True)
        clf.fit(sf.fit_transform(X,y[train]),y[train])
        np.testing.assert_array_equal(clf.classes_,np.arange(5))
        raw=clf.predict_proba(sf.transform(Xt))
        pred=uniform_filter1d(raw,size=3,axis=0,mode='reflect').argmax(1)
        pred[raw.argmax(1)==1]=1
        n=int(np.sum(pred!=arch[test]))
        file=dest.with_suffix('.failed.npz' if n else '.partial.npz')
        np.savez_compressed(file,test=test,raw=raw,historical=pred,y_true=y[test],fold=fold[test],subject=people[test])
        print(db,k,'mismatch',n,'elapsed',round(time.monotonic()-st),time.ctime(),flush=True)
        if n:raise ValueError('Cannot reproduce historical predictions')
        file.replace(dest)
    with ThreadPoolExecutor(args.jobs) as pool:list(pool.map(train,range(5)))
    print('FINISHED',db,time.ctime(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--data-root',type=Path,default=Path.home()/'datasets')
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--cache',type=int,default=4096)
    p.add_argument('--db',choices=REF,nargs='+',default=list(REF))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for db in args.db:main(args,db)
