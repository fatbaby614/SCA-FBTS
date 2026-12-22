"""Optional F3/O1 accelerator. Reuse only epoch-local filtering and OAS across folds.
A direct reference fold must agree before any unused jobs can be supplied.
Do not overwrite any started or finished single-fold job.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC
from scipy.ndimage import uniform_filter1d
from run_brb_matched_montage import reference
from data_loader_sleep import load_sleep_dataset
from algorithms_collection import get_algorithm, apply_bandpass_filter

def fit(cov,fold,k,y):
    test=np.flatnonzero(fold==k)
    train=np.flatnonzero(fold!=k)
    X=[];Z=[]
    for v in cov:
        mapper=TangentSpace(metric='riemann')
        X.append(mapper.fit_transform(v[train],y[train]))
        Z.append(mapper.transform(v[test]))
    fs=SelectKBest(f_classif,k=24)
    model=SVC(kernel='rbf',C=1.0,probability=True,class_weight='balanced',random_state=42,cache_size=1600)
    model.fit(fs.fit_transform(np.hstack(X),y[train]),y[train])
    np.testing.assert_array_equal(model.classes_,np.arange(5))
    raw=model.predict_proba(fs.transform(np.hstack(Z)))
    pred=uniform_filter1d(raw,3,axis=0,mode='reflect').argmax(1)
    pred[raw.argmax(1)==1]=1
    return test,raw,pred

def main(args):
    y,who,fold,target=reference()
    saved=json.loads((args.out/'config_rf_sca.json').read_text())
    model=get_algorithm('SCA-FBTS',2,3000,5,fs=100)
    assert model.estimator=='oas' and model.metric=='riemann' and model.n_features>=24
    X,t,meta=load_sleep_dataset('isruc',data_path=str(args.data_root/'ISRUC-SLEEP'),
                                subjects=list(range(1,41)),select_channels=['F3','O1'])
    np.testing.assert_array_equal(t,y)
    np.testing.assert_array_equal(meta.subject.astype(str),who)
    sha=hashlib.sha256(memoryview(np.ascontiguousarray(X)).cast('B')).hexdigest()
    assert sha==saved['input_sha']
    cov=[]
    for lo,hi in model.freq_bands:
        est=Covariances(estimator='oas')
        parts=[]
        for i in range(0,len(y),256):
            z=apply_bandpass_filter(X[i:i+256],lo,hi,100)
            np.testing.assert_array_equal(z[0],apply_bandpass_filter(X[i],lo,hi,100))
            parts.append(est.transform(z))
        cov.append(np.concatenate(parts))
        print(lo,hi,'cached',time.ctime())
    del X
    test,prob,pred=fit(cov,fold,0,y)
    print('Check against untouched direct fold 0',time.ctime())
    anchor=args.out/'matched_sca_0.npz'
    until=time.monotonic()+5400
    while not anchor.is_file() and time.monotonic()<until:
        time.sleep(15)
    with np.load(anchor) as original:
        np.testing.assert_array_equal(original['test'],test)
        np.testing.assert_array_equal(original['y_pred'],pred)
        np.testing.assert_allclose(original['raw'],prob,rtol=1e-10,atol=1e-10)
        maxdiff=float(np.max(abs(original['raw']-prob)))
    print('Fold 0 validation: predictions identical; max probability error',maxdiff)
    made=[]
    for k in [4,3,2,1]:
        out=args.out/f'matched_sca_{k}.npz'
        busy=out.with_suffix('.log')
        if out.exists() or busy.exists():continue
        print('Training fold',k,time.ctime())
        test,prob,pred=fit(cov,fold,k,y)
        if out.exists() or busy.exists():continue
        tmp=out.with_suffix('.candidate.npz')
        np.savez_compressed(tmp,test=test,subject=who[test],y_true=y[test],y_pred=pred,raw=prob,fold=fold[test],target=target[test],cached_oas=True)
        if not busy.exists() and not out.exists():
            os.link(tmp,out)
            made.append(k)
        tmp.unlink()
    (args.out/'config_matched_cache.json').write_text(json.dumps(dict(input_sha=sha,fold0_max_raw_delta=maxdiff,
             fold0_label_delta=0,folds_using_epoch_cache=made),indent=2))
    print('FINISHED cached folds',made,time.ctime())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
