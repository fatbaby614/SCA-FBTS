"""Matched ISRUC comparator. Run at repository root, --out is a new private run directory.
Loads F3 then O1, uses the archived six-channel folds. No source training or target tuning.
Deep uses the frozen-transfer wrapper default cap (150) and seed 42 in each fold.
"""
import argparse, hashlib, json, os, sys, time, tempfile, subprocess
from pathlib import Path
from importlib.metadata import version
from concurrent.futures import ThreadPoolExecutor
import numpy as np

BASE=Path('results/common')
MODELS={'deep':'DeepSleepNet','rf':'HandcraftedFeatures+RF','sca':'SCA-FBTS'}
def reference():
    ref=BASE/'channel_analysis_oof/isruc/6ch/20261218_162957/oof/all_channels.npz'
    with np.load(ref,allow_pickle=True) as z:
        y=z['y_true'].astype(np.int64)
        who=z['subject'].astype(str)
        fold=z['fold'].astype(int)
    assert len(y)==35366 and len(set(who))==39 and set(fold)==set(range(5))
    cross=BASE/'brb_recheck/cross_dataset_20261218_095451'
    target=np.isin(who,[str(i) for i in range(1,20) if i!=8])
    assert target.sum()==16248 and len(set(who[target]))==18
    for algo in MODELS.values():
        with np.load(cross/('cross_dataset_predictions_'+algo.replace('+','_')+'.npz'),allow_pickle=True) as zz:
            np.testing.assert_array_equal(zz['subject'].astype(str),who[target])
            np.testing.assert_array_equal(zz['y_true'],y[target])
    return y,who,fold,target

def worker(args):
    import torch
    torch.set_num_threads(1)
    from algorithms_collection import get_algorithm
    y,who,fold,target=reference()
    X=np.load(args.input,mmap_mode='r')
    tr=np.flatnonzero(fold!=args.fold)
    te=np.flatnonzero(fold==args.fold)
    assert not set(who[tr]) & set(who[te])
    print('START',time.ctime(),args.model,args.fold,'train/test',len(tr),len(te),'shape',X.shape,'dtype',X.dtype,flush=True)
    result=args.out/f'matched_{args.model}_{args.fold}.npz'
    if result.exists():
        with np.load(result) as old:
            assert np.array_equal(old['test'],te) and np.array_equal(old['y_true'],y[te])
        return
    model=get_algorithm(MODELS[args.model],n_channels=2,n_times=3000,n_classes=5,fs=100)
    if args.model=='deep':
        assert torch.cuda.is_available() and model.device.type=='cuda'
    if args.model=='rf':
        model.clf.set_params(n_jobs=1)
        assert model.clf.n_estimators==300 and model.clf.class_weight=='balanced_subsample'
    t=time.monotonic()
    model.fit(X[tr],y[tr])
    pred=model.predict(X[te])
    assert len(pred)==len(te) and np.isin(pred,range(5)).all()
    extra={}
    if args.model=='deep':
        extra['epochs']=len(model.clf.history)
        extra['loss']=np.array([d['train_loss'] for d in model.clf.history])
        assert 0<extra['epochs']<=150 and np.isfinite(extra['loss']).all()
    if args.model=='sca':
        model.temporal_smoothing=False
        raw=model.predict_proba(X[te])
        from scipy.ndimage import uniform_filter1d
        protected=uniform_filter1d(raw,3,axis=0,mode='reflect').argmax(1)
        protected[raw.argmax(1)==1]=1
        assert np.array_equal(protected,pred)
        extra['raw']=raw
    tmp=result.with_suffix('.partial.npz')
    np.savez_compressed(tmp,test=te,subject=who[te],fold=fold[te],y_true=y[te],y_pred=pred,target=target[te],**extra)
    tmp.replace(result)
    print('DONE',time.ctime(),args.model,args.fold,round(time.monotonic()-t,1),'s',extra.get('epochs',''),flush=True)

def main(args):
    from data_loader_sleep import load_sleep_dataset
    import algorithms_collection
    y,who,fold,target=reference()
    X,ref,meta=load_sleep_dataset('isruc',data_path=str(args.data_root/'ISRUC-SLEEP'),
                                 subjects=list(range(1,41)),select_channels=['F3','O1'])
    assert X.shape==(35366,2,3000)
    np.testing.assert_array_equal(ref,y)
    np.testing.assert_array_equal(meta.subject.astype(str),who)
    for p in np.unique(who):
        assert len(set(fold[who==p]))==1
        assert (np.diff(meta.epoch.to_numpy()[who==p])==1).all()
    print('Aligned',X.shape,X.dtype,'target',X[target].std(axis=(0,2)),flush=True)
    jobs=[(a,k) for k in range(5) for a in args.models if not (args.out/f'matched_{a}_{k}.npz').exists()]
    tag='_'.join(args.models)
    info=dict(versions={v:version(v) for v in ['numpy','scipy','scikit-learn','torch','braindecode','pyriemann']},
        model_hash=hashlib.sha256(Path(algorithms_collection.__file__).read_bytes()).hexdigest(),
        input_sha=hashlib.sha256(memoryview(np.ascontiguousarray(X)).cast('B')).hexdigest(),
        fold_sha=hashlib.sha256(fold.tobytes()).hexdigest(),shape=X.shape,channels=['F3','O1'],seed=42,
        source_cap=150,n=39,target_n=18,folds=5,jobs=jobs)
    (args.out/f'config_{tag}.json').write_text(json.dumps(info,indent=2))
    def launch(job):
        a,k=job
        with (args.out/f'matched_{a}_{k}.log').open('a') as out:
            return subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--out',str(args.out),
                            '--input',str(fn),'--model',a,'--fold',str(k)],stdout=out,stderr=subprocess.STDOUT).returncode
    with tempfile.TemporaryDirectory(prefix='brb_match_',dir='/dev/shm' if Path('/dev/shm').exists() and os.statvfs('/dev/shm').f_bavail*os.statvfs('/dev/shm').f_frsize>X.nbytes+5_000_000_000 else None) as dd:
        fn=Path(dd)/'X.npy'
        np.save(fn,X)
        del X
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:rc=list(pool.map(launch,jobs))
    print('Results',list(zip(jobs,rc)),flush=True)
    if any(rc):raise RuntimeError('Inspect individual logs')
    print('FINISHED',tag,time.ctime())

if __name__=='__main__':
    pa=argparse.ArgumentParser()
    pa.add_argument('--out',type=Path,required=True)
    pa.add_argument('--data-root',type=Path,default=Path.home()/'datasets')
    pa.add_argument('--jobs',type=int,default=2)
    pa.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    pa.add_argument('--model',choices=MODELS)
    pa.add_argument('--input',type=Path)
    pa.add_argument('--fold',type=int)
    args=pa.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.input:worker(args)
    else:main(args)
