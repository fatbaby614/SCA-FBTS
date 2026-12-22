"""Reconstruct actual retained epoch onsets from the original scoring files.
No physiological traces are written. Align each time grid to the exact OOF order.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from audit_jsr_recordings import audit_dreams,audit_isruc,audit_sleep_edf,digest
from run_brb_continuity_probabilities import REF,ROOT

def build(db,root,out):
    with np.load(ROOT/'channel_analysis_oof'/REF[db]/'oof/all_channels.npz',allow_pickle=True) as z:
        who=z['subject'].astype(str)
        y=z['y_true'].astype(int)
        folds=z['fold'].astype(int)
        pred=z['y_pred'].astype(int)
    records=who.copy()
    if db=='sleep_edf':
        order=np.argsort(folds,kind='stable')
        path=Path('results/phase2/fair_baseline/sleep_edf/20261123_093953/predictions/SCA-FBTS-full_seed42.npz')
        with np.load(path,allow_pickle=True) as original:
            for key,col in [('y_true',y),('subject',who),('fold',folds),('y_pred',pred)]:
                np.testing.assert_array_equal(original[key].astype(col.dtype),col[order])
            records=original['record_id'].astype(str)[np.argsort(order)]
    times=np.full(len(y),-1,dtype=np.int64)
    supported={}
    rows=[]
    for rec in np.unique(records):
        ix=np.flatnonzero(records==rec)
        assert (np.diff(ix)==1).all() and len(set(folds[ix]))==1 and len(set(who[ix]))==1
        supported[rec]=dict(n=len(ix),reference_sha256=digest(y[ix]))
    def visit(rec,starts,truth):
        assert rec in supported
        ix=np.flatnonzero(records==rec)
        np.testing.assert_array_equal(truth,y[ix])
        assert (times[ix]==-1).all()
        assert np.array_equal(starts,starts.astype(np.int64))
        assert np.all(np.diff(starts)>=30)
        times[ix]=starts
        rows.append(dict(db=db,record=rec,n=len(ix),n_gaps=int((np.diff(starts)!=30).sum()),
                   before_s=int(starts[0]),end_s=int(starts[-1]+30),truth_sha256=digest(truth)))
    frame=pd.DataFrame.from_dict(supported,orient='index')
    if db=='dreams':audit_dreams(root/'DREAMS/DatabasePatients',frame,visit)
    if db=='isruc':audit_isruc(root/'ISRUC-SLEEP/subgroup1',frame,visit)
    if db=='sleep_edf':audit_sleep_edf(root/'sleep-edf-database-expanded-1.0.0/sleep-cassette',visit,frame.reference_sha256.to_dict())
    assert (times>=0).all()
    pd.DataFrame(rows).to_csv(out/f'grid_{db}.csv',index=False)
    np.savez_compressed(out/f'grid_{db}.npz',subject=who,record=records,fold=folds,y_true=y,onset_s=times)
    print(db,len(who),len(np.unique(who)),len(rows),'gaps',sum(row['n_gaps'] for row in rows),flush=True)

if __name__=='__main__':
    pa=argparse.ArgumentParser()
    pa.add_argument('--out',type=Path,required=True)
    pa.add_argument('--data-root',type=Path,required=True)
    args=pa.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for db in REF:build(db,args.data_root,args.out)
    print('FINISHED grids')
