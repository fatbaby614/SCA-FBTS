"""Recompute BRB continuity sensitivity and matched F3/O1 comparisons.
Run from the root. Historical predictions stay fixed. No raw EEG is required here.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from sklearn.metrics import cohen_kappa_score, f1_score
R=Path('results/common')
DEFAULT=R/'brb_recheck/followup_20261222'
REF={'sleep_edf':'sleep_edf/2ch/20261218_fast','isruc':'isruc/6ch/20261218_162957','dreams':'dreams/2ch/20261219_022329'}
STAGES=['W','N1','N2','N3','REM']
MODELS={'rf':'HandcraftedFeatures+RF','sca':'SCA-FBTS','deep':'DeepSleepNet'}
METRICS=['accuracy','kappa','macro_f1']+[s+'_f1' for s in STAGES]+['wake_share','balanced_accuracy']
def load_np(path,archive=False):
    with np.load(path,allow_pickle=archive) as z:
        return {k:(z[k].astype(str) if k in ('record','subject') else z[k]) for k in z.files}
def score(y,p):
    assert len(y)>0 and len(y)==len(p)
    assert np.isin(p,range(5)).all()
    mat=np.bincount(y.astype(int)*5+p.astype(int),minlength=25).reshape(5,5)
    ref=mat.sum(axis=1);calls=mat.sum(axis=0)
    total=ref+calls
    by_stage=np.divide(200.*np.diag(mat),total,out=np.full(5,np.nan),where=total!=0)
    chance=(calls/len(y))@(ref/len(y))
    acc=np.mean(y==p)
    mf=float(np.nanmean(by_stage))
    kap=(acc-chance)/(1.-chance)
    if len(y)>4000:
        np.testing.assert_allclose(mf,100*f1_score(y,p,average='macro'),rtol=1e-10)
        np.testing.assert_allclose(kap,cohen_kappa_score(y,p),rtol=1e-10)
    balanced=100.*np.mean(np.diag(mat)[ref>0]/ref[ref>0])
    return dict(zip(METRICS,[100.*acc,kap,mf,*by_stage,100.*calls[0]/len(y),balanced]))
def csv(out,stem,rows):
    pd.DataFrame(rows).to_csv(out/(stem+'.csv'),index=False,float_format='%.12g')
def verify_grid(raw,db):
    z=load_np(R/'channel_analysis_oof'/REF[db]/'oof/all_channels.npz',True)
    g=load_np(raw/f'grid_{db}.npz')
    for key in ['fold','subject','y_true']:
        np.testing.assert_array_equal(z[key],g[key])
    z.update(g)
    for who in np.unique(z['subject']):
        assert len(np.unique(z['fold'][z['subject']==who]))==1
    # Optional independent comparison with the earlier local scored-grid archive.
    source=Path('results/scored_sleep_duration')
    old=(source/'per_recording.csv').exists() and (source/'internal_gaps.csv').exists()
    if old:
        rr=pd.read_csv(source/'per_recording.csv',dtype={'record':str}).query('model=="SCA-FBTS" and dataset==@db').set_index('record')
        gaps=pd.read_csv(source/'internal_gaps.csv',dtype={'record':str}).query('dataset==@db')
        assert set(rr.index)==set(g['record'])
    counts=0
    for rec in np.unique(z['record']):
        t=g['onset_s'][g['record']==rec]
        assert np.all(np.diff(t)>=30)
        counts+=np.count_nonzero(np.diff(t)!=30)
        if old:
            times=np.arange(rr.loc[rec].start_s,rr.loc[rec].end_exclusive_s,30)
            for gap in gaps[gaps.record==rec].itertuples():
                times=times[(times<gap.gap_start_s)|(times>=gap.gap_end_s)]
            np.testing.assert_array_equal(times,t)
    assert counts=={'sleep_edf':109,'isruc':0,'dreams':17}[db]
    print('GRID',db,len(z['y_true']),len(np.unique(z['record'])),counts,'independent_check',old)
    return z
def split_smooth(prob,who,rec,stamp,rule):
    reset=(who[1:]!=who[:-1])|(rec[1:]!=rec[:-1])
    if rule=='continuous':
        reset|=np.diff(stamp)!=30
    if rule=='historical':
        reset[:]=False
    cuts=np.r_[0,np.flatnonzero(reset)+1,len(who)]
    result=np.full(len(who),-1,dtype=np.int8)
    for i,j in zip(cuts[:-1],cuts[1:]):
        u=prob[i:j]
        averaged=uniform_filter1d(u,size=3,axis=0,mode='reflect')
        result[i:j]=np.where(u.argmax(1)==1,1,averaged.argmax(1))
        # A separately expressed three-neighbour rule with edge replication.
        direct=u+np.vstack([u[0],u[:-1]])+np.vstack([u[1:],u[-1]])
        np.testing.assert_array_equal(result[i:j],np.where(u.argmax(1)==1,1,direct.argmax(1)))
    adjacent=np.zeros(len(result),bool)
    adjacent[cuts[1:-1]-1]=True
    adjacent[cuts[1:-1]]=True
    return result,adjacent
def continuity(raw,out,db,z):
    y=z['y_true'];fold=z['fold'];who=z['subject'];record=z['record'];time=z['onset_s']
    rules=['historical','record','continuous']
    predictions={k:np.full(len(y),-1,dtype=np.int8) for k in rules}
    masks={k:np.zeros(len(y),bool) for k in ('record','gap','union')}
    per_fold=[];per_subject=[];summaries=[];changes=[];diffs=[]
    for f in range(5):
        ix=np.flatnonzero(fold==f)
        u=load_np(raw/f'prob_{db}_{f}.npz')
        np.testing.assert_array_equal(u['test'],ix)
        for k in ['subject','fold','y_true']:np.testing.assert_array_equal(u[k],z[k][ix])
        prob=u['raw']
        assert prob.shape==(len(ix),5) and np.isfinite(prob).all() and prob.min()>=0
        np.testing.assert_allclose(prob.sum(1),1.,atol=1e-8)
        for rule in rules:
            p,adj=split_smooth(prob,who[ix],record[ix],time[ix],rule)
            predictions[rule][ix]=p
            if rule=='historical':
                np.testing.assert_array_equal(p,z['y_pred'][ix])
                np.testing.assert_array_equal(p,u['historical'])
            if rule=='record':masks['record'][ix]=adj
            if rule=='continuous':masks['union'][ix]=adj
            per_fold.append(dict(db=db,rule=rule,fold=f,epochs=len(ix),**score(y[ix],p)))
        boundaries=(record[ix][1:]!=record[ix][:-1])|(who[ix][1:]!=who[ix][:-1])
        gap=(~boundaries)&(np.diff(time[ix])!=30)
        masks['gap'][ix]=np.r_[gap,False]|np.r_[False,gap]
    assert (masks['union']==(masks['gap']|masks['record'])).all()
    if db!='sleep_edf':
        old=Path('results/jsr/scoring_followup_20261203')/db/'held_out.npz'
        if old.exists():
            chk=load_np(old,True)
            np.testing.assert_array_equal(chk['historical_rule'],predictions['historical'])
            np.testing.assert_array_equal(chk['protected'],predictions['record'])
    for rule,p in predictions.items():
        for subj in np.unique(who):
            ix=who==subj
            per_subject.append(dict(db=db,subject=subj,rule=rule,epochs=int(ix.sum()),**score(y[ix],p[ix])))
        for name,table in [('fold_mean',per_fold),('participant_mean',per_subject),('pooled',None)]:
            met=score(y,p) if table is None else pd.DataFrame(table).query('rule==@rule')[METRICS].mean().to_dict()
            summaries.append(dict(db=db,rule=rule,summary=name,**met))
    for left,right,boundary in [('historical','record','record'),('record','continuous','gap'),('historical','continuous','union')]:
        first=predictions[left];second=predictions[right];different=first!=second
        assert not (different&~masks[boundary]).any()
        gain=different&(second==y);loss=different&(first==y)
        table=pd.DataFrame(summaries).query('summary=="fold_mean"').set_index('rule')
        delta=table.loc[right,METRICS].astype(float)-table.loc[left,METRICS].astype(float)
        diffs.append(dict(db=db,contrast=boundary,previous=left,current=right,epochs=len(y),
              exposed=int(masks[boundary].sum()),changed=int(different.sum()),participants=int(len(np.unique(who[different]))),
              records=int(len(np.unique(record[different]))),corrected=int(gain.sum()),new_errors=int(loss.sum()),
              wrong_to_wrong=int((different&~gain&~loss).sum()),**delta.to_dict()))
        for i in np.where(different)[0]:
            changes.append(dict(db=db,contrast=boundary,subject=who[i],record=record[i],fold=fold[i],
                  onset_s=time[i],truth=STAGES[y[i]],before=STAGES[first[i]],after=STAGES[second[i]]))
    print('CONTINUITY',db,[(v['contrast'],v['changed'],v['accuracy'],v['macro_f1']) for v in diffs])
    for stem,arr in [('summary',summaries),('contrasts',diffs),('folds',per_fold),('people',per_subject),('events',changes)]:
        csv(out,db+'_'+stem,arr)
    np.savez_compressed(out/(db+'_paired.npz'),subject=who,record_id=record,fold=fold,onset_s=time,y_true=y,**predictions)

def matching(raw,out,tag,z):
    model=MODELS[tag]
    y=z['y_true'];who=z['subject'];fold=z['fold']
    frozen=load_np(R/'brb_recheck/cross_dataset_20261218_095451'/('cross_dataset_predictions_'+model.replace('+','_')+'.npz'),True)
    people=np.unique(frozen['subject'])
    assert set(people)=={str(i) for i in range(1,20) if i!=8}
    target=np.isin(who,people)
    assert target.sum()==16248
    np.testing.assert_array_equal(who[target],frozen['subject'])
    np.testing.assert_array_equal(y[target],frozen['y_true'])
    matched=np.full(len(y),-1,dtype=int)
    adjusted=matched.copy()
    folds=[]
    for f in range(5):
        new=load_np(raw/f'matched_{tag}_{f}.npz')
        ix=np.flatnonzero(fold==f)
        assert not set(who[ix]) & set(who[fold!=f])
        np.testing.assert_array_equal(ix,new['test'])
        np.testing.assert_array_equal(target[ix],new['target'])
        for k in ['subject','fold','y_true']:np.testing.assert_array_equal(new[k],z[k][ix])
        matched[ix]=new['y_pred']
        folds.append(dict(model=tag,fold=f,train_n=len(set(who[fold!=f])),test_n=len(set(who[ix])),
                  target_n=len(set(who[ix][target[ix]])),target_epochs=int(target[ix].sum()),epochs_trained=int(new['epochs'].item()) if tag=='deep' else None,
                  **score(y[ix],matched[ix])))
        if tag=='sca':
            pr=new['raw']
            for rule in ['historical','continuous']:
                pred,mask=split_smooth(pr,who[ix],z['record'][ix],z['onset_s'][ix],rule)
                if rule=='historical':np.testing.assert_array_equal(pred,matched[ix])
                else:adjusted[ix]=pred
    six=pd.read_csv('results/isruc/sleep_evaluation_subjects_isruc_20261201_022312.csv',dtype={'subject':str})
    six=six[six.algorithm==model].set_index('subject')
    assert set(six.index)==set(who)
    for sub in six.index:
        assert (fold[who==sub]+1==six.loc[sub,'fold']).all()
        assert (who==sub).sum()==six.loc[sub,'n_epochs']
    Y=y[target];W=who[target]
    calls={'within_F3O1':matched[target],'frozen':frozen['y_pred']}
    if tag=='sca':calls['within_F3O1_record_reset']=adjusted[target]
    person=[];summary=[]
    for method,c in calls.items():
        for sub in people:
            ix=W==sub
            person.append(dict(model=tag,method=method,subject=sub,n_epochs=int(ix.sum()),fold=int(fold[target][ix][0]),
                               **score(Y[ix],c[ix])))
        mean=pd.DataFrame(person).query('method==@method')[METRICS].mean().to_dict()
        summary.append(dict(model=tag,method=method,summary='participant_mean',**mean))
        summary.append(dict(model=tag,method=method,summary='pooled',**score(Y,c)))
    paired=[];diffs=[]
    df=pd.DataFrame(person)
    a=df.query('method=="within_F3O1"').set_index('subject').loc[people]
    b=df.query('method=="frozen"').set_index('subject').loc[people]
    six_acc=100*six.loc[people,'accuracy']
    draws=np.random.default_rng(12345).integers(18,size=(10000,18))
    for met in ['accuracy','macro_f1','kappa']:
        vals=(a[met]-b[met]).to_numpy()
        assert np.isfinite(vals).all()
        lo,hi=np.percentile(vals[draws].mean(1),[2.5,97.5])
        diffs.append(dict(model=tag,metric=met,within=a[met].mean(),frozen=b[met].mean(),within_minus_frozen=vals.mean(),
                          median=np.median(vals),ci_low=lo,ci_high=hi,within_better=sum(vals>0),equal=sum(vals==0),frozen_better=sum(vals<0),
                          old_six_reference=six_acc.mean() if met=='accuracy' else np.nan))
    for s in people:
        paired.append(dict(model=tag,subject=s,fold=a.loc[s,'fold'],n_epochs=a.loc[s,'n_epochs'],
              six_acc=six_acc[s],within_acc=a.loc[s,'accuracy'],frozen_acc=b.loc[s,'accuracy'],
              accuracy_gap=a.loc[s,'accuracy']-b.loc[s,'accuracy'],within_mf1=a.loc[s,'macro_f1'],frozen_mf1=b.loc[s,'macro_f1'],
              mf1_gap=a.loc[s,'macro_f1']-b.loc[s,'macro_f1']))
    print('MATCHED',tag,diffs[0],flush=True)
    for key,arr in [('folds',folds),('participants',person),('summary',summary),('paired',paired),('contrasts',diffs)]:
        csv(out,'matched_'+tag+'_'+key,arr)
    np.savez_compressed(out/f'matched_{tag}_paired.npz',subject=W,y_true=Y,fold=fold[target],**calls)
    if tag=='sca':print('within matched SCA recording changes on target',np.sum(matched[target]!=adjusted[target]))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw',type=Path,default=DEFAULT/'raw/experiments/2026.12.22_BRB/followup_20261222')
    ap.add_argument('--out',type=Path,default=DEFAULT/'summary')
    ap.add_argument('--partial',action='store_true')
    args=ap.parse_args()
    raw=args.raw;out=args.out
    out.mkdir(parents=True,exist_ok=True)
    grids={db:verify_grid(raw,db) for db in REF}
    missing=[]
    for db in REF:
        if all((raw/f'prob_{db}_{f}.npz').exists() for f in range(5)):
            continuity(raw,out,db,grids[db])
        else:missing.append(db)
    for tag in MODELS:
        if all((raw/f'matched_{tag}_{f}.npz').exists() for f in range(5)):
            matching(raw,out,tag,grids['isruc'])
        else:missing.append(tag)
    for ids,prefix,keys in [(REF,'continuity',['summary','contrasts','folds','people','events']),
                           (['matched_'+i for i in MODELS],'matched',['summary','contrasts','folds','participants','paired'])]:
        if set(missing).intersection(REF if prefix=='continuity' else MODELS):
            continue
        for key in keys:
            concat=pd.concat([pd.read_csv(out/f'{i}_{key}.csv') for i in ids],ignore_index=True)
            csv(out,prefix+'_'+key,concat)
    if missing:
        print('PENDING',missing)
        if not args.partial:raise RuntimeError('Run incomplete')
    else:
        print('ALL 30 MODEL-FOLDS VERIFIED')
if __name__=='__main__':main()
