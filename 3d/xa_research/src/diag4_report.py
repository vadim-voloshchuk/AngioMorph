"""Summarize already-frozen paired 4-D tests. Oracle rows are diagnostic only."""
from diag4_run import (np,csv,sha,read,save,csvout,motion_stats,cyclic_test,OUT,SRC,MODELS,Path)


def summary():
    frozen=read(OUT/'freeze.json')
    assert frozen['code']==sha(Path(__file__).with_name('diag4_run.py'))
    assert frozen['lib']==sha(Path(__file__).with_name('diag4.py'))
    keys=[k for k,r in frozen['records'].items() if r['held']]
    assert len(keys)==15
    with (SRC/'frames.csv').open(encoding='utf-8-sig') as fp:
        old={(q['case']+'_'+q['pair'],int(q['frame']),q['method']):
             (float(q['dice']),float(q['axis_f1'])) for q in csv.DictReader(fp)}
    details=[];phase=[];oracle=[];gains=[]
    def add(key,domain,name,values,baseline):
        med=np.median(values[:,:2],axis=0)
        err,scale,ratio,cosine=motion_stats(values)
        total=float(np.mean(np.sum(values[:,2:4]**2,axis=1)))
        centered=float(np.mean(np.sum((values[:,2:4]-values[:,2:4].mean(0))**2,axis=1)))
        assert abs(total-err**2-centered)<1.e-6
        details.append(dict(key=key,domain=domain,method=name,frames=len(values),
                            dice=med[0],axis_f1=med[1],gain_dice=med[0]-baseline[0],
                            gain_axis=med[1]-baseline[1],base_offset_px=err,
                            bias_energy_fraction=err**2/max(total,1.e-10),motion_rmse_px=np.sqrt(centered),
                            radius_ratio=np.exp(values[:,8].mean()),
                            mean_abs_log_radius=scale,amplitude_ratio=ratio,cosine=cosine))
    for key in keys:
        with np.load(OUT/(key+'.npz'),allow_pickle=False) as d:
            assert sha(OUT/(key+'.npz'))==frozen['records'][key]['sha']
            inputs=d['inputs']
            gains.extend(d['gain'])
        with np.load(OUT/(key+'_held.npz'),allow_pickle=False) as d:
            pred=d['control']; bins=d['bins']; frames=d['frames']; curve=d['phases']
        for m in ['static','local','periodic','cardiac','global']:
            expected=np.array([old[key,int(j),m] for j in frames])
            assert np.allclose(expected,pred[MODELS.index(m),:,:2],atol=1.e-10,rtol=0.)
        base=np.median(pred[0,:,:2],0)
        for j,m in enumerate(MODELS):
            add(key,'third',m,pred[j],base)
            for idx,domain in enumerate(('first','second')):
                add(key,domain,m,inputs[j,bins,idx],np.median(inputs[0,bins,idx,:2],0))
        med=np.median(curve[:,:,:2],axis=0)
        phase.append(med)
        best=int(med[:,0].argmax())
        chosen=np.argmax(curve[:,:,0],axis=1)
        add(key,'oracle','oracle_phase_by_fold',curve[:,best],base)
        add(key,'oracle','oracle_phase_by_frame',curve[np.arange(len(frames)),chosen],base)
        amplitudes=['static','half','local','gain150']
        amp=np.stack([pred[MODELS.index(m)] for m in amplitudes])
        selected=int(np.median(amp[:,:,0],1).argmax())
        add(key,'oracle','oracle_amplitude_by_fold',amp[selected],base)
        oracle.append(dict(key=key,roll=best,amplitude=selected*.5))
    phase=np.array(phase)
    stats={}
    for i,metric in enumerate(('dice','axis_f1')):
        stats[metric]=cyclic_test(phase[:,:,i].reshape(5,3,12))
    gains=np.array(gains)
    stats.update(gain_mean=gains.mean(0).tolist(),
                 best_offset_zero=sum(q['roll']==0 for q in oracle),
                 best_offset_opposed=sum(4<=q['roll']<=8 for q in oracle),
                 best_amplitude_zero=sum(q['amplitude']==0 for q in oracle))
    save(OUT/'diagnostics.json',stats)
    csvout(OUT/'oracle.csv',oracle)
    csvout(OUT/'phase.csv',[dict(shift=j,dice=m[0],axis_f1=m[1]) for j,m in enumerate(phase.mean(0))])
    csvout(OUT/'folds.csv',details)
    table=[]
    for domain in ('first','second','inputs','third','oracle'):
        selected=[x for x in details if x['domain'] in (('first','second') if domain=='inputs' else (domain,))]
        for m in dict.fromkeys(x['method'] for x in selected):
            rows=[x for x in selected if x['method']==m]
            row=dict(domain=domain,method=m,n=len(rows))
            for k in ('dice','axis_f1','gain_dice','gain_axis'):
                row[k]=float(np.mean([x[k] for x in rows]))
            for k in ('base_offset_px','bias_energy_fraction','motion_rmse_px','radius_ratio',
                      'mean_abs_log_radius','amplitude_ratio','cosine'):
                row[k]=float(np.median([x[k] for x in rows]))
            row['anti']=sum(x['cosine']<-.00001 for x in rows)
            row['improved_dice']=sum(x['gain_dice']>1.e-10 for x in rows)
            row['improved_axis']=sum(x['gain_axis']>1.e-10 for x in rows)
            table.append(row)
    csvout(OUT/'summary.csv',table)
    print(stats)
    for row in table:
        if row['domain'] in ('inputs','third','oracle'):
            print(row['domain'],row['method'],*[round(row[k],5) for k in
                  ('dice','axis_f1','base_offset_px','mean_abs_log_radius','amplitude_ratio','cosine')],
                  row['anti'],row['improved_dice'])


if __name__=='__main__':
    summary()
