import json,glob,numpy as np,pickle,sys
P='/home/binghong/project/dppo-fas-runs/log/'
pre={}
for g,pat in [(5,'w5'),(10,'train'),(15,'w15')]:
    f=sorted(glob.glob(P+f'robomimic-eval-placement/lift_eval_placement_{pat}_ta4_td20_tdf0/*/result.json'))[-1]
    pre[g]=np.array([p['success'] for p in json.load(open(f))['per_condition']])
methods=sys.argv[1].split(',') if len(sys.argv)>1 else ['uniform','fas','sgs','ffloor','sgsup','sgsdown']
for w in [5,10,15]:
    p=pre[w]; dead=p<=0.1; fr=(p>0.1)&(p<0.8)
    print(f'--- ±{w} cm: pretrained {p.mean():.3f}; dead {dead.sum()} frontier {fr.sum()}')
    for m in methods:
        res=[]
        for s in [0,1]:
            d=P+f'robomimic-rq2/w{w}_{m}_sparse_i40/seed{s}'
            fs=glob.glob(d+'/eval_train/result.json')
            if not fs: continue
            x=np.array([q['success'] for q in json.load(open(fs[0]))['per_condition']])
            H=[h for h in pickle.load(open(d+'/fas_history.pkl','rb'))['history'] if h['source']=='train']
            succ=np.concatenate([h['success'] for h in H]); c=np.concatenate([h['cond'] for h in H])
            res.append((s,x.mean(),np.sort(x)[:6].mean(),x[dead].mean() if dead.any() else np.nan,x[fr].mean() if fr.any() else np.nan,succ.mean(),np.isin(c,np.where(dead)[0]).mean()))
        if not res: continue
        R=np.array([r[1:] for r in res]); seeds=''.join(str(r[0]) for r in res)
        print(f'{m:8s} seeds[{seeds}] final {R[:,0].mean():.3f} ({" ".join(f"{v:.3f}" for v in R[:,0])}) | worst6 {R[:,1].mean():.3f} | dead {R[:,2].mean():.3f} | frontier {R[:,3].mean():.3f} | train succ eps {R[:,4].mean():.2f} | share on dead {R[:,5].mean():.2f}')
