"""Part C: subscriber segmentation, spend modelling, and revenue-at-risk ranking."""
from pathlib import Path
import json, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,mean_absolute_error,mean_squared_error,r2_score
from sklearn.model_selection import train_test_split,GridSearchCV,cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression,Ridge,Lasso
from sklearn.ensemble import RandomForestClassifier
ROOT=Path(__file__).parent; OUT=ROOT/'outputs'; OUT.mkdir(exist_ok=True)
def main():
    """Fit clusters and regularized spend regressors, then export subscriber priorities."""
    d=pd.read_csv(ROOT/'data/clean/subscribers.csv'); scores=pd.read_csv(OUT/'test_scores.csv')
    cols=['tenure_months','hours_watched_per_week','monthly_recharge_inr']; z=StandardScaler().fit_transform(d[cols])
    rows=[]; km_by={}
    for k in range(2,9):
        km=KMeans(n_clusters=k,n_init=10,random_state=42).fit(z); km_by[k]=km; rows.append({'k':k,'inertia':km.inertia_,'silhouette':silhouette_score(z,km.labels_)})
    pd.DataFrame(rows).to_csv(OUT/'kmeans_metrics.csv',index=False)
    k=4; km=km_by[k]; d['segment_id']=km.labels_
    prof=d.groupby('segment_id').agg(size=('subscriber_id','size'),tenure=('tenure_months','mean'),hours=('hours_watched_per_week','mean'),monthly_recharge=('monthly_recharge_inr','mean'),churn_rate=('churned','mean')).reset_index()
    at_risk=int(prof.loc[prof.churn_rate.idxmax(),'segment_id']); premium=int(prof.loc[prof.monthly_recharge.idxmax(),'segment_id'])
    names={i:(('At-Risk New Joiners' if i==at_risk else 'Premium Enthusiasts' if i==premium else 'Budget Light Viewers' if i==0 else 'Established Family Viewers')) for i in prof.segment_id}
    actions={i:('Onboarding support and recharge assistance' if i==at_risk else 'Premium loyalty and service care' if i==premium else 'Affordable plan fit and add-on review' if i==0 else 'Loyalty engagement and family-pack recommendations') for i in prof.segment_id}
    prof['segment_name']=prof.segment_id.map(names); prof['recommended_action']=prof.segment_id.map(actions)
    d['segment_name']=d.segment_id.map(names)
    d[['subscriber_id','segment_id','segment_name']].to_csv(OUT/'segments.csv',index=False)
    # Spend prediction among subscribers who stayed.
    feat=['monthly_recharge_inr','tenure_months','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d']
    stay=d[d.churned==0].dropna(subset=['next_cycle_recharge_inr']); X=stay[feat]; y=stay.next_cycle_recharge_inr
    Xt,Xv,yt,yv=train_test_split(X,y,test_size=.2,random_state=42)
    alphas=[.001,.01,.1,.5,1,2,3,10,30,100]; regs={}; rr=[]
    for name,est in [('Linear',LinearRegression()),('Ridge',Ridge()),('Lasso',Lasso(max_iter=10000))]:
        pipe=Pipeline([('scale',StandardScaler()),('model',est)])
        if name=='Linear': fitted=pipe.fit(Xt,yt); alpha=None; cvscore=float(cross_val_score(pipe,Xt,yt,cv=5,scoring='r2').mean())
        else:
            gs=GridSearchCV(pipe,{'model__alpha':alphas},cv=5,scoring='r2',n_jobs=-1).fit(Xt,yt); fitted=gs.best_estimator_; alpha=gs.best_params_['model__alpha']; cvscore=gs.best_score_
        yp=fitted.predict(Xv); regs[name]=fitted
        rr.append({'model':name,'alpha':alpha,'cv_r2':cvscore,'test_r2':r2_score(yv,yp),'mae':mean_absolute_error(yv,yp),'rmse':mean_squared_error(yv,yp)**.5})
    # use Ridge as requested
    ridge=regs['Ridge']; Xtest=d.set_index('subscriber_id').loc[scores.subscriber_id,feat]
    pred_spend=ridge.predict(Xtest)
    scored=scores.copy(); scored['predicted_next_recharge_inr']=pred_spend; scored['revenue_at_risk_inr']=scored.churn_probability*pred_spend
    scored=scored.merge(d[['subscriber_id','segment_name']],on='subscriber_id',how='left').sort_values('revenue_at_risk_inr',ascending=False).head(15)
    scored[['subscriber_id','churn_probability','predicted_next_recharge_inr','revenue_at_risk_inr','segment_name','churned']].to_csv(OUT/'retention_priority.csv',index=False)
    # K=4 hand assignment
    new=np.array([[4,15,520]]); newz=StandardScaler().fit(d[cols]).transform(new) # same fit as clustering
    dist=np.linalg.norm(km.cluster_centers_-newz,axis=1); assignment=int(np.argmin(dist))
    corr=d[['hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched']].corr()
    pairs=[{'feature_1':a,'feature_2':b,'correlation':float(corr.loc[a,b])} for i,a in enumerate(corr.columns) for b in corr.columns[i+1:] if abs(corr.loc[a,b])>0.9]
    stability={}
    for nm,est in [('Linear',LinearRegression()),('Ridge30',Ridge(alpha=30))]:
        coefs=[]
        for seed in range(5):
            sample=Xt.sample(frac=.8,random_state=seed); yy=yt.loc[sample.index]; pp=Pipeline([('scale',StandardScaler()),('model',est)]).fit(sample,yy); coefs.append(float(pp.named_steps['model'].coef_[feat.index('hours_watched_per_week')]))
        stability[nm]={'coefficients':coefs,'population_std':float(np.std(coefs,ddof=0))}
    result={'chosen_k':k,'kmeans_table':rows,'correlation_matrix':corr.to_dict(),'correlation_pairs_gt_0_9':pairs,'stability':stability,'cluster_profiles':prof.to_dict(orient='records'),'at_risk_segment':at_risk,'premium_segment':premium,'new_subscriber_distances':dist.tolist(),'new_subscriber_segment':assignment,'kmeans_predict':int(km.predict(newz)[0]),'regression':rr,'lasso_zero_coefficients':[feat[i] for i,v in enumerate(regs['Lasso'].named_steps['model'].coef_) if abs(v)<1e-12],'priority_sum':float(scored.revenue_at_risk_inr.sum()),'priority_churned':int(scored.churned.sum()),'priority_count':len(scored)}
    (OUT/'part_c_metrics.json').write_text(json.dumps(result,indent=2)); print('Part C',json.dumps(result,indent=2))
if __name__=='__main__': main()
