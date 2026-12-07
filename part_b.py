"""Part B: leakage-aware churn prediction with validation cost thresholding."""
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
from features import build_features
ROOT=Path(__file__).parent; OUT=ROOT/'outputs'; OUT.mkdir(exist_ok=True)
NUM=['tenure_months','age','add_on_count','monthly_recharge_inr','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d','n_success_6m','n_failed_6m','recency_days']
CAT=['city','plan_id','payment_mode','auto_renew']
DROP=['subscriber_id','closure_request_logged','next_cycle_recharge_inr','churned']
def main():
    """Train models on train rows, choose thresholds on validation rows, then score test once."""
    s=pd.read_csv(ROOT/'data/clean/subscribers.csv'); r=pd.read_csv(ROOT/'data/clean/recharges.csv'); df=build_features(s,r)
    X=df[NUM+CAT]; y=df.churned.astype(int)
    Xtrv,Xte,ytrv,yte,idxtrv,idxte=train_test_split(X,y,df.index,test_size=.2,stratify=y,random_state=42)
    Xtr,Xva,ytr,yva,idxtr,idxva=train_test_split(Xtrv,ytrv,idxtrv,test_size=.25,stratify=ytrv,random_state=42)
    pre=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUM),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore'))]),CAT)])
    models={'logistic':(LogisticRegression(max_iter=1000),{'model__C':[.01,.1,1,10,100]}),'forest':(RandomForestClassifier(random_state=42),{'model__n_estimators':[50,100,150],'model__max_depth':[3,4,5,6,8],'model__max_features':[3,4,5]})}
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42); best={}; report={}
    for name,(est,grid) in models.items():
        pipe=Pipeline([('prep',pre),('model',est)])
        gs=GridSearchCV(pipe,grid,scoring='f1',cv=cv,n_jobs=1); gs.fit(Xtr,ytr)
        prob=gs.best_estimator_.predict_proba(Xva)[:,1]
        costs=[]
        for th in np.arange(.10,.901,.05):
            pred=(prob>=th).astype(int); tn,fp,fn,tp=confusion_matrix(yva,pred,labels=[0,1]).ravel(); costs.append((1200*fn+300*fp,float(th)))
        cost,th=min(costs); best[name]=(gs.best_estimator_,th,gs)
        report[name]={'params':gs.best_params_,'cv_f1':gs.best_score_,'cv_std':gs.cv_results_['std_test_score'][gs.best_index_],'threshold':th,'val_cost':cost}
    chosen_name=min(best,key=lambda n:report[n]['val_cost']); model,threshold,_=best[chosen_name]
    p=model.predict_proba(Xte)[:,1]; pred=(p>=threshold).astype(int); tn,fp,fn,tp=confusion_matrix(yte,pred,labels=[0,1]).ravel()
    metrics={'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'precision':precision_score(yte,pred,zero_division=0),'recall':recall_score(yte,pred,zero_division=0),'f1':f1_score(yte,pred,zero_division=0),'cost':int(1200*fn+300*fp)}
    joblib.dump(model,OUT/'churn_model.joblib'); loaded=joblib.load(OUT/'churn_model.joblib'); assert np.array_equal(model.predict(Xte),loaded.predict(Xte))
    pd.DataFrame({'subscriber_id':s.loc[idxte,'subscriber_id'].values,'churn_probability':p,'churned':yte.values}).to_csv(OUT/'test_scores.csv',index=False)
    import json
    base_metrics={'selected':chosen_name,'threshold':threshold,'models':report,'test':metrics,'class_balance':{str(k):int(v) for k,v in y.value_counts().items()},'split_sizes':[len(Xtr),len(Xva),len(Xte)]}
    (OUT/'part_b_metrics.json').write_text(json.dumps(base_metrics,indent=2,default=lambda x: x.item() if hasattr(x,'item') else str(x)))
    print('Part B',json.dumps(base_metrics,indent=2,default=lambda x: x.item() if hasattr(x,'item') else str(x)))
if __name__=='__main__': main()
