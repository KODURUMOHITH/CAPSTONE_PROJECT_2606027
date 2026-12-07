"""Supplementary Part B diagnostics for leakage, baseline, tree depth, and preprocessing."""
import json, numpy as np, pandas as pd, joblib
from pathlib import Path
from features import build_features
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score,f1_score,precision_score,recall_score,confusion_matrix
R=Path(__file__).parent; O=R/'outputs'; s=pd.read_csv(R/'data/clean/subscribers.csv'); r=pd.read_csv(R/'data/clean/recharges.csv'); d=build_features(s,r)
NUM=['tenure_months','age','add_on_count','monthly_recharge_inr','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d','n_success_6m','n_failed_6m','recency_days']; CAT=['city','plan_id','payment_mode','auto_renew']; X=d[NUM+CAT]; y=d.churned.astype(int)
Xtrv,Xte,ytrv,yte,itrv,ite=train_test_split(X,y,d.index,test_size=.2,stratify=y,random_state=42); Xtr,Xva,ytr,yva,itr,iva=train_test_split(Xtrv,ytrv,itrv,test_size=.25,stratify=ytrv,random_state=42)
pre=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUM),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore'))]),CAT)])
clean=Pipeline([('prep',pre),('model',RandomForestClassifier(n_estimators=100,random_state=42))]).fit(Xtr,ytr)
leak_num=NUM+['next_cycle_recharge_inr']; leak_cat=CAT+['closure_request_logged']; lp=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),leak_num),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore'))]),leak_cat)])
XL=d[leak_num+leak_cat]; leaky=Pipeline([('prep',lp),('model',RandomForestClassifier(n_estimators=100,random_state=42))]).fit(XL.loc[itr],ytr)
base={'accuracy':accuracy_score(yva,np.zeros(len(yva),int)),'f1':f1_score(yva,np.zeros(len(yva),int),zero_division=0)}
tr=[]
for dep in range(1,11):
    p=Pipeline([('prep',pre),('model',DecisionTreeClassifier(max_depth=dep,random_state=42))]).fit(Xtr,ytr); tr.append({'depth':dep,'train_accuracy':accuracy_score(ytr,p.predict(Xtr)),'validation_f1':f1_score(yva,p.predict(Xva),zero_division=0)})
model=joblib.load(O/'churn_model.joblib'); pp=model.named_steps['prep']; names=pp.get_feature_names_out(); imps=model.named_steps['model'].feature_importances_; top=sorted(zip(names,imps),key=lambda a:a[1],reverse=True)[:5]
logpipe=Pipeline([('prep',pre),('model',LogisticRegression(C=100,max_iter=1000))]).fit(Xtr,ytr); lognames=logpipe.named_steps['prep'].get_feature_names_out(); logcoef=logpipe.named_steps['model'].coef_[0]; sign_features={name:float(logcoef[list(lognames).index(name)]) for name in ['num__support_calls_90d','num__tenure_months','num__n_failed_6m']}
log_simple=Pipeline([('prep',pre),('model',LogisticRegression(max_iter=1000))]).fit(Xtr,ytr)
tree_unrestricted=Pipeline([('prep',pre),('model',DecisionTreeClassifier(random_state=42))]).fit(Xtr,ytr)
rf_default=Pipeline([('prep',pre),('model',RandomForestClassifier(n_estimators=100,random_state=42))]).fit(Xtr,ytr)
simple_models={'logistic':{'accuracy':accuracy_score(yva,log_simple.predict(Xva)),'precision':precision_score(yva,log_simple.predict(Xva),zero_division=0),'recall':recall_score(yva,log_simple.predict(Xva),zero_division=0),'f1':f1_score(yva,log_simple.predict(Xva),zero_division=0)},'decision_tree':{'train_accuracy':accuracy_score(ytr,tree_unrestricted.predict(Xtr)),'validation_f1':f1_score(yva,tree_unrestricted.predict(Xva),zero_division=0)},'random_forest':{'train_accuracy':accuracy_score(ytr,rf_default.predict(Xtr)),'validation_f1':f1_score(yva,rf_default.predict(Xva),zero_division=0)}}
tuned_log=Pipeline([('prep',pre),('model',LogisticRegression(C=100,max_iter=1000))]).fit(Xtr,ytr)
tuned_rf=Pipeline([('prep',pre),('model',RandomForestClassifier(n_estimators=100,max_depth=8,max_features=5,random_state=42))]).fit(Xtr,ytr)
Xte=X.loc[ite]; yte=y.loc[ite]
def cost_metrics(pipe,th):
    pr=pipe.predict_proba(Xte)[:,1]; pdx=(pr>=th).astype(int); tn,fp,fn,tp=confusion_matrix(yte,pdx,labels=[0,1]).ravel()
    return {'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'precision':precision_score(yte,pdx,zero_division=0),'recall':recall_score(yte,pdx,zero_division=0),'f1':f1_score(yte,pdx,zero_division=0),'cost':int(1200*fn+300*fp)}
test_both={'logistic':cost_metrics(tuned_log,.20),'random_forest':cost_metrics(tuned_rf,.30)}
old=json.loads((O/'part_b_metrics.json').read_text()); old.update({'simple_models':simple_models,'test_both_tuned_models':test_both,'logistic_coefficient_examples':sign_features,'baseline':base,'tree_depth_sweep':tr,'leakage_experiment':{'with_leakage':{'accuracy':accuracy_score(yva,leaky.predict(XL.loc[iva])),'f1':f1_score(yva,leaky.predict(XL.loc[iva]))},'without_leakage':{'accuracy':accuracy_score(yva,clean.predict(Xva)),'f1':f1_score(yva,clean.predict(Xva))}},'preprocessing':{'output_feature_count':len(names),'median_age_train':float(pp.named_transformers_['num'].named_steps['imp'].statistics_[1]),'scaler_mean_tenure_train':float(pp.named_transformers_['num'].named_steps['scale'].mean_[0]),'full_data_mean_tenure':float(d.tenure_months.mean()),'top_random_forest_features':[(str(a),float(b)) for a,b in top]}})
(O/'part_b_metrics.json').write_text(json.dumps(old,indent=2)); print(json.dumps({k:old[k] for k in ['baseline','leakage_experiment','preprocessing']},indent=2))
