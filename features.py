"""Shared feature engineering for churn modelling and the retention copilot."""
import pandas as pd

def build_features(subscribers, recharges):
    """Join six-month successful/failed recharge counts and recency onto subscriber rows."""
    r=recharges.copy(); r['recharge_date']=pd.to_datetime(r.recharge_date)
    r['status']=r.status.astype(str).str.lower()
    r=r[r.recharge_date <= pd.Timestamp('2026-03-31')]
    g=r.assign(success=(r.status=='success').astype(int),failed=(r.status=='failed').astype(int)).groupby('subscriber_id').agg(n_success_6m=('success','sum'),n_failed_6m=('failed','sum'))
    last=r[r.status=='success'].groupby('subscriber_id').recharge_date.max()
    out=subscribers.merge(g,left_on='subscriber_id',right_index=True,how='left')
    out['n_success_6m']=out.n_success_6m.fillna(0); out['n_failed_6m']=out.n_failed_6m.fillna(0)
    out['recency_days']=(pd.Timestamp('2026-03-31')-out.subscriber_id.map(last)).dt.days
    return out
