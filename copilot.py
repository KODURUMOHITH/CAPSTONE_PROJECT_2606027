"""Subscriber retention brief builder used by Part D."""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
import joblib
from llm_client import call_llm
from features import build_features
from part_d import RetentionBrief, policy_chunks, retrieve

ROOT=Path(__file__).parent

def build_brief(subscriber_id):
    """Build, re-score, retrieve policy context for, and validate one subscriber retention brief."""
    priority=pd.read_csv(ROOT/'outputs/retention_priority.csv')
    matches=priority[priority.subscriber_id==subscriber_id]
    if matches.empty: raise ValueError(f'{subscriber_id} is not in retention_priority.csv')
    row=matches.iloc[0]
    with sqlite3.connect(ROOT/'data/tataplay.db') as con:
        facts=con.execute("""SELECT s.tenure_months,
          COALESCE(SUM(CASE WHEN lower(r.status)='success' THEN 1 ELSE 0 END),0) AS n_success_6m,
          COALESCE(SUM(CASE WHEN lower(r.status)='failed' THEN 1 ELSE 0 END),0) AS n_failed_6m,
          CAST(julianday('2026-03-31')-julianday(MAX(CASE WHEN lower(r.status)='success' THEN r.recharge_date END)) AS INTEGER) AS recency_days
          FROM subscribers s LEFT JOIN recharges r ON s.subscriber_id=r.subscriber_id
          AND date(r.recharge_date)<='2026-03-31' WHERE s.subscriber_id=? GROUP BY s.subscriber_id""",(subscriber_id,)).fetchone()
    if facts is None: raise ValueError(f'Unknown subscriber: {subscriber_id}')
    tenure,n_success,n_failed,recency=int(facts[0]),int(facts[1]),int(facts[2]),facts[3]
    subs=pd.read_csv(ROOT/'data/clean/subscribers.csv'); recharges=pd.read_csv(ROOT/'data/clean/recharges.csv')
    all_features=build_features(subs,recharges).set_index('subscriber_id')
    feature_cols=['tenure_months','age','add_on_count','monthly_recharge_inr','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d','n_success_6m','n_failed_6m','recency_days','city','plan_id','payment_mode','auto_renew']
    feature_row=all_features.loc[[subscriber_id],feature_cols].copy()
    feature_row.loc[:, 'n_success_6m']=n_success; feature_row.loc[:, 'n_failed_6m']=n_failed; feature_row.loc[:, 'recency_days']=recency
    feature_row=feature_row.replace({None:np.nan})
    model=joblib.load(ROOT/'outputs/churn_model.joblib')
    probability=float(model.predict_proba(feature_row)[0,1])
    if round(probability,4)!=round(float(row.churn_probability),4):
        raise AssertionError('Saved probability and re-scored probability differ at 4 decimals')
    band='High' if probability>=0.40 else 'Medium' if probability>=0.20 else 'Low'
    segment=pd.read_csv(ROOT/'outputs/segments.csv').set_index('subscriber_id').loc[subscriber_id,'segment_name']
    query=f'retention offer for a {band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges'
    hits=retrieve(query,3,policy_chunks())
    context='\n\n'.join(f'[{h["source"]}]\n{h["text"]}' for h in hits)
    system='RETENTION BRIEF. Reply with one JSON object only. Use only the policy context and supplied facts.'
    user=(f'FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {band}\ntenure_months: {int(tenure)}\n'
          f'failed_recharges_6m: {int(n_failed)}\nsegment: {segment}\n\nPOLICY CONTEXT:\n{context}')
    messages=[{'role':'system','content':system},{'role':'user','content':user}]
    brief=None
    for attempt in range(3):
        raw=call_llm(messages)
        try:
            brief=RetentionBrief.model_validate_json(raw)
            valid_sources={p.name for p in (ROOT/'data/policies').glob('*.txt')}
            if brief.subscriber_id!=subscriber_id or brief.risk_band!=band or brief.policy_source not in valid_sources:
                raise ValueError('Consistency check failed for subscriber, risk band or policy source')
            break
        except Exception as exc:
            if attempt==2: raise
            messages.extend([{'role':'assistant','content':raw},{'role':'user','content':'VALIDATION ERROR: '+str(exc)}])
    return {'subscriber_id':subscriber_id,'churn_probability':probability,'risk_band':band,'tenure_months':tenure,
            'failed_recharges_6m':n_failed,'segment':segment,'brief':brief.model_dump()}
