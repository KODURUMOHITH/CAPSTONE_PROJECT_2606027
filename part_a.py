"""Part A: audit, clean, and store the synthetic Tata Play data."""
from pathlib import Path
import sqlite3, re
import pandas as pd
ROOT=Path(__file__).parent
RAW=ROOT/'data/raw'; CLEAN=ROOT/'data/clean'; CLEAN.mkdir(parents=True,exist_ok=True)

def main():
    """Clean raw exports without imputing missing subscriber values and create SQLite tables."""
    s=pd.read_csv(RAW/'subscribers.csv'); r=pd.read_csv(RAW/'recharges.csv'); p=pd.read_csv(RAW/'plans.csv')
    audit={'subscribers_shape':s.shape,'subscriber_duplicates':int(s.duplicated().sum()),'subscriber_missing':s.isna().sum().to_dict(),'subscriber_missing_pct':(s.isna().mean()*100).round(2).to_dict(),'subscriber_dtypes':s.dtypes.astype(str).to_dict(),'recharges_shape':r.shape,'recharge_duplicates':int(r.duplicated().sum()),'recharge_missing':r.isna().sum().to_dict(),'recharge_missing_pct':(r.isna().mean()*100).round(2).to_dict(),'recharge_dtypes':r.dtypes.astype(str).to_dict()}
    pd.DataFrame({'column':s.columns,'dtype':s.dtypes.astype(str).values,'missing_count':s.isna().sum().values,'missing_pct':(s.isna().mean()*100).round(2).values}).to_csv(ROOT/'outputs/raw_subscriber_audit.csv',index=False)
    pd.DataFrame({'column':r.columns,'dtype':r.dtypes.astype(str).values,'missing_count':r.isna().sum().values,'missing_pct':(r.isna().mean()*100).round(2).values}).to_csv(ROOT/'outputs/raw_recharge_audit.csv',index=False)
    s=s.drop_duplicates().copy()
    city_map={'bangalore':'Bengaluru','bombay':'Mumbai','madras':'Chennai','calcutta':'Kolkata','new delhi':'Delhi','hyd':'Hyderabad'}
    s['city']=s.city.astype(str).str.strip().str.lower().map(lambda x:city_map.get(x,x.title()))
    s['auto_renew']=s.auto_renew.astype(str).str.strip().str.lower().map({'yes':'Yes','y':'Yes','no':'No','n':'No'})
    s['age']=pd.to_numeric(s.age,errors='coerce'); s.loc[~s.age.between(10,100),'age']=float('nan')
    for c in ['tenure_months','add_on_count','monthly_recharge_inr','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d','churned']:
        s[c]=pd.to_numeric(s[c],errors='coerce')
    r=r.drop_duplicates().copy(); r=r[r.subscriber_id.isin(s.subscriber_id)].copy()
    r['status']=r.status.astype(str).str.strip().str.lower()
    r['recharge_date']=pd.to_datetime(r.recharge_date,errors='coerce').dt.strftime('%Y-%m-%d')
    r['amount_inr']=pd.to_numeric(r.amount_inr,errors='coerce')
    price=s.set_index('subscriber_id').monthly_recharge_inr
    missing=r.amount_inr.isna(); r.loc[missing,'amount_inr']=r.loc[missing,'subscriber_id'].map(price)
    for c in ['amount_inr']: r[c]=pd.to_numeric(r[c],errors='coerce')
    s.to_csv(CLEAN/'subscribers.csv',index=False); r.to_csv(CLEAN/'recharges.csv',index=False)
    import shutil; shutil.copyfile(RAW/'plans.csv',CLEAN/'plans.csv')
    db=ROOT/'data/tataplay.db'
    with sqlite3.connect(db) as con:
        s.to_sql('subscribers',con,index=False,if_exists='replace'); r.to_sql('recharges',con,index=False,if_exists='replace'); p.to_sql('plans',con,index=False,if_exists='replace')
    (ROOT/'sql').mkdir(exist_ok=True)
    (ROOT/'sql/queries.sql').write_text('''-- 1. Subscriber count by city\nSELECT city, COUNT(*) AS subscribers FROM subscribers GROUP BY city ORDER BY subscribers DESC;\n\n-- 2. Successful recharge amount by status\nSELECT status, COUNT(*) AS rows, SUM(amount_inr) AS amount_inr FROM recharges GROUP BY status;\n\n-- 3. Monthly successful recharge totals\nSELECT substr(recharge_date,1,7) AS month, SUM(amount_inr) AS total_inr FROM recharges WHERE status='success' GROUP BY month ORDER BY month;\n\n-- 4. Rank subscribers by successful recharge amount\nWITH totals AS (SELECT subscriber_id, SUM(amount_inr) AS total FROM recharges WHERE status='success' GROUP BY subscriber_id) SELECT subscriber_id,total,RANK() OVER (ORDER BY total DESC) AS spend_rank FROM totals ORDER BY spend_rank LIMIT 20;\n''')
    query_results=[]
    with sqlite3.connect(db) as con:
        sql_body='\n'.join(line for line in (ROOT/'sql/queries.sql').read_text().splitlines() if not line.lstrip().startswith('--'))
        for statement in [q.strip() for q in sql_body.split(';') if q.strip()]:
            cur=con.execute(statement); query_results.append({'query':statement,'rows':cur.fetchall()})
    import json
    (ROOT/'outputs/sql_query_results.json').write_text(json.dumps(query_results,indent=2,default=str))
    report={'audit':audit,'clean_subscriber_rows':len(s),'clean_recharge_rows':len(r),'rebuilt_amounts':int(missing.sum()),'city_counts':s.city.value_counts().to_dict(),'auto_renew_counts':s.auto_renew.value_counts().to_dict(),'age_missing_after_clean':int(s.age.isna().sum()),'payment_missing_after_clean':int(s.payment_mode.isna().sum()),'churn_count':int(s.churned.sum()),'churn_rate':float(s.churned.mean()),'recharge_status_counts':r.status.value_counts().to_dict(),'successful_amount_sum':float(r.loc[r.status=='success','amount_inr'].sum())}
    (ROOT/'outputs/part_a_metrics.json').write_text(json.dumps(report,indent=2,default=str))
    pd.DataFrame({'column':s.columns,'dtype':s.dtypes.astype(str).values,'missing_count':s.isna().sum().values,'missing_pct':(s.isna().mean()*100).round(2).values}).to_csv(ROOT/'outputs/subscriber_audit.csv',index=False)
    pd.DataFrame({'column':r.columns,'dtype':r.dtypes.astype(str).values,'missing_count':r.isna().sum().values,'missing_pct':(r.isna().mean()*100).round(2).values}).to_csv(ROOT/'outputs/recharge_audit.csv',index=False)
    print('Part A complete',report)
if __name__=='__main__': main()
