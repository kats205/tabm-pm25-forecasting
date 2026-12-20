import requests,hashlib,io,pandas as pd,numpy as np
url='https://raw.githubusercontent.com/tdat17a1/hcmc-pm25-regression-analysis/64cf15c5681535577b8dd77ae0030bb17d0fd583/data/Air%20Quality%20Ho%20Chi%20Minh%20City.csv'
b=requests.get(url,timeout=25).content
print(hashlib.sha256(b).hexdigest())
assert hashlib.sha256(b).hexdigest()=='8969c329130578401ad5d4cf8bb20a383cd0520f7faa4b8cd83e5c00c5e5c2f2'
a=pd.read_csv(io.BytesIO(b))

from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
threadpool_limits(2)
a.date=pd.to_datetime(a.date,format='%d-%m-%Y %H:%M')
print(a.shape,a.date.min(),a.date.max(),a.duplicated(['Station_No','date']).sum(),a.isna().sum())
parts=[]
for k,f in a.groupby('Station_No'):
 f=f.set_index('date').sort_index().asfreq('h')
 print(k,len(f),f['PM2.5'].isna().sum(),f.isna().mean().round(2).to_dict())
 y=f['PM2.5'].shift(-1)
 x=f.drop(columns='Station_No')
 t=pd.Series(np.arange(len(x)),index=x.index)
 age=pd.DataFrame({c:t-t.where(x[c].notna()).ffill() for c in x})
 features=x.ffill().assign(station=k,hour=x.index.hour,month=x.index.month,lag1=x['PM2.5'].shift(1).ffill(),lag24=x['PM2.5'].shift(24).ffill())
 parts.append(pd.concat([features,x.isna().astype(int).add_prefix('mask_'),age.add_prefix('age_'),y.rename('target')],axis=1))
d=pd.concat(parts).dropna(subset=['target','PM2.5'])
train=d.index+pd.Timedelta(hours=1)<pd.Timestamp('2022-03-01')
test=~train
print('train/test',train.sum(),test.sum())
print(d.groupby([test,'station'])['mask_PM2.5'].sum())
z=d.loc[test]
out=z['mask_PM2.5'].astype(bool).values
print('outage now',out.sum(),'aux missing',z.filter(regex='^mask_').any(axis=1).sum())
def score(name,p):
 e=(p-z.target.to_numpy())**2
 print(name,[round(np.sqrt(e[m].mean()),4) if m.sum() else None for m in [np.ones(len(e),bool),~out,out]])
score('persistence',z['PM2.5'].to_numpy())
for label,cols in [('ffill',13),('mask',21),('age',29)]:
 model=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=15,early_stopping=False,random_state=42)
 model.fit(d.loc[train].iloc[:,:cols],d.loc[train].target)
 score(label,model.predict(z.iloc[:,:cols]))
