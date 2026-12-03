import pandas as pd,glob,re
months=['January','February','March','April','May','June','July','August','September','October','November']
rows=[]
for m_i,m in enumerate(months,1):
    f=glob.glob(f'data/*_{m}_2026*')[0]
    x=pd.read_excel(f)
    for _,r in x.iterrows():
        d=int(r['Date'])
        for h in range(24):
            v=r[f'{h:02d}:00']
            rows.append((pd.Timestamp(2026,m_i,d,h),v))
s=pd.DataFrame(rows,columns=['ts','aqi']).set_index('ts')
s['aqi']=pd.to_numeric(s['aqi'],errors='coerce')
print(len(s), s.index.min(), s.index.max(), 'missing:', s.aqi.isna().sum())
full=pd.date_range(s.index.min(),s.index.max(),freq='h'); print('expected',len(full),'gaps',len(full.difference(s.index)))
print(s.aqi.describe())
print(s.groupby(s.index.month).aqi.agg(['mean','std','min','max','count']).round(1))
s.to_csv('delhi_hourly.csv')
