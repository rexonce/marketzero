import pandas as pd, json, math
base='/home/ubuntu/repos/marketzero/artifacts'
events={
 'SOXL':{'amount':0.09290,'announce':'2026-09-21 21:11','ref':'2026-09-22 00:00'},
 'SOXS':{'amount':0.43641,'announce':'2026-09-21 06:00','ref':'2026-09-22 00:00'},
 'MUU':{'amount':0.20279,'announce':'2026-09-21 06:00','ref':'2026-09-22 00:00'},
 'TQQQ':{'amount':0.156012,'announce':'2026-09-21 06:00','ref':'2026-09-23 00:00'},
 'SQQQ':{'amount':0.473413,'announce':'2026-09-21 06:00','ref':'2026-09-23 00:00'},
}
def load(sym):
 sp=pd.read_csv(f'{base}/binance_bstock_candles/{sym.lower()}busdt_1h.csv')
 pp=pd.read_csv(f'{base}/binance_equity_futures/{sym.lower()}usdt_1h.csv')
 for df in [sp,pp]:df['ts']=pd.to_datetime(df.open_time,unit='ms',utc=True)+pd.Timedelta(hours=1)
 return sp.set_index('ts').sort_index(),pp.set_index('ts').sort_index()
def close_at_or_after(df,t,maxhours=2):
 t=pd.Timestamp(t)
 if t.tzinfo is None:t=t.tz_localize('UTC')
 pos=df.index.searchsorted(t)
 if pos>=len(df) or df.index[pos]-t>pd.Timedelta(hours=maxhours):return None
 return float(df.iloc[pos].close),df.index[pos]
rows=[]
for sym,e in events.items():
 sp,pp=load(sym);ref=pd.Timestamp(e['ref'],tz='UTC');ann=pd.Timestamp(e['announce'],tz='UTC')
 entries={'ann_plus_1h':ann+pd.Timedelta(hours=1),'ref_minus_2h':ref-pd.Timedelta(hours=2),'ref_minus_1h':ref-pd.Timedelta(hours=1)}
 for en,et in entries.items():
  se=close_at_or_after(sp,et);pe=close_at_or_after(pp,et)
  if not se or not pe:continue
  for exith in [2,6,24,48]:
   xt=ref+pd.Timedelta(hours=exith);sx=close_at_or_after(sp,xt);px=close_at_or_after(pp,xt)
   if not sx or not px:continue
   notional=1000.0
   spot_units=notional/se[0];perp_units=notional/pe[0]
   spot_pnl=spot_units*(sx[0]-se[0]);perp_pnl=perp_units*(pe[0]-px[0])
   credit70=spot_units*e['amount']*.7;creditg=spot_units*e['amount']
   pricebp=(spot_pnl+perp_pnl)/notional*1e4
   total70=(spot_pnl+perp_pnl+credit70)/notional*1e4
   totalg=(spot_pnl+perp_pnl+creditg)/notional*1e4
   rows.append(dict(symbol=sym,entry=en,exit_h=exith,pricebp=round(pricebp,1),net70bp=round(total70,1),net70_after28bp=round(total70-28,1),grossbp=round(totalg,1),entry_spot=se[0],exit_spot=sx[0],entry_perp=pe[0],exit_perp=px[0]))
print('symbol entry exit pricebp net70bp after28bp grossbp')
for r in rows:
 print(r['symbol'],r['entry'],r['exit_h'],r['pricebp'],r['net70bp'],r['net70_after28bp'],r['grossbp'])
print('summary after28 net70 mean/median/positive')
import statistics
for en in entries:
 xs=[r['net70_after28bp'] for r in rows if r['entry']==en]
 print(en,len(xs),round(statistics.mean(xs),1),round(statistics.median(xs),1),sum(x>0 for x in xs),'/',len(xs))
