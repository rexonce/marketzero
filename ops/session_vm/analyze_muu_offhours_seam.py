#!/usr/bin/env python3
"""Causal MUU off-hours segmentation seam check. Research only."""
import json,gzip,hashlib,datetime as dt
from pathlib import Path

SPOT_DIR=Path('/home/ubuntu/repos/marketzero/artifacts/binance_spot_leveraged_depth1s')
PERP_DIR=Path('/home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream')
RWA=Path('/home/ubuntu/repos/marketzero/artifacts/bstock_rwa_event_priority_snapshots.jsonl')
EXT=Path('/home/ubuntu/repos/marketzero/artifacts/external_bstock_venue_snapshots.jsonl')
OUT=Path('/home/ubuntu/repos/marketzero/artifacts/muu_offhours_seam_checks.jsonl')

def ms(ts):
    return int(dt.datetime.fromisoformat(ts.replace('Z','+00:00')).timestamp()*1000)

def utc(x):
    return dt.datetime.fromtimestamp(x/1000,dt.timezone.utc).isoformat().replace('+00:00','Z')

def load_rows(center_ms,window_ms):
    day=dt.datetime.fromtimestamp(center_ms/1000,dt.timezone.utc).strftime('%Y%m%d')
    hours=sorted({dt.datetime.fromtimestamp((center_ms-window_ms)/1000,dt.timezone.utc).hour,dt.datetime.fromtimestamp((center_ms+window_ms)/1000,dt.timezone.utc).hour})
    spot=[];perp=[]
    for hour in hours:
        sp=SPOT_DIR/f'binance_spot_leveraged_stream_{day}_{hour:02d}.jsonl'
        if not sp.exists() and (SPOT_DIR/f'binance_spot_leveraged_stream_{day}_{hour:02d}.jsonl.gz').exists():
            sp=SPOT_DIR/f'binance_spot_leveraged_stream_{day}_{hour:02d}.jsonl.gz'
        if sp.exists():
            opener=gzip.open if str(sp).endswith('.gz') else open
            with opener(sp,'rt',errors='ignore') as fh:
             for line in fh:
                try:r=json.loads(line)
                except:continue
                if r.get('symbol')=='MUU' and r.get('type')=='spot_depth20' and abs(int(r.get('recv_ms',0))-center_ms)<=window_ms:
                    spot.append(r)
        pp=PERP_DIR/f'binance_execution_stream_{day}_{hour:02d}.jsonl'
        if not pp.exists() and (PERP_DIR/f'binance_execution_stream_{day}_{hour:02d}.jsonl.gz').exists():
            pp=PERP_DIR/f'binance_execution_stream_{day}_{hour:02d}.jsonl.gz'
        if pp.exists():
            opener=gzip.open if str(pp).endswith('.gz') else open
            with opener(pp,'rt',errors='ignore') as fh:
             for line in fh:
                try:r=json.loads(line)
                except:continue
                if r.get('symbol')=='MUUUSDT':
                    d=r.get('data') or {}; t=int(float(d.get('E') or d.get('T') or (float(r.get('recv_unix',0))*1000)))
                    if abs(t-center_ms)<=window_ms:
                        try:
                            if isinstance(d.get('b'),list):
                                bid=float(d['b'][0][0]);ask=float(d['a'][0][0]);bidqty=float(d['b'][0][1]);askqty=float(d['a'][0][1])
                            else:
                                bid=float(d['b']);ask=float(d['a']);bidqty=float(d.get('B',0));askqty=float(d.get('A',0))
                            perp.append({'t':t,'bid':bid,'ask':ask,'bidqty':bidqty,'askqty':askqty})
                        except Exception:pass
    return sorted(spot,key=lambda r:r['recv_ms']),sorted(perp,key=lambda r:r['t'])

def rowstats(rows,kind):
    vals=[]
    for r in rows:
        if kind=='spot':
            bid=float(r['bids'][0][0]);ask=float(r['asks'][0][0]);t=r['recv_ms'];bq=sum(float(x[0])*float(x[1]) for x in r['bids']);aq=sum(float(x[0])*float(x[1]) for x in r['asks'])
        else:
            bid=r['bid'];ask=r['ask'];t=r['t'];bq=bid*r['bidqty'];aq=ask*r['askqty']
        mid=(bid+ask)/2; vals.append({'t':t,'mid':mid,'spread_bp':(ask-bid)/mid*1e4,'bid_depth_usd':bq,'ask_depth_usd':aq})
    return vals

def nearest(vals,t):
    if not vals:return None
    return min(vals,key=lambda r:abs(r['t']-t))

def segment(vals,a,b):
    xs=[r for r in vals if a<=r['t']<b]
    if not xs:return {'rows':0}
    out={'rows':len(xs),'first_mid':xs[0]['mid'],'last_mid':xs[-1]['mid'],'mean_spread_bp':sum(r['spread_bp'] for r in xs)/len(xs),'mean_bid_depth_usd':sum(r['bid_depth_usd'] for r in xs)/len(xs),'mean_ask_depth_usd':sum(r['ask_depth_usd'] for r in xs)/len(xs)}
    out['change_bp']=(xs[-1]['mid']/xs[0]['mid']-1)*1e4 if xs[0]['mid'] else None
    return out

def latest_jsonl(path):
    if not path.exists():return None
    for line in reversed(path.read_text(errors='ignore').splitlines()[-200:]):
        try:return json.loads(line)
        except:pass
    return None

def main():
    now=int(dt.datetime.now(dt.timezone.utc).timestamp()*1000)
    center=ms('2026-12-16T21:00:00Z')
    window=15*60*1000
    spotraw,perpraw=load_rows(center,window)
    spot=rowstats(spotraw,'spot');perp=rowstats(perpraw,'perp')
    boundaries=[ms('2026-12-16T20:55:00Z'),center,ms('2026-12-16T21:05:00Z'),ms('2026-12-16T21:10:00Z')]
    pairs=[]
    for r in spot:
        p=nearest(perp,r['t'])
        if p and abs(p['t']-r['t'])<=1500:
            pairs.append({'t':r['t'],'basis_bp':(p['mid']/r['mid']-1)*1e4,'spot_mid':r['mid'],'perp_mid':p['mid']})
    def bstat(a,b):
        xs=[r['basis_bp'] for r in pairs if a<=r['t']<b]
        return {'rows':len(xs),'mean_basis_bp':sum(xs)/len(xs) if xs else None,'min_basis_bp':min(xs) if xs else None,'max_basis_bp':max(xs) if xs else None,'last_basis_bp':xs[-1] if xs else None}
    rwa=latest_jsonl(RWA);ext=latest_jsonl(EXT)
    dyn=(rwa or {}).get('dynamic',{}).get('MUU',{})
    row={'event_type':'muu_offhours_seam_check','research_only':True,'captured_utc':utc(now),'spot_segments':{'pre_regular_2055_2100':segment(spot,boundaries[0],boundaries[1]),'transition_2100_2105':segment(spot,boundaries[1],boundaries[2]),'post_2105_2110':segment(spot,boundaries[2],boundaries[3])},'perp_segments':{'pre_regular_2055_2100':segment(perp,boundaries[0],boundaries[1]),'transition_2100_2105':segment(perp,boundaries[1],boundaries[2]),'post_2105_2110':segment(perp,boundaries[2],boundaries[3])},'basis_segments':{'pre_regular_2055_2100':bstat(boundaries[0],boundaries[1]),'transition_2100_2105':bstat(boundaries[1],boundaries[2]),'post_2105_2110':bstat(boundaries[2],boundaries[3])},'rwa_market_status':(rwa or {}).get('market_status'),'rwa_muu_dynamic':dyn,'external_venue_snapshot':(ext or {}).get('venues',ext)}
    payload=json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False)
    row['sha256']=hashlib.sha256(payload.encode()).hexdigest()
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with OUT.open('a') as f:f.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({'captured_utc':row['captured_utc'],'basis':row['basis_segments'],'rwa_status':row['rwa_market_status'],'dyn':{k:dyn.get(k) for k in ['token_price','reference_price','shares_multiplier','open_state','market_status','reason_code']},'sha256':row['sha256']},indent=2,allow_nan=False))
if __name__=='__main__':main()
