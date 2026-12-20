#!/usr/bin/env python3
"""Causal dynamic cancel/stop execution simulator for partial-depth tapes. Research prototype only."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,'/home/ubuntu/repos/marketzero-queue-execution')
sys.path.insert(0,'/home/ubuntu/repos/marketzero-deep-orderflow')
from scripts.analyze_binance_deep_order_flow import load_depth_rows
from scripts.analyze_binance_execution_stream import load_stream_rows

SIDE={'buy':1.0,'sell':-1.0}

def top(row):
    b=row['bids'][0];a=row['asks'][0]
    return float(b[0]),float(b[1]),float(a[0]),float(a[1]),(float(b[0])+float(a[1-1]))/2 if False else (float(b[0])+float(a[0]))/2

def policy_action(policy,mid0,mid,microdev,depthimb,elapsed_ms,side_sign):
    name=policy.get('name','never')
    # Adverse implementation-shortfall movement: upward for a buy, downward for a sell.
    adverse=side_sign*(mid-mid0)/mid0*1e4
    favorable=-adverse
    if name=='never':return None
    if name=='time30' and elapsed_ms>=30_000:return 'cancel_time30'
    if name.startswith('stop') and '_take' not in name:
        x=float(name[4:]);return 'cancel_stop' if adverse>=x else None
    if name.startswith('take'):
        x=float(name[4:]);return 'cancel_take' if favorable>=x else None
    if name.startswith('stop') and '_take' in name:
        a,b=name.split('_take');x=float(a[4:]);y=float(b)
        if adverse>=x:return 'cancel_stop'
        if favorable>=y:return 'cancel_take'
    if name.startswith('microstop'):
        x=float(name[9:]);adev=side_sign*microdev
        return 'cancel_microstop' if adev>=x else None
    if name.startswith('imbstop'):
        x=float(name[7:]);adev=side_sign*depthimb*100.0
        return 'cancel_imbstop' if adev>=x else None
    return None

def simulate_dynamic_episode(depth_group,trade_group,start_index,side_name,timeout_seconds,policy,decision_latency_rows=1):
    sign=SIDE[side_name]
    start=depth_group.iloc[int(start_index)]
    bid,bq,ask,aq,mid0=top(start)
    order_price=bid if side_name=='buy' else ask
    queue=bq if side_name=='buy' else aq
    if order_price<=0 or queue<=0 or mid0<=0:return None
    taker0=ask if side_name=='buy' else bid
    start_ms=int(start['recv_ms']);end_ms=start_ms+int(timeout_seconds*1000)
    maker=True if side_name=='buy' else False
    # Static code uses buyer-maker true for sell-aggressive trades that fill passive bids.
    trade_times=(trade_group['transact_time'] if 'transact_time' in trade_group else trade_group['recv_ms']).to_numpy(np.int64) if len(trade_group) else np.array([],dtype=np.int64)
    trade_recv=trade_group['recv_ms'].to_numpy(np.int64) if len(trade_group) else np.array([],dtype=np.int64)
    pos=int(np.searchsorted(trade_recv,start_ms,'right')) if len(trade_group) else 0
    consumed=0.0;filled=False;fill_ms=None;exec_price=None;outcome=None;cancel_reason=None;pending=None
    rows=depth_group.reset_index(drop=True)
    last_i=len(rows)-1
    final_row=None
    for i in range(int(start_index)+1,len(rows)):
        row=rows.iloc[i];now=int(row['recv_ms'])
        if now>end_ms+2000:break
        # Aggressive trades are processed before a pending cancel: cancellation is not a zero-latency race win.
        while pos<len(trade_group) and int(trade_recv[pos])<=now:
            tr=trade_group.iloc[pos];tt=int(trade_times[pos])
            if start_ms<tt<=end_ms and bool(tr['is_buyer_maker'])==maker:
                price=float(tr['price']);through=price<order_price if side_name=='buy' else price>order_price
                if through or price==order_price:
                    if through:
                        filled=True;fill_ms=int(tr['recv_ms']);break
                    consumed+=float(tr['quantity'])
                    if consumed>queue:
                        filled=True;fill_ms=int(tr['recv_ms']);break
            pos+=1
        if filled:
            outcome='filled';exec_price=order_price;event_ms=fill_ms;break
        if now>end_ms:
            final_row=row;outcome='timeout_market';event_ms=end_ms
            exec_price=float(row['asks'][0][0]) if side_name=='buy' else float(row['bids'][0][0])
            break
        if pending:
            outcome=pending;event_ms=now
            exec_price=float(row['asks'][0][0]) if side_name=='buy' else float(row['bids'][0][0])
            cancel_reason=pending
            break
        b,bq2,a,aq2,mid=top(row)
        micro=(b*aq2+a*bq2)/(bq2+aq2) if bq2+aq2 else mid
        microdev=(micro-mid)/mid*1e4
        bids=np.asarray(row['bids'],float);asks=np.asarray(row['asks'],float)
        n=min(20,len(bids),len(asks));bd=float(np.sum(bids[:n,1]));ad=float(np.sum(asks[:n,1]));imb=(bd-ad)/(bd+ad) if bd+ad else 0.0
        act=policy_action(policy,mid0,mid,microdev,imb,now-start_ms,sign)
        if act:pending=act
    if outcome is None:
        outcome='incomplete';return None
    if filled:
        if side_name=='buy':savings=(taker0-exec_price)/mid0*1e4
        else:savings=(exec_price-taker0)/mid0*1e4
    else:
        if side_name=='buy':savings=(taker0-exec_price)/mid0*1e4
        else:savings=(exec_price-taker0)/mid0*1e4
    return {'symbol':start['symbol'],'side':side_name,'start_ms':start_ms,'event_ms':int(event_ms),'outcome':outcome,'filled':bool(filled),'cancel_reason':cancel_reason,'execution_savings_vs_taker_bps':float(savings),'exec_price':float(exec_price),'taker0_price':float(taker0),'mid0':mid0,'initial_spread_bps':(ask-bid)/mid0*1e4,'queue_ahead_notional':float(queue*order_price),'policy':policy.get('name','never')}

def simulate_symbol_hour(depth,trades,symbol,policies,interval_seconds=30,timeout_seconds=60):
    dg=depth[depth.symbol==symbol].sort_values('recv_ms').reset_index(drop=True)
    tg=trades[trades.symbol==symbol].sort_values('recv_ms').reset_index(drop=True) if len(trades) else trades
    rows=[]
    if len(dg)<10:return rows
    recv=dg.recv_ms.to_numpy(np.int64);first=int(recv[0])+35_000;last=int(recv[-1])-int(timeout_seconds*1000)-2500
    probe=((first+interval_seconds*1000-1)//(interval_seconds*1000))*interval_seconds*1000
    while probe<=last:
        idx=int(np.searchsorted(recv,probe,'right'))-1
        if idx>=0 and probe-int(recv[idx])<=1500:
            for side in SIDE:
                for pol in policies:
                    r=simulate_dynamic_episode(dg,tg,idx,side,timeout_seconds,pol)
                    if r:r['probe_ms']=probe;rows.append(r)
        probe+=interval_seconds*1000
    return rows

def load_hour(path):
    _,tr=load_stream_rows([Path(path)]);de=load_depth_rows([Path(path)]);return de,tr

def policy_list():
    out=[{'name':'never'},{'name':'time30'}]
    for x in [2,5,10,20]:out.append({'name':f'stop{x}'})
    for x in [2,5,10,20]:out.append({'name':f'take{x}'})
    for x,y in [(5,5),(10,5),(5,10),(10,10)]:out.append({'name':f'stop{x}_take{y}'})
    for x in [1,2,5]:out.append({'name':f'microstop{x}'})
    for x in [10,20,40]:out.append({'name':f'imbstop{x}'})
    return out
