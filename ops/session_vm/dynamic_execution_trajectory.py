#!/usr/bin/env python3
"""Counterfactual decision-row extraction for dynamic execution research. Causal research prototype."""
import sys
import numpy as np
sys.path.insert(0,'/home/ubuntu')
from dynamic_execution_simulator import SIDE, top

def passive_outcome(depth_group,trade_group,start_index,side_name,timeout_seconds,episode_start_ms=None):
    sign=SIDE[side_name];start=depth_group.iloc[int(start_index)]
    bid,bq,ask,aq,mid0=top(start)
    order_price=bid if side_name=='buy' else ask;queue=bq if side_name=='buy' else aq
    if order_price<=0 or queue<=0 or mid0<=0:return None
    taker0=ask if side_name=='buy' else bid
    start_ms=int(episode_start_ms) if episode_start_ms is not None else int(start['recv_ms']);end_ms=start_ms+int(timeout_seconds*1000)
    maker=True if side_name=='buy' else False
    tr=trade_group
    if len(tr):
      ev=tr['transact_time'] if 'transact_time' in tr else tr['recv_ms']
      fut=tr.loc[(tr.recv_ms>start_ms)&(ev>start_ms)&(tr.recv_ms<=end_ms)&(tr.is_buyer_maker==maker)]
    else:fut=tr
    filled=False;fill_ms=None;consumed=0.0
    for x in fut.itertuples(index=False):
      price=float(x.price);through=price<order_price if side_name=='buy' else price>order_price
      if through or price==order_price:
       if through or (price == order_price and (consumed := consumed + float(x.quantity)) > queue):
        filled=True;fill_ms=int(x.recv_ms);break
    if filled:
      event_ms=fill_ms;exec_price=order_price
    else:
      times=depth_group.recv_ms.to_numpy(np.int64);pos=int(np.searchsorted(times,end_ms,'left'))
      if pos>=len(depth_group) or int(depth_group.iloc[pos].recv_ms)-end_ms>2000:return None
      row=depth_group.iloc[pos];event_ms=end_ms;exec_price=float(row.asks[0][0]) if side_name=='buy' else float(row.bids[0][0])
    if side_name=='buy':never=(taker0-exec_price)/mid0*1e4
    else:never=(exec_price-taker0)/mid0*1e4
    return {'start_ms':start_ms,'end_ms':end_ms,'mid0':mid0,'taker0':taker0,'order_price':order_price,'queue_ahead':queue,'filled':filled,'fill_ms':fill_ms,'event_ms':event_ms,'never_savings':float(never),'initial_spread_bps':(ask-bid)/mid0*1e4,'queue_ahead_notional':float(queue*order_price)}

def decision_rows_for_episode(depth_group,trade_group,start_index,side_name,timeout_seconds=60,episode_start_ms=None):
    base=passive_outcome(depth_group,trade_group,start_index,side_name,timeout_seconds,episode_start_ms=episode_start_ms)
    if base is None:return []
    rows=depth_group.reset_index(drop=True);sign=SIDE[side_name]
    active_end=base['fill_ms'] if base['filled'] else base['end_ms']
    out=[]
    idxs=list(range(int(start_index)+1,len(rows)))
    for j,i in enumerate(idxs):
      row=rows.iloc[i];now=int(row.recv_ms)
      if now<base['start_ms']:continue
      if now>=active_end or now>base['end_ms']:break
      if i+1>=len(rows):break
      nxt=rows.iloc[i+1];next_ms=int(nxt.recv_ms)
      if next_ms-now>2000:continue
      # If the passive order fills before the cancellation can take effect, cancel fails and the fill stands.
      fill_before_cancel=base['filled'] and base['fill_ms'] is not None and base['fill_ms']<=next_ms
      if fill_before_cancel:
        exec_price=base['order_price']
      else:
        exec_price=float(nxt.asks[0][0]) if side_name=='buy' else float(nxt.bids[0][0])
      if side_name=='buy':cancel=(base['taker0']-exec_price)/base['mid0']*1e4
      else:cancel=(exec_price-base['taker0'])/base['mid0']*1e4
      b,bq,a,aq,mid=top(row)
      current_exec=a if side_name=='buy' else b
      current_cancel=(base['taker0']-current_exec)/base['mid0']*1e4 if side_name=='buy' else (current_exec-base['taker0'])/base['mid0']*1e4
      micro=(b*aq+a*bq)/(bq+aq) if bq+aq else mid
      bids=np.asarray(row.bids,float);asks=np.asarray(row.asks,float)
      if side_name=='buy':
       order_distance=(b-base['order_price'])/mid*1e4
       same_qty=bq;opp_qty=aq
      else:
       order_distance=(base['order_price']-a)/mid*1e4
       same_qty=aq;opp_qty=bq
      vals={'symbol':row.symbol,'side':side_name,'start_ms':base['start_ms'],'decision_ms':now,'elapsed_ms':now-base['start_ms'],'time_remaining_ms':base['end_ms']-now,
            'cancel_savings':float(cancel),'current_cancel_savings':float(current_cancel),'never_savings':base['never_savings'],'oracle_improvement':float(cancel-base['never_savings']),
            'filled_eventually':base['filled'],'mid_move_adverse_bps':float(sign*(mid-base['mid0'])/base['mid0']*1e4),
            'microprice_deviation_bps':float((micro-mid)/mid*1e4),'spread_bps':float((a-b)/mid*1e4),
            'order_distance_bps':float(order_distance),'same_side_best_qty':float(same_qty),'opposite_side_best_qty':float(opp_qty),'queue_to_same_best_ratio':float(base['queue_ahead']/same_qty) if same_qty else 0.0,
            'top_depth_imbalance':float((bq-aq)/(bq+aq)) if bq+aq else 0.0,'initial_spread_bps':base['initial_spread_bps'],'queue_ahead_notional':base['queue_ahead_notional']}
      for n in (5,10,20):
       m=min(n,len(bids),len(asks));bd=float(np.sum(bids[:m,1]));ad=float(np.sum(asks[:m,1]));vals[f'cum_depth_imbalance_{n}']=float((bd-ad)/(bd+ad)) if bd+ad else 0.0
      out.append(vals)
    return out

def extract_symbol_hour(depth,trades,symbol,interval_seconds=30,timeout_seconds=60):
    dg=depth[depth.symbol==symbol].sort_values('recv_ms').reset_index(drop=True)
    tg=trades[trades.symbol==symbol].sort_values('recv_ms').reset_index(drop=True) if len(trades) else trades
    recv=dg.recv_ms.to_numpy(np.int64);first=int(recv[0])+35_000;last=int(recv[-1])-int(timeout_seconds*1000)-2500
    probe=((first+interval_seconds*1000-1)//(interval_seconds*1000))*interval_seconds*1000
    rows=[]
    while probe<=last:
      idx=int(np.searchsorted(recv,probe,'right'))-1
      if idx>=0 and probe-int(recv[idx])<=1500:
       for side in SIDE:rows.extend(decision_rows_for_episode(dg,tg,idx,side,timeout_seconds,episode_start_ms=probe))
      probe+=interval_seconds*1000
    return rows
