"""Causal sequence-model validation for high-frequency tokenized-equity perpetual books.

Research-only measurement. Positive rank IC is not executable alpha: visible
spread, queue position, adverse selection, latency and inventory can dominate
short-horizon prediction.
"""
import argparse,gzip,hashlib,json,math,os,stat,time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader,TensorDataset
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV

SYMS=['SOXLUSDT','SOXSUSDT','MUUSDT','SNXXUSDT','KORUUSDT','MRVLUSDT','AMDUSDT','MVLLUSDT','SQQQUSDT','TQQQUSDT','MUUUSDT','SPYUSDT']
BASE='/home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream'
HOURS=['20261216_00','20261216_01','20261216_02','20261216_03','20261216_04','20261216_05','20261216_06','20261216_07']
CACHE=str(Path.home()/'.cache'/'marketzero'/'perp_lob_cache')
LEVELS=10;L=20;H=20;STRIDE=4;MAXGAP=760

def openp(p):
    return gzip.open(p,'rt',encoding='utf8',errors='ignore') if p.endswith('.gz') else open(p,encoding='utf8',errors='ignore')

def secure_cache_dir(cache_dir):
    path = Path(cache_dir)
    if path.exists():
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"cache path is not a real directory: {path}")
        if hasattr(os, "getuid") and info.st_uid != os.getuid():
            raise ValueError(f"cache directory is owned by another local account: {path}")
        if stat.S_IMODE(info.st_mode) & 0o022:
            raise ValueError(f"cache directory is writable by group/other users: {path}")
    else:
        path.mkdir(mode=0o700, parents=True)
    return path


def source_path(hour, base_dir=None):
    base = Path(base_dir or BASE)
    compressed = base / f"binance_execution_stream_{hour}.jsonl.gz"
    return compressed if compressed.exists() else base / f"binance_execution_stream_{hour}.jsonl"


def source_metadata(hour, base_dir=None):
    source = source_path(hour, base_dir)
    try:
        info = source.stat()
        return f"{source}:{info.st_size}:{info.st_mtime_ns}"
    except FileNotFoundError:
        return f"{source}:missing"


def cache_path(hour, base_dir=None, symbols=None, cache_dir=None, levels=None, source_meta=None):
    base = str(base_dir or BASE)
    syms = list(symbols or SYMS)
    cache = str(cache_dir or CACHE)
    level_count = int(levels or LEVELS)
    if source_meta is None:
        source_meta = source_metadata(hour, base)
    key = hashlib.sha256((base + "|" + hour + "|" + ",".join(syms) + "|" + str(level_count) + "|" + source_meta + "|v3").encode()).hexdigest()[:16]
    return str(Path(cache) / f"{hour}_{key}.npz")


def parse_file(hour, base_dir=None, symbols=None, cache_dir=None, levels=None, source_meta=None):
    base = str(base_dir or BASE)
    syms = list(symbols or SYMS)
    cache = str(cache_dir or CACHE)
    level_count = int(levels or LEVELS)
    secure_cache_dir(cache)
    outcache = cache_path(hour, base, syms, cache, level_count, source_meta)
    if os.path.exists(outcache):
        return hour, "cached"
    p = str(source_path(hour, base))
    data = {s: {"t": [], "x": [], "mid": []} for s in syms}
    raw = {s: [] for s in syms}
    with openp(p) as f:
        for line in f:
            if "depth20@500ms" not in line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            sym = r.get("symbol")
            if sym not in data:
                continue
            d = r.get("data") or {}
            bids = d.get("b") or []
            asks = d.get("a") or []
            if len(bids) < level_count or len(asks) < level_count:
                continue
            try:
                bp = np.array([[float(v[0]), float(v[1])] for v in bids[:level_count]], dtype=np.float64)
                ap = np.array([[float(v[0]), float(v[1])] for v in asks[:level_count]], dtype=np.float64)
            except Exception:
                continue
            bb, aa = bp[0, 0], ap[0, 0]
            if bb <= 0 or aa <= bb:
                continue
            mid = (bb + aa) / 2
            raw[sym].append((int(round(float(r["recv_unix"]) * 1000)), mid, bp, ap))
    for sym in syms:
        rows = raw[sym]
        if len(rows) < 100:
            continue
        rows.sort(key=lambda z: z[0])
        mids = []
        for t, mid, bp, ap in rows:
            bb = bp[0, 0]
            aa = ap[0, 0]
            mids.append(mid)
            feat = []
            for i in range(level_count):
                feat.extend([(bp[i, 0] / mid - 1) * 1e4, math.log1p(bp[i, 1]), (ap[i, 0] / mid - 1) * 1e4, math.log1p(ap[i, 1])])
            qb = bp[:level_count, 1]
            qa = ap[:level_count, 1]
            spread = (aa / bb - 1) * 1e4
            w = bp[0, 1] + ap[0, 1] + 1e-12
            micro = (aa * bp[0, 1] + bb * ap[0, 1]) / w
            for k in (1, 5, 10):
                count = min(k, level_count)
                feat.append(math.log((qb[:count].sum() + 1e-12) / (qa[:count].sum() + 1e-12)))
            feat.extend([spread, (micro / mid - 1) * 1e4, math.log((qb.sum() + 1e-12) / (qa.sum() + 1e-12))])
            j = len(mids) - 1
            r1 = (mids[j] / mids[j - 1] - 1) * 1e4 if j >= 1 else 0.0
            r5 = (mids[j] / mids[j - 5] - 1) * 1e4 if j >= 5 else 0.0
            arr = np.array(mids[max(0, j - 5):j + 1], dtype=np.float64)
            v5 = float(np.std(np.diff(np.log(arr))) * 1e4) if j >= 5 else 0.0
            feat.extend([r1, r5, v5])
            data[sym]["t"].append(t)
            data[sym]["x"].append(feat)
            data[sym]["mid"].append(mid)
    arrays = {}
    for si, sym in enumerate(syms):
        d = data[sym]
        arrays[f"s{si}_t"] = np.array(d["t"], dtype=np.int64)
        arrays[f"s{si}_x"] = np.array(d["x"], dtype=np.float32)
        arrays[f"s{si}_mid"] = np.array(d["mid"], dtype=np.float64)
    np.savez_compressed(outcache, **arrays)
    return hour, "parsed"


def write_prediction_archive(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    return path


def parse_file_job(job):
    hour, base, syms, cache, level_count, source_meta = job
    return parse_file(hour, base, syms, cache, level_count, source_meta)


def load_cached(source_metas=None):
    data={s:{'t':[],'x':[],'mid':[]} for s in SYMS}
    for hour in HOURS:
        z=np.load(cache_path(hour, source_meta=(source_metas or {}).get(hour)))
        for si,sym in enumerate(SYMS):
            data[sym]['t'].append(z[f's{si}_t']);data[sym]['x'].append(z[f's{si}_x']);data[sym]['mid'].append(z[f's{si}_mid'])
    for sym in SYMS:
        for k in ('t','x','mid'):
            parts=[arr for arr in data[sym][k] if arr.shape[0] > 0]
            data[sym][k]=np.concatenate(parts) if parts else np.array([])
        order=np.argsort(data[sym]['t'])
        data[sym]['t']=data[sym]['t'][order];data[sym]['x']=data[sym]['x'][order];data[sym]['mid']=data[sym]['mid'][order]
        print(sym,len(data[sym]['t']),flush=True)
    return data

def make_sequences(data):
    xs=[];ys=[];ts=[];label_ts=[];sids=[];spreads=[]
    for si,sym in enumerate(SYMS):
        d=data[sym];t=d['t'];x=d['x'];mid=d['mid'];n=len(t)
        spread_idx=4*LEVELS+3
        for end in range(L-1,n-H,STRIDE):
            st=end-L+1;last=end+H
            gaps=np.diff(t[st:last+1])
            if len(gaps)==0 or gaps.max()>MAXGAP:continue
            xs.append(x[st:end+1]);ys.append((mid[last]/mid[end]-1)*1e4);ts.append(int(t[end]));label_ts.append(int(t[last]));sids.append(si);spreads.append(x[end,spread_idx])
    X=np.stack(xs).astype(np.float32);y=np.array(ys,dtype=np.float32);tt=np.array(ts,dtype=np.int64);ltt=np.array(label_ts,dtype=np.int64);sid=np.array(sids,dtype=np.int64);spr=np.array(spreads,dtype=np.float32)
    order=np.argsort(tt)
    print('sequences',len(y),'per-symbol',np.bincount(sid,minlength=len(SYMS)),'target std',float(np.std(y)),flush=True)
    return X[order],y[order],tt[order],ltt[order],sid[order],spr[order]

class GRUModel(nn.Module):
    def __init__(self,nf):
        super().__init__();self.g=nn.GRU(nf,64,batch_first=True,num_layers=1);self.h=nn.Sequential(nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x):
        o,_=self.g(x);return self.h(o[:,-1]).squeeze(-1)

class DeepLOB(nn.Module):
    def __init__(self,nf):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv1d(nf,32,1),nn.LeakyReLU())
        self.b1=nn.Conv1d(32,16,1)
        self.b3=nn.Sequential(nn.Conv1d(32,16,1),nn.LeakyReLU(),nn.Conv1d(16,16,3,padding=1))
        self.b5=nn.Sequential(nn.Conv1d(32,16,1),nn.LeakyReLU(),nn.Conv1d(16,16,5,padding=2))
        self.act=nn.LeakyReLU()
        self.mix=nn.Sequential(nn.Conv1d(48,64,3,padding=1),nn.LeakyReLU(),nn.Conv1d(64,64,3,padding=1),nn.LeakyReLU())
        self.lstm=nn.LSTM(64,64,batch_first=True)
        self.head=nn.Sequential(nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x):
        z=self.stem(x.transpose(1,2))
        z=torch.cat([self.b1(z),self.b3(z),self.b5(z)],1)
        z=self.mix(self.act(z)).transpose(1,2)
        o,_=self.lstm(z)
        return self.head(o[:,-1]).squeeze(-1)

def metrics(pred,y,sid,spr):
    pred=np.asarray(pred);ic=float(spearmanr(pred,y).statistic);mse=float(np.mean((pred-y)**2));sign=float(np.mean(np.sign(pred)==np.sign(y)))
    q=np.quantile(pred,[.1,.9]);topm=pred>=q[1];botm=pred<=q[0]
    top=float(y[topm].mean());bot=float(y[botm].mean())
    # conservative taker accounting: one full spread per round trip
    top_net=float((y[topm]-spr[topm]).mean());bot_net=float((-y[botm]-spr[botm]).mean())
    per=[]
    for si in sorted(set(sid)):
        m=sid==si
        if m.sum()>20 and len(np.unique(pred[m]))>1:
            per.append({'symbol':SYMS[si],'ic':float(spearmanr(pred[m],y[m]).statistic),'n':int(m.sum()),'mean_spread_bp':float(spr[m].mean())})
    return {'ic':ic,'mse':mse,'sign_acc':sign,'top10_mean_bp':top,'bottom10_mean_bp':bot,'long_short_bp':top-bot,'top10_taker_net_bp':top_net,'bottom10_taker_net_bp':bot_net,'mean_spread_bp':float(spr.mean()),'per_symbol':per}

def train_model(model,Xn,yscaled,train,val,test,y,sid,spr,dev,ystd,name,max_epochs=30):
    model=model.to(dev);opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    lossfn=nn.HuberLoss(delta=1.5)
    train_rows=int(train.sum())
    if train_rows < 2:
        raise ValueError("insufficient training rows for sequence model")
    dl=DataLoader(TensorDataset(torch.tensor(Xn[train]),torch.tensor(yscaled[train])),batch_size=min(512,train_rows),shuffle=True,drop_last=False,num_workers=0)
    best=-999;beststate=None;bad=0
    for ep in range(1,int(max_epochs)+1):
        model.train();tot=0;cnt=0
        for xb,yb in dl:
            xb=xb.to(dev,non_blocking=True);yb=yb.to(dev,non_blocking=True)
            opt.zero_grad();loss=lossfn(model(xb),yb);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            tot+=float(loss.detach().cpu())*len(xb);cnt+=len(xb)
        model.eval()
        with torch.no_grad():
            pv=[]
            for i in range(0,int(val.sum()),4096):
                xv=torch.tensor(Xn[val][i:i+4096],dtype=torch.float32).to(dev);pv.append(model(xv).cpu().numpy())
            pv=np.concatenate(pv)*ystd
        vic=float(spearmanr(pv,y[val]).statistic)
        print(name,'epoch',ep,'trainloss',tot/max(cnt,1),'val_ic',vic,flush=True)
        if vic>best:
            best=vic;beststate={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};bad=0
        else:
            bad+=1
            if bad>=4:break
    if beststate:model.load_state_dict(beststate)
    model.eval();pts=[]
    with torch.no_grad():
        for i in range(0,int(test.sum()),4096):
            xt=torch.tensor(Xn[test][i:i+4096],dtype=torch.float32).to(dev);pts.append(model(xt).cpu().numpy())
    pt=np.concatenate(pts)*ystd
    res=metrics(pt,y[test],sid[test],spr[test]);print(name.upper(),json.dumps(res),flush=True)
    return res,pt

def parse_args(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--base-dir',default='/home/ubuntu/repos/marketzero/artifacts/binance_execution_depth_stream')
    parser.add_argument('--hours',default='20261216_00,20261216_01,20261216_02,20261216_03,20261216_04,20261216_05,20261216_06,20261216_07')
    parser.add_argument('--symbols',default='SOXLUSDT,SOXSUSDT,MUUSDT,SNXXUSDT,KORUUSDT,MRVLUSDT,AMDUSDT,MVLLUSDT,SQQQUSDT,TQQQUSDT,MUUUSDT,SPYUSDT')
    parser.add_argument('--cache-dir',default='/tmp/perp_lob_cache')
    parser.add_argument('--levels',type=int,default=10)
    parser.add_argument('--context-steps',type=int,default=20)
    parser.add_argument('--horizon-steps',type=int,default=20)
    parser.add_argument('--stride-steps',type=int,default=4)
    parser.add_argument('--max-gap-ms',type=int,default=760)
    parser.add_argument('--processes',type=int,default=4)
    parser.add_argument('--max-epochs',type=int,default=30)
    parser.add_argument('--out',default=None)
    parser.add_argument('--predictions-out',default=None)
    return parser.parse_args(argv)


def main(argv=None):
    global BASE,HOURS,SYMS,CACHE,LEVELS,L,H,STRIDE,MAXGAP
    args=parse_args(argv)
    BASE=args.base_dir
    HOURS=[part.strip() for part in args.hours.split(',') if part.strip()]
    SYMS=[part.strip().upper() for part in args.symbols.split(',') if part.strip()]
    CACHE=args.cache_dir
    os.makedirs(CACHE,exist_ok=True)
    LEVELS=args.levels;L=args.context_steps;H=args.horizon_steps;STRIDE=args.stride_steps;MAXGAP=args.max_gap_ms
    torch.manual_seed(11);np.random.seed(11)
    secure_cache_dir(CACHE)
    source_metas={hour:source_metadata(hour,BASE) for hour in HOURS}
    jobs=[(hour,BASE,list(SYMS),CACHE,LEVELS,source_metas[hour]) for hour in HOURS]
    with Pool(max(1,args.processes)) as pool:print(list(pool.map(parse_file_job,jobs)),flush=True)
    data=load_cached(source_metas);X,y,tt,ltt,sid,spr=make_sequences(data)
    n=len(y)
    if n<100:raise ValueError('insufficient causal sequence rows')
    b1=int(n*.6);b2=int(n*.8)
    train=ltt<tt[b1]
    val=(tt>=tt[b1])&(ltt<tt[b2])
    test=tt>=tt[b2]
    print('split',train.sum(),val.sum(),test.sum(),flush=True)
    if int(val.sum()) == 0 or int(test.sum()) == 0:
        raise ValueError('horizon purge leaves an empty validation or test split; use more history or a shorter horizon')
    ns=len(SYMS);oh=np.zeros((len(y),L,ns),dtype=np.float32)
    for i in range(len(y)):oh[i,:,sid[i]]=1
    X=np.concatenate([X,oh],axis=2)
    flat=X[train].reshape(-1,X.shape[-1]);mean=flat.mean(0);std=flat.std(0)+1e-6;mean[-ns:]=0;std[-ns:]=1
    Xn=((X-mean)/std).astype(np.float32)
    xr=Xn[:,-1,:]
    ridge=RidgeCV(alphas=np.logspace(-3,4,15)).fit(xr[train],y[train])
    pr=ridge.predict(xr[test]);ridge_metrics=metrics(pr,y[test],sid[test],spr[test]);print('RIDGE',json.dumps(ridge_metrics),flush=True)
    dev='cuda' if torch.cuda.is_available() else 'cpu';print('device',dev,flush=True)
    ystd=float(np.std(y[train]))+1e-9;yscaled=(y/ystd).astype(np.float32)
    gru_metrics,gru_pred=train_model(GRUModel(Xn.shape[-1]),Xn,yscaled,train,val,test,y,sid,spr,dev,ystd,'gru',args.max_epochs)
    deeplob_metrics,deeplob_pred=train_model(DeepLOB(Xn.shape[-1]),Xn,yscaled,train,val,test,y,sid,spr,dev,ystd,'deeplob',args.max_epochs)
    row={
        'event_type':'binance_deeplob_sequence_validation',
        'research_only':True,
        'live_trading_authorized':False,
        'causality_note':'chronological split with target-horizon purge; normalization fitted on training rows only',
        'execution_caution':'rank IC is not executable PnL; spread, queueing, adverse selection, latency, inventory, and funding are not fully modeled',
        'symbols':SYMS,
        'hours':HOURS,
        'context_steps':L,
        'horizon_steps':H,
        'stride_steps':STRIDE,
        'sequence_count':int(n),
        'split_counts':{'train':int(train.sum()),'validation':int(val.sum()),'test':int(test.sum())},
        'ridge':ridge_metrics,
        'gru':gru_metrics,
        'deeplob':deeplob_metrics,
    }
    if args.predictions_out:
        pred_path=Path(args.predictions_out);pred_path.parent.mkdir(parents=True,exist_ok=True)
        write_prediction_archive(
            pred_path,
            event_time_ms=tt[test],
            label_time_ms=ltt[test],
            symbol_id=sid[test],
            symbol=np.array(SYMS),
            target_bp=y[test],
            spread_bp=spr[test],
            ridge_pred_bp=pr,
            gru_pred_bp=gru_pred,
            deeplob_pred_bp=deeplob_pred,
        )
        row['predictions_out']=str(pred_path)
        row['predictions_note']='test rows only; predictions are validation-selected causal model outputs in basis points'
    if args.out:
        out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
        with out.open('a',encoding='utf-8') as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print('SUMMARY',json.dumps(row),flush=True)
    return row


if __name__=='__main__':main()