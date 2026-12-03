import copy, hashlib, json, math, os, platform, random, struct, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torch.nn.utils import parameters_to_vector, vector_to_parameters

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),
            nn.Linear(32*7*7,64),nn.ReLU(),nn.Linear(64,10))
    def forward(self,x): return self.net(x)

def vector(model):
    return parameters_to_vector(model.parameters()).detach().float().cpu().clone()

def load_vector(model,v):
    vector_to_parameters(v.to(DEVICE).clone(),model.parameters())

def load_data(cfg, seed, data_root='/content/fashion_mnist'):
    from torchvision import datasets, transforms
    transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.2860,),(0.3530,))])
    full=datasets.FashionMNIST(data_root,train=True,download=True,transform=transform)
    test=datasets.FashionMNIST(data_root,train=False,download=True,transform=transform)
    rng=np.random.default_rng(seed)
    labels=np.asarray(full.targets)
    tr,va=[],[]
    for c in range(10):
        ids=rng.permutation(np.flatnonzero(labels==c)); va.extend(ids[:500]); tr.extend(ids[500:])
    tr=rng.permutation(tr); va=rng.permutation(va)
    if cfg['max_train']: tr=tr[:cfg['max_train']]
    if cfg['max_eval']:
        va=va[:cfg['max_eval']]
        test=Subset(test,rng.permutation(len(test))[:cfg['max_eval']].tolist())
    return full, tr, labels[tr], Subset(full,va.tolist()), test

def partition(ids,labels,n,setting,seed):
    rng=np.random.default_rng(seed)
    if setting=='iid': parts=np.array_split(rng.permutation(ids),n)
    elif setting=='noniid':
        # Two label-sorted shards per client, assigned without replacement.
        order=np.argsort(labels,kind='stable')
        shards=np.array_split(np.asarray(ids)[order],2*n)
        order=rng.permutation(2*n)
        parts=[np.concatenate([shards[order[2*i]],shards[order[2*i+1]]]) for i in range(n)]
    else: raise ValueError(setting)
    flat=np.concatenate(parts)
    assert len(flat)==len(ids) and len(np.unique(flat))==len(ids)
    return [p.tolist() for p in parts]

def similarity(delta,previous):
    if previous is None: return None
    den=float(delta.norm()*previous.norm())
    if den<1e-12: return None
    return float(torch.dot(delta,previous)/den)

def encode_update(u,k,round_id,client_id,dense=False):
    # A concrete wire format: uint8 mode, uint32 round/client/count,
    # followed by float32 values (dense), or int32 indices + float32 values.
    u=u.detach().cpu().float(); d=u.numel()
    assert d<2**31 and 1<=k<=d
    if dense:
        payload=struct.pack('<BIII',0,round_id,client_id,d)+u.numpy().astype('<f4').tobytes()
        decoded=torch.from_numpy(np.frombuffer(payload, dtype='<f4',offset=13).copy())
    else:
        idx=torch.topk(u.abs(),k,sorted=False).indices
        payload=struct.pack('<BIII',1,round_id,client_id,k)
        payload+=idx.numpy().astype('<i4').tobytes()+u[idx].numpy().astype('<f4').tobytes()
        inds=np.frombuffer(payload,dtype='<i4',count=k,offset=13).copy()
        vals=np.frombuffer(payload,dtype='<f4',count=k,offset=13+4*k).copy()
        decoded=torch.zeros_like(u); decoded[torch.from_numpy(inds).long()]=torch.from_numpy(vals)
    return decoded,len(payload)

def local_delta(w,ds,cfg,local_seed):
    seed_all(local_seed)
    model=SmallCNN().to(DEVICE); load_vector(model,w); model.train()
    opt=torch.optim.SGD(model.parameters(),lr=cfg['lr'])
    loader=DataLoader(ds,batch_size=cfg['batch_size'],shuffle=True,num_workers=0,
                      generator=torch.Generator().manual_seed(local_seed))
    for _ in range(cfg['local_epochs']):
        for x,y in loader:
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(model(x.to(DEVICE)),y.to(DEVICE))
            loss.backward(); opt.step()
    return vector(model)-w

@torch.no_grad()
def accuracy(w,ds,batch_size=512):
    model=SmallCNN().to(DEVICE); load_vector(model,w); model.eval()
    correct=total=0
    for x,y in DataLoader(ds,batch_size=batch_size,num_workers=0):
        correct+=int((model(x.to(DEVICE)).argmax(1).cpu()==y).sum()); total+=len(y)
    return correct/total

def require_drive():
    if not os.path.ismount('/content/drive'):
        raise RuntimeError('Google Drive is not mounted; refusing temporary storage.')

def atomic_json(path, obj):
    path = Path(path)
    if path.resolve().is_relative_to(Path('/content/drive').resolve()):
        require_drive()
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(path)
    if json.loads(path.read_text()) != obj:
        raise IOError(f'JSON readback failed: {path}')

def allocate(method, reference, scores, dimension, default_k=None):
    """Allocate a reference round's exact integer coordinate budget."""
    count = len(scores)
    informed = sorted(
        (i for i, score in enumerate(scores) if score is not None),
        key=lambda i: (scores[i], i),
    )
    if method == 'replay_adaptive':
        return list(reference)
    if method == 'reverse_matched':
        if not informed:
            return list(reference)
        assigned = [0] * count
        quotas = sorted(reference)
        remaining = []
        for client, score in enumerate(scores):
            if score is None:
                if default_k in quotas:
                    assigned[client] = default_k
                    quotas.remove(default_k)
                else:
                    remaining.append(client)
        for client, k in zip(remaining + informed, quotas):
            assigned[client] = k
        return assigned

    mean, remainder = divmod(sum(reference), count)
    assigned = [mean + int(i < remainder) for i in range(count)]
    if method in {'uniform_matched', 'reweight_high'} or len(informed) < 2:
        return assigned
    if method not in {'rank_adaptive', 'rank_reverse'}:
        raise ValueError(method)

    # Remove the same two quotas regardless of which clients occupy the endpoints.
    first, last = informed[0], informed[-1]
    quotas = sorted(assigned)
    small, large = quotas.pop(0), quotas.pop()
    transfer = min(mean // 4, small - 1, dimension - large)
    recipient, donor = (first, last) if method == 'rank_adaptive' else (last, first)
    for client, k in zip((i for i in range(count) if i not in (first, last)), quotas):
        assigned[client] = k
    assigned[recipient] = large + transfer
    assigned[donor] = small - transfer
    return assigned


SIMILARITY_METHODS = {'adaptive', 'replay_adaptive', 'reverse_matched', 'rank_adaptive', 'rank_reverse', 'reweight_high'}


def reweight(method, weights, scores):
    """Aggregation-weight control: uniform quotas, but move a quarter of the mean weight
    from the lowest- to the highest-similarity client (mirrors the rank transfer)."""
    weights = list(weights)
    informed = sorted((i for i, s in enumerate(scores) if s is not None), key=lambda i: (scores[i], i))
    if method != 'reweight_high' or len(informed) < 2:
        return weights
    shift = min(sum(weights) / len(weights) / 4, weights[informed[0]])
    weights[informed[0]] -= shift
    weights[informed[-1]] += shift
    return weights


def run_one(cfg,seed,setting,method,data,parts,root,matched_k=None, budget=None):
    full,_,_,val,test=data
    spec={'cfg':cfg,'seed':seed,'setting':setting,'method':method,'matched_k':matched_k,'version':1}
    if budget is not None:
        spec['budget'] = budget
        spec['version'] = 2
    tag=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]
    dest=Path(root)/f'{setting}_seed{seed}_{method}_{tag}'; dest.mkdir(parents=True,exist_ok=True)
    final=dest/'result.json'; checkpoint=dest/'checkpoint.pt'
    if final.exists(): return json.loads(final.read_text())
    seed_all(seed); w=vector(SmallCNN()); d=len(w)
    residual=[torch.zeros_like(w) for _ in parts]; previous=None
    history=[]; client_log=[]; up=down=0; start=0
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        w,residual,previous=state['w'],state['residual'],state['previous']
        history,client_log=state['history'],state['client_log']
        up,down,start=state['up'],state['down'],state['next_round']
        print('Resuming',dest.name,'round',start+1,flush=True)
    weights=np.array([len(p) for p in parts],dtype=float); weights/=weights.sum()
    for t in range(start,cfg['rounds']):
        tick=time.time(); agg=torch.zeros_like(w)
        updates = [
            local_delta(w, Subset(full, p), cfg, seed*1000000+t*100+i)
            for i, p in enumerate(parts)
        ]
        scores = [similarity(delta, previous) for delta in updates]
        assigned = (allocate(method, budget[t], scores, d, math.ceil(d*cfg['default_rate']))
                    if budget is not None else None)
        round_w = reweight(method, weights, scores)
        round_up = 0
        for i, (delta, s) in enumerate(zip(updates, scores)):
            if assigned is not None: k=assigned[i]
            elif method=='dense': k=d
            elif method=='fixed10': k=max(1,math.ceil(d*.10))
            elif method=='fixed30': k=max(1,math.ceil(d*.30))
            elif method=='matched': k=int(matched_k)
            elif method=='adaptive':
                rate=cfg['default_rate'] if s is None else (cfg['low_rate'] if s>=cfg['tau'] else cfg['high_rate'])
                k=max(1,math.ceil(d*rate))
            else: raise ValueError(method)
            u=delta if method=='dense' else delta+residual[i]
            sent,nbytes=encode_update(u,k,t,i,dense=method=='dense')
            residual[i]=torch.zeros_like(w) if method=='dense' else u-sent
            agg.add_(sent,alpha=float(round_w[i])); up+=nbytes; round_up+=nbytes
            client_log.append({'round':t+1,'client':i,'similarity':s,'k':k,'fraction':k/d,'uplink_bytes':nbytes})
        if budget is not None and round_up != 13*len(parts) + 8*sum(budget[t]):
            raise RuntimeError('Encoded uplink differs from reference budget')
        # All five clients receive the full current model each round.
        down+=len(parts)*(13+4*d)
        # Similarity methods need g_{t-1}. Either broadcast it explicitly, or (cache_reference,
        # valid under full participation) each client keeps w_{t-1} and computes w_t - w_{t-1}.
        cache=cfg.get('cache_reference',False)
        if not cache and method in SIMILARITY_METHODS and previous is not None: down+=len(parts)*(13+4*d)
        w_old=w; w=w+agg; previous=(w-w_old) if cache else agg.clone()
        if not torch.isfinite(w).all(): raise RuntimeError('Non-finite global model; inspect learning rate')
        row={'round':t+1,'val_accuracy':accuracy(w,val),'uplink_bytes':up,
             'downlink_bytes':down,'total_bytes':up+down,'seconds':time.time()-tick}
        history.append(row)
        atomic_json(dest/'progress.json',{'spec':spec,'history':history,'clients':client_log})
        tmp=dest/'checkpoint.tmp'
        torch.save({'w':w,'residual':residual,'previous':previous,'history':history,'client_log':client_log,
                    'up':up,'down':down,'next_round':t+1},tmp); tmp.replace(checkpoint)
        print(f'{setting} seed={seed} {method} {t+1}/{cfg["rounds"]} val={row["val_accuracy"]:.3f} up={up/1e6:.2f} MB',flush=True)
    result={'spec':spec,'dimension':d,'history':history,'clients':client_log,
            'final_test_accuracy':accuracy(w,test),'uplink_bytes':up,'downlink_bytes':down,'total_bytes':up+down}
    atomic_json(final,result)
    return result


def train_seed(seed, cfg, root):
    require_drive()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Select a GPU runtime.')
    torch.cuda.set_per_process_memory_fraction(0.16, device=0)
    print(f'seed={seed} pid={os.getpid()} GPU={torch.cuda.get_device_name(0)}', flush=True)
    results = []
    data = load_data(cfg, seed)
    for setting in cfg['settings']:
        parts = partition(data[1], data[2], cfg['clients'], setting, seed)
        adaptive = run_one(cfg, seed, setting, 'adaptive', data, parts, root)
        results.append(adaptive)
        atomic_json(root / 'all_results.json', results)
        mean_k = round(np.mean([r['k'] for r in adaptive['clients']]))
        for method in ['dense', 'fixed10', 'fixed30', 'matched']:
            require_drive()
            r = run_one(cfg, seed, setting, method, data, parts, root,
                        mean_k if method == 'matched' else None)
            results.append(r)
            atomic_json(root / 'all_results.json', results)
    print(f'COMPLETE seed={seed} runs={len(results)}', flush=True)
    return results

if __name__ == '__main__':
    import sys
    cfg = json.loads(Path(sys.argv[1]).read_text())
    seed = int(sys.argv[2])
    train_seed(seed, cfg, sys.argv[3])
