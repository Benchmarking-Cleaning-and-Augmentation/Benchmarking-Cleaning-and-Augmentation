"""Fixed-ID adapters around RecBole 1.2.1 model implementations.

Only dataset assembly, sampling, checkpoint selection and exposure evaluation
are Pure-specific. RecBole model architecture/loss implementations are retained.
"""
import json, random
import numpy as np
import torch
from scipy import sparse
from common import LOCKED_HERE, SEED
from recbole.model.general_recommender.bpr import BPR
from recbole.model.general_recommender.lightgcn import LightGCN
from recbole.model.sequential_recommender.sasrec import SASRec

def resolved_config(name,device='cpu'):
    c=json.loads((LOCKED_HERE/'config.json').read_text()); c.update(c[name]); c['model']=name; c['device']=device
    c['seed']=SEED  # the only configuration difference from the locked config
    return c

class FixedDataset:
    def __init__(self,train,nusers,nitems): self.train,self.nusers,self.nitems=train,nusers,nitems
    def num(self,field): return (self.nusers if field=='user_id' else self.nitems)+1
    def inter_matrix(self,form='coo'):
        d=self.train
        return sparse.coo_matrix((np.ones(len(d)),(d.user_id,d.item_id)),shape=(self.nusers+1,self.nitems+1))

class CompatibleLightGCN(LightGCN):
    def get_norm_adj_mat(self):
        # Exactly binary D^-1/2 A D^-1/2 as RecBole, avoiding removed scipy DOK._update.
        m=self.interaction_matrix.tocsr(); m.sum_duplicates(); m.data[:]=1
        a=sparse.bmat([[None,m],[m.T,None]],format='csr',dtype=np.float32)
        degrees=np.asarray((a>0).sum(axis=1)).ravel()+1e-7
        inv=sparse.diags(np.power(degrees,-.5)); norm=(inv@a@inv).tocoo()
        return torch.sparse_coo_tensor(np.array([norm.row,norm.col]),norm.data.astype(np.float32),norm.shape,check_invariants=True).coalesce()

def make_model(name,train,nusers,nitems,config):
    random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
    torch.set_num_threads(config['cpu_threads'])
    return {'BPR':BPR,'LightGCN':CompatibleLightGCN,'SASRec':SASRec}[name](config,FixedDataset(train,nusers,nitems)).to(config['device'])

def histories(train,nusers,maxlen=50):
    """Right-pad only train histories; empty users stay zero, never sent to SASRec."""
    arr=np.zeros((nusers+1,maxlen),dtype=np.int64); lengths=np.zeros(nusers+1,dtype=np.int64)
    for u,g in train.groupby('user_id',sort=False):
        seq=g.sort_values(['timestamp','event_id'],kind='stable').item_id.to_numpy()[-maxlen:]
        arr[int(u),:len(seq)]=seq; lengths[int(u)]=len(seq)
    return arr,lengths

class SequenceExamples:
    """Every train prefix/next-item target; history windows built per batch."""
    def __init__(self,train,maxlen=50):
        flat=[]; starts=[]; ends=[]; targets=[]
        for _,g in train.groupby('user_id',sort=False):
            seq=g.sort_values(['timestamp','event_id'],kind='stable').item_id.to_numpy()
            offset=len(flat); flat.extend(seq)
            for end in range(1,len(seq)):
                starts.append(offset+max(0,end-maxlen)); ends.append(offset+end); targets.append(int(seq[end]))
        self.flat=np.asarray(flat,dtype=np.int64); self.starts=np.asarray(starts); self.ends=np.asarray(ends)
        self.targets=np.asarray(targets); self.maxlen=maxlen
    def __len__(self): return len(self.targets)
    def batch(self,idx,device):
        lengths=self.ends[idx]-self.starts[idx]; pos=np.arange(min(self.maxlen,int(lengths.max())))
        indices=self.starts[idx,None]+pos[None,:]; keep=pos[None,:]<lengths[:,None]
        seq=np.zeros(keep.shape,dtype=np.int64); seq[keep]=self.flat[indices[keep]]
        return {'item_id_list':torch.as_tensor(seq,device=device), 'item_length':torch.as_tensor(lengths,device=device),
                'item_id':torch.as_tensor(self.targets[idx],device=device)}

class Scorer:
    """Cache fixed-cutoff vectors once; scores never read evaluation labels/items as history."""
    def __init__(self,model,name,train,nusers,config):
        self.name,self.model,self.device,self.config=name,model,config['device'],config
        self.history,self.lengths=histories(train,nusers,config['MAX_ITEM_LIST_LENGTH'])
        model.eval()
        with torch.no_grad():
            if name=='BPR': self.users,self.items=model.user_embedding.weight,model.item_embedding.weight
            elif name=='LightGCN': self.users,self.items=model.forward()
            else:
                self.items=model.item_embedding.weight
                self.users=torch.zeros((nusers+1,config['hidden_size']),device=self.device)
                nonempty=np.flatnonzero(self.lengths>0)
                for start in range(0,len(nonempty),config['eval_batch_size']):
                    us=nonempty[start:start+config['eval_batch_size']]
                    lengths=self.lengths[us]; width=int(lengths.max())
                    seq=torch.as_tensor(self.history[us,:width],device=self.device)
                    self.users[torch.as_tensor(us,device=self.device)]=model.forward(seq,torch.as_tensor(lengths,device=self.device))
            # Common protocol fallback applies to every backbone, including learned MF user embeddings.
            self.users=self.users.clone(); self.users[torch.as_tensor(self.lengths==0,device=self.device)]=0
    @torch.no_grad()
    def events(self,d):
        out=np.empty(len(d),np.float32)
        for start in range(0,len(d),self.config['eval_batch_size']):
            g=d.iloc[start:start+self.config['eval_batch_size']]
            u=torch.as_tensor(g.user_id.to_numpy(copy=True),device=self.device); i=torch.as_tensor(g.item_id.to_numpy(copy=True),device=self.device)
            out[start:start+len(g)]=(self.users[u]*self.items[i]).sum(1).cpu().numpy()
        return out
    @torch.no_grad()
    def top(self,nusers,nitems,k=50):
        top=np.empty((nusers,min(k,nitems)),dtype=np.int32)
        for start in range(1,nusers+1,128):
            end=min(nusers+1,start+128)
            scores=(self.users[start:end]@self.items[1:nitems+1].T).cpu().numpy()
            # Candidate columns are original numeric item_id ascending; stable sort defines ties.
            top[start-1:end-1]=np.argsort(-scores,axis=1,kind='stable')[:,:min(k,nitems)]+1
        return top
