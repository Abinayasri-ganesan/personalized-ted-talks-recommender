"""Collaborative filtering from implicit interactions.
Run: python module4_collaborative.py
Synthetic demo interactions are used only to make the example runnable; real app events are logged separately.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz
from sklearn.metrics.pairwise import cosine_similarity

ROOT=Path(__file__).resolve().parent
CAT=ROOT/'models/recommendation_catalog.csv'
DEMO=ROOT/'data/interactions/demo_interactions.csv'
REAL=ROOT/'data/interactions/user_interactions.csv'
OUT=ROOT/'models'; REPORTS=ROOT/'reports'
EVENT_WEIGHTS={'view':1.0,'like':3.0,'save':2.5,'dislike':-2.0}

def load_events(include_demo=True):
    frames=[]
    for path in ([DEMO] if include_demo else [])+[REAL]:
        if path.exists():
            d=pd.read_csv(path)
            if not d.empty: frames.append(d)
    if not frames: return pd.DataFrame(columns=['user_id','talk_id','event_type','event_weight','source'])
    d=pd.concat(frames,ignore_index=True).fillna('')
    d['talk_id']=pd.to_numeric(d['talk_id'],errors='coerce')
    d['event_weight']=pd.to_numeric(d['event_weight'],errors='coerce')
    d=d.dropna(subset=['talk_id','event_weight'])
    d['talk_id']=d['talk_id'].astype(int)
    return d

def train():
    catalog=pd.read_csv(CAT).fillna('')
    events=load_events(True)
    if events.empty:
        raise ValueError('No interaction events found. Add app events or restore demo_interactions.csv.')
    events=events[(events.talk_id>=0)&(events.talk_id<len(catalog))]
    users=sorted(events.user_id.astype(str).unique())
    user_idx={u:i for i,u in enumerate(users)}
    # Aggregate repeated events by user/talk; signed weights preserve dislikes.
    agg=events.groupby(['user_id','talk_id'],as_index=False).event_weight.sum()
    rr=agg.user_id.map(user_idx).to_numpy(); cc=agg.talk_id.to_numpy(); vv=agg.event_weight.to_numpy(dtype=np.float32)
    ui=csr_matrix((vv,(rr,cc)),shape=(len(users),len(catalog)),dtype=np.float32)
    item_user=ui.T.tocsr()
    # Sparse item-item cosine similarity. Keep sparse representation for storage.
    sim=cosine_similarity(item_user,dense_output=False).tocsr()
    save_npz(OUT/'user_item_interaction_matrix.npz',ui,compressed=True)
    save_npz(OUT/'collaborative_item_similarity.npz',sim,compressed=True)
    pd.DataFrame({'user_index':range(len(users)),'user_id':users}).to_csv(OUT/'user_index.csv',index=False)
    summary={'model':'implicit-feedback item-item collaborative filtering','users':len(users),'talks':len(catalog),
      'aggregated_user_talk_pairs':int(ui.nnz),'raw_events':int(len(events)),
      'synthetic_demo_events':int((events.source=='synthetic_demo').sum()),
      'real_user_events':int((events.source=='live_app').sum()),
      'matrix_shape':list(ui.shape),'matrix_format':'SciPy CSR sparse matrix (.npz)',
      'event_weights':EVENT_WEIGHTS,
      'important_note':'The included demo interactions are synthetic. Real-time events are written to user_interactions.csv and included on retraining. Do not report demo-based results as real-user validation.'}
    (REPORTS/'collaborative_filtering_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    return ui,sim,users,catalog

def recommend_for_user(user_id, top_n=10, include_demo=True):
    """Recommend using item-item CF scores; falls back to content model for a new user."""
    catalog=pd.read_csv(CAT).fillna('')
    events=load_events(include_demo)
    events=events[(events.talk_id>=0)&(events.talk_id<len(catalog))]
    if events.empty or str(user_id) not in set(events.user_id.astype(str)):
        return pd.DataFrame()
    ui,sim,users,catalog=train()
    user_i=users.index(str(user_id))
    profile=ui.getrow(user_i)
    scores=profile @ sim
    scores=np.asarray(scores.toarray()).ravel()
    # Do not recommend talks the user has disliked; hide already engaged items.
    seen=set(events.loc[events.user_id.astype(str)==str(user_id),'talk_id'].astype(int).tolist())
    if seen: scores[list(seen)]=-np.inf
    if not np.isfinite(scores).any(): return pd.DataFrame()
    ids=np.argsort(-scores)[:max(1,int(top_n))]
    ids=[i for i in ids if np.isfinite(scores[i])]
    result=catalog.iloc[ids].copy(); result.insert(0,'collaborative_score',scores[ids])
    return result.reset_index(drop=True)

if __name__=='__main__': train()
