"""Streamlit demo for live TED Talk feedback and personalized recommendations.
Run: streamlit run app.py
"""
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import streamlit as st
from module4_collaborative import recommend_for_user, train, EVENT_WEIGHTS
from module4_recommender import recommend_talks

ROOT=Path(__file__).resolve().parent
CAT=ROOT/'models/recommendation_catalog.csv'
REAL=ROOT/'data/interactions/user_interactions.csv'
DEMO=ROOT/'data/interactions/demo_interactions.csv'

st.set_page_config(page_title='TED Talks Recommendation System',page_icon='🎤',layout='wide')
st.title('TED Talks Personalized Recommendation System')
st.caption('Milestone 2 · TF-IDF content recommendations + interaction-based collaborative filtering')
catalog=pd.read_csv(CAT).fillna('')
if 'user_id' not in st.session_state: st.session_state.user_id='user_001'
with st.sidebar:
    st.header('User session')
    user_id=st.text_input('Choose a user ID',value=st.session_state.user_id,help='Use the same ID in future sessions to build a personal interaction history. Do not enter sensitive information.')
    st.session_state.user_id=user_id.strip() or 'user_001'
    st.caption('Events you submit are saved to data/interactions/user_interactions.csv.')

st.subheader('1. Record an interaction')
col1,col2,col3=st.columns([3,1,1])
with col1:
    titles=catalog['name'].astype(str).tolist()
    selected=st.selectbox('TED Talk',titles,index=0)
with col2:
    event=st.selectbox('Interaction', ['view','like','save','dislike'])
with col3:
    st.write(' ')
    if st.button('Save interaction',type='primary',use_container_width=True):
        talk_id=int(catalog.index[catalog['name'].astype(str)==selected][0])
        REAL.parent.mkdir(parents=True,exist_ok=True)
        if not REAL.exists(): pd.DataFrame(columns=['user_id','talk_id','event_type','event_weight','timestamp','source']).to_csv(REAL,index=False)
        row={'user_id':st.session_state.user_id,'talk_id':talk_id,'event_type':event,'event_weight':EVENT_WEIGHTS[event],
             'timestamp':datetime.now(timezone.utc).isoformat(),'source':'live_app'}
        pd.DataFrame([row]).to_csv(REAL,mode='a',header=not REAL.exists() or REAL.stat().st_size==0,index=False)
        st.success(f'Saved {event} feedback for “{selected}”.')

st.subheader('2. Get recommendations')
mode=st.radio('Recommendation method',['Hybrid (content + collaborative)','Content-based (TF-IDF)','Collaborative filtering'],horizontal=True)
top_n=st.slider('Number of recommendations',5,20,10)
if st.button('Generate recommendations'):
    if mode=='Content-based (TF-IDF)':
        try: rec=recommend_talks(selected,top_n=top_n)
        except Exception as e: rec=pd.DataFrame(); st.error(f'Content model unavailable: {e}')
        if not rec.empty:
            show=[c for c in ['name','main_speaker','tags_text','similarity_score','url','description'] if c in rec]
            st.dataframe(rec[show],use_container_width=True,hide_index=True)
    else:
        # Retrain from synthetic bootstrap + live events. User's own observed items excluded.
        try:
            train()
            rec=recommend_for_user(st.session_state.user_id,top_n=top_n,include_demo=False)
        except Exception as e:
            rec=pd.DataFrame(); st.warning(f'Collaborative model is not ready: {e}')
        if rec.empty:
            st.info('Not enough live feedback for this user yet. Save a few views/likes/saves, or choose content-based recommendations. Synthetic demo users are kept separate from live recommendations.')
            if mode.startswith('Hybrid'):
                try:
                    cb=recommend_talks(selected,top_n=top_n)
                    show=[c for c in ['name','main_speaker','tags_text','similarity_score','url','description'] if c in cb]
                    st.markdown('**Content-based fallback**')
                    st.dataframe(cb[show],use_container_width=True,hide_index=True)
                except Exception as e: st.error(str(e))
        else:
            # Hybrid: rank-average CF and content scores, with CF as personalized signal.
            if mode.startswith('Hybrid'):
                try:
                    cb=recommend_talks(selected,top_n=max(top_n*3,30))
                    cb['content_rank']=range(len(cb),0,-1)
                    rec['cf_rank']=range(len(rec),0,-1)
                    merged=rec.merge(cb[['name','content_rank']],on='name',how='outer').fillna(0)
                    merged['hybrid_score']=merged['cf_rank']*0.6+merged['content_rank']*0.4
                    rec=merged.sort_values('hybrid_score',ascending=False).head(top_n)
                except Exception: pass
            show=[c for c in ['name','main_speaker','tags_text','collaborative_score','hybrid_score','url','description'] if c in rec]
            st.dataframe(rec[show],use_container_width=True,hide_index=True)

st.divider()
st.subheader('Interaction data transparency')
real=pd.read_csv(REAL) if REAL.exists() else pd.DataFrame()
demo=pd.read_csv(DEMO) if DEMO.exists() else pd.DataFrame()
a,b,c=st.columns(3)
a.metric('Live events recorded',len(real))
b.metric('Live users',real['user_id'].nunique() if not real.empty else 0)
c.metric('Synthetic demo events (separate)',len(demo))
st.caption('Synthetic demo data is provided only to demonstrate training before live usage. The app’s collaborative recommendations use the live interaction log for the selected user; real evaluation should be performed after collecting sufficient genuine feedback.')
