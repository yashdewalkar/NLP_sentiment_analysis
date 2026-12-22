from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
ROOT=Path(__file__).resolve().parent
LABELS=['Negative','Neutral','Positive']
COLORS={'Negative':'#dc5d66','Neutral':'#8291a7','Positive':'#169873'}
st.set_page_config(page_title='Sentiment Intelligence | P728',page_icon='📊',layout='wide')
st.markdown('''<style>
.block-container {max-width:1250px;padding-top:2.2rem;padding-bottom:3rem}
[data-testid="stMetric"] {border:1px solid rgba(128,145,165,.30);border-radius:14px;padding:16px;background:rgba(128,145,165,.05)}
.hero {border:1px solid rgba(128,145,165,.25);border-radius:18px;padding:24px 28px;background:linear-gradient(110deg,rgba(22,152,115,.16),rgba(65,113,177,.06));margin-bottom:20px}
.hero h2{margin:0;padding:0;font-size:1.85rem}.hero p{margin:.5rem 0 0;opacity:.8}
</style>''',unsafe_allow_html=True)
@st.cache_resource
def load_model(): return joblib.load(ROOT/'models/calibrated_svc.joblib')
@st.cache_data
def load_data():
    return pd.read_csv(ROOT/'data/eda_features.csv'),pd.read_csv(ROOT/'data/ngrams.csv'),json.loads((ROOT/'data/metrics.json').read_text())
try: model=load_model(); df,ngrams,m=load_data()
except Exception as e: st.error(f'Could not load application assets: {e}'); st.stop()
def hero(title,subtitle): st.markdown(f'<div class="hero"><h2>{title}</h2><p>{subtitle}</p></div>',unsafe_allow_html=True)
def chart(fig):
    fig.update_layout(margin=dict(l=20,r=20,t=35,b=20),legend_title_text='',height=355)
    st.plotly_chart(fig,use_container_width=True)
def counts_chart():
    x=pd.DataFrame({'Method':['Ratings']*3+['TextBlob']*3+['VADER']*3,'Sentiment':LABELS*3,'Reviews':[512,199,729,381,38,1021,487,44,909]})
    chart(px.bar(x,x='Method',y='Reviews',color='Sentiment',barmode='group',color_discrete_map=COLORS,category_orders={'Sentiment':LABELS},text='Reviews'))
def heatmap(values,labels=LABELS,x='Predicted',y='Reference'):
    fig=go.Figure(go.Heatmap(z=values,x=labels,y=labels,colorscale='Teal',text=np.round(values,2),texttemplate='%{text}'))
    fig.update_layout(xaxis_title=x,yaxis_title=y,yaxis_autorange='reversed');chart(fig)
def known_features(texts):
    # ensemble=False stores one full-training fitted base pipeline.
    vectorizer=model.calibrated_classifiers_[0].estimator.named_steps['tfidf']
    return np.asarray(vectorizer.transform(texts).getnnz(axis=1))>0
st.sidebar.title('Sentiment Intelligence')
st.sidebar.caption('P728 / NLP analytics workspace')
page=st.sidebar.radio('Navigate',['Overview','Live prediction','EDA dashboard','Text analysis','Model performance','Batch prediction','About project'])
st.sidebar.divider();st.sidebar.caption('Model: calibrated Linear SVC\n\nEnglish product reviews only')
if page=='Overview':
    hero('Customer Sentiment Intelligence','Explore customer feedback, understand sentiment patterns and predict new reviews.')
    a,b,c,d=st.columns(4);a.metric('Reviews',f'{len(df):,}');b.metric('Positive (ratings)',f'{(df.sentiment=="Positive").mean():.1%}');c.metric('Median review length',f'{df.words.median():.0f} words');d.metric('Calibrated accuracy',f'{m["accuracy"]:.2%}')
    st.subheader('Sentiment landscape');counts_chart()
    st.info('Ratings are reference labels, not independently verified text sentiment. TextBlob and VADER both tend to classify more reviews as positive than ratings do.')
    st.write('Use the sidebar to analyze an individual review, explore the EDA or evaluate model performance.')
elif page=='Live prediction':
    hero('Live sentiment analyzer','Enter a product review to see its predicted sentiment and estimated class probabilities.')
    samples={'Custom review':('', ''),'Positive example':('Great phone','Excellent battery life and good performance. I am very happy with this purchase.'),'Neutral example':('Average phone','The phone is okay. Some features are good but the camera could be better.'),'Negative example':('Disappointed','Poor battery and terrible performance. I regret buying this product.')}
    sample=st.selectbox('Try an example',list(samples));t,b=samples[sample]
    with st.form('predict'):
        title=st.text_input('Review title (optional)',value=t,key='title_'+sample)
        body=st.text_area('Review text',value=b,height=180,key='body_'+sample)
        submitted=st.form_submit_button('Analyze sentiment',type='primary',use_container_width=True)
    if submitted:
        review=(title.strip()+' '+body.strip()).strip()
        if not review: st.warning('Enter a review first.')
        elif not known_features([review])[0]: st.warning('No recognized vocabulary features. Try a more descriptive English product review.')
        else:
            probs=model.predict_proba([review])[0];p=dict(zip(model.classes_,probs));label=max(p,key=p.get)
            a,b=st.columns(2);a.metric('Predicted sentiment',label);b.metric('Estimated probability',f'{p[label]:.1%}')
            fig=go.Figure(go.Bar(x=[p[x]*100 for x in LABELS],y=LABELS,orientation='h',marker_color=[COLORS[x] for x in LABELS],text=[f'{p[x]:.1%}' for x in LABELS],textposition='auto'));fig.update_xaxes(range=[0,100],title='Estimated probability (%)');chart(fig)
            if p[label]<.60: st.warning('Low probability / ambiguous review. Consider manual review.')
            st.caption('Sigmoid-calibrated probabilities estimate rating-derived sentiment classes, not guaranteed correctness. Rounded values may not sum to exactly 100%. The 60% warning is a display heuristic, not a validated threshold.')
            st.download_button('Download prediction',pd.DataFrame([{'sentiment':label,**{f'{x.lower()}_probability':p[x] for x in LABELS}}]).to_csv(index=False),'prediction.csv','text/csv')
elif page=='EDA dashboard':
    hero('Exploratory data analysis','Understand rating patterns, score distributions, and agreement between sentiment methods.')
    st.subheader('Full-dataset comparison');counts_chart()
    a,b,c=st.columns(3);a.metric('TextBlob vs ratings','70.42%');b.metric('VADER vs ratings','71.81%');c.metric('Any disagreement','35.76%')
    st.subheader('Explore reviews');ratings=st.multiselect('Filter by star rating',[1,2,3,4,5],default=[1,2,3,4,5]);d=df[df.rating.isin(ratings)]
    if d.empty: st.info('Select at least one rating to explore the data.')
    else:
        st.caption(f'{len(d):,} reviews in selection')
        a,b=st.columns(2)
        with a: chart(px.bar(d.rating.value_counts().sort_index().rename_axis('Stars').reset_index(name='Reviews'),x='Stars',y='Reviews',text='Reviews'))
        with b: chart(px.pie(d,names='sentiment',hole=.55,color='sentiment',color_discrete_map=COLORS))
        field=st.selectbox('Distribution metric',['words','chars','polarity','subjectivity'],format_func=lambda x:{'words':'Review word count','chars':'Character count','polarity':'TextBlob polarity','subjectivity':'TextBlob subjectivity'}[x]);a,b=st.columns(2)
        with a: chart(px.histogram(d,x=field,color='sentiment',color_discrete_map=COLORS,nbins=35))
        with b: chart(px.box(d,x='rating',y=field,color='sentiment',color_discrete_map=COLORS))
        cols=['rating','words','chars','polarity','subjectivity']; st.subheader('Filtered Spearman correlation');heatmap(d[cols].corr(method='spearman').values,cols,'Feature','Feature')
        st.download_button('Download filtered EDA features',d.to_csv(index=False),'eda_features.csv','text/csv')
    st.subheader('Original notebook: VADER and agreement analysis');st.caption('These saved notebook plots include VADER scores and the full dataset; they are not affected by the filters above.')
    choice=st.selectbox('View original chart',list({'VADER compound distribution':'vader_hist','VADER by rating':'vader_box','TextBlob vs VADER scatter':'vader_scatter','Full Spearman correlation':'correlation','Ratings vs TextBlob':'rating_textblob','Ratings vs VADER':'rating_vader','TextBlob vs VADER':'textblob_vader'}));mapping={'VADER compound distribution':'vader_hist','VADER by rating':'vader_box','TextBlob vs VADER scatter':'vader_scatter','Full Spearman correlation':'correlation','Ratings vs TextBlob':'rating_textblob','Ratings vs VADER':'rating_vader','TextBlob vs VADER':'textblob_vader'};st.image(str(ROOT/'charts'/f'{mapping[choice]}.png'))
elif page=='Text analysis':
    hero('Voice of the customer','Discover frequently occurring words and phrases by rating-derived sentiment.')
    a,b,c=st.columns(3);label=a.selectbox('Sentiment',LABELS,index=2);n=b.selectbox('N-gram',[1,2,3],format_func=lambda x:{1:'Unigram',2:'Bigram',3:'Trigram'}[x]);limit=c.slider('Top phrases',5,20,12)
    d=ngrams[(ngrams.sentiment==label)&(ngrams.n==n)].nlargest(limit,'count').sort_values('count')
    chart(px.bar(d,x='count',y='term',orientation='h',color_discrete_sequence=[COLORS[label]],text='count'))
    st.subheader(f'{label} review word cloud');st.image(str(ROOT/'charts'/f'{label.lower()}_cloud.png'))
    st.caption('Negation words are preserved; frequencies do not imply that a phrase always expresses the selected sentiment.')
elif page=='Model performance':
    hero('Model evaluation','Compare the original models with the probability-enabled Linear SVC.')
    a,b,c,d=st.columns(4);a.metric('Accuracy',f'{m["accuracy"]:.2%}');b.metric('Macro F1',f'{m["macro_f1"]:.3f}');c.metric('Neutral recall',f'{m["neutral_recall"]:.1%}');d.metric('Log loss',f'{m["log_loss"]:.3f}')
    baseline=pd.DataFrame([('Logistic Regression',229/288,.614),('Naive Bayes',226/288,.569),('Decision Tree',183/288,.499),('Random Forest',225/288,.577),('Linear SVC (original)',234/288,.714),('Linear SVC (calibrated)',m['accuracy'],m['macro_f1'])],columns=['Model','Accuracy','Macro F1']);metric=st.radio('Comparison metric',['Accuracy','Macro F1'],horizontal=True);d=baseline.sort_values(metric);chart(px.bar(d,x=metric,y='Model',orientation='h',color='Model',text_auto='.3f'));st.dataframe(baseline.style.format({'Accuracy':'{:.2%}','Macro F1':'{:.3f}'}),hide_index=True,use_container_width=True)
    a,b=st.columns(2)
    with a: st.subheader('Calibrated confusion matrix');heatmap(m['confusion'])
    with b:
        st.subheader('Class-wise metrics');st.dataframe(pd.DataFrame({k:m['report'][k] for k in LABELS}).T.round(3),use_container_width=True)
    st.warning('Calibration enables probabilities but reduced accuracy and neutral recall on the existing 288-review test split. The test set was previously used for model selection; metrics are not a new independent evaluation.')
elif page=='Batch prediction':
    hero('Batch review analysis','Upload a CSV, classify multiple reviews and download the results.')
    st.download_button('Download CSV template','title,body\nGreat product,Very happy with the quality.\nAverage,The product is okay.\n','review_template.csv','text/csv')
    upload=st.file_uploader('CSV file with review or title/body columns',type=['csv'])
    if upload is not None:
        try:
            raw=pd.read_csv(upload);st.dataframe(raw.head(),use_container_width=True)
            if len(raw)>10000: st.error('Maximum 10,000 rows per upload.')
            elif st.button('Analyze all reviews',type='primary'):
                if 'review' in raw: texts=raw.review.fillna('').astype(str).str.strip()
                elif 'body' in raw: texts=(raw.get('title',pd.Series('',index=raw.index)).fillna('').astype(str)+' '+raw.body.fillna('').astype(str)).str.strip()
                else: raise ValueError('CSV requires a review or body column.')
                valid=texts.ne('') & known_features(texts.tolist());out=raw.copy();out['predicted_sentiment']='Unscored';out['estimated_probability']=np.nan
                for label in LABELS: out[label.lower()+'_probability']=np.nan
                if valid.any():
                    p=model.predict_proba(texts[valid].tolist());out.loc[valid,'predicted_sentiment']=model.classes_[p.argmax(axis=1)];out.loc[valid,'estimated_probability']=p.max(axis=1)
                    for i,label in enumerate(model.classes_): out.loc[valid,label.lower()+'_probability']=p[:,i]
                st.metric('Scored reviews',f'{valid.sum():,} / {len(raw):,}');st.dataframe(out,use_container_width=True);chart(px.bar(out.predicted_sentiment.value_counts().rename_axis('Sentiment').reset_index(name='Count'),x='Sentiment',y='Count',color='Sentiment',color_discrete_map=COLORS));st.download_button('Download predictions CSV',out.to_csv(index=False),'sentiment_predictions.csv','text/csv');st.caption('Probabilities in CSV are fractions from 0 to 1. Blank or unrecognized reviews are left unscored.')
        except Exception as e: st.error(f'Unable to process CSV: {e}')
else:
    hero('About the project','P728 · NLP sentiment analysis for e-commerce customer reviews')
    st.markdown('**Workflow:** dataset inspection → TextBlob and VADER → EDA → TF-IDF → Linear SVC → sigmoid calibration → Streamlit.\n\n**Data:** 1,440 English product reviews; 1–2 stars mapped to Negative, 3 to Neutral, 4–5 to Positive.\n\n**Model:** 1,000 TF-IDF features; unigrams and bigrams; original 80/20 split; five stratified calibration folds within the training set.\n\n**Limitations:** Small dataset, rating-derived labels, weak neutral recall, possible domain shift and sarcasm. Probabilities are estimates and calibration does not guarantee correctness.\n\n**EDA provenance:** Interactive TextBlob features and phrase counts were recomputed from the dataset; VADER-specific graphics and agreement counts come from saved notebook outputs. No raw review text is packaged.')
