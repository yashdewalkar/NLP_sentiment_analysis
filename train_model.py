from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss
ROOT = Path(__file__).resolve().parent
LABELS = ['Negative','Neutral','Positive']
def train(path):
    df = pd.read_excel(path).drop_duplicates().copy()
    df['review'] = (df.title.fillna('').astype(str).str.strip()+' '+df.body.fillna('').astype(str).str.strip()).str.strip()
    df = df.loc[df.review.ne('')].reset_index(drop=True)
    y = df.rating.map({1:'Negative',2:'Negative',3:'Neutral',4:'Positive',5:'Positive'})
    if y.isna().any(): raise ValueError('Invalid rating values')
    X_train,X_test,y_train,y_test = train_test_split(df.review,y,test_size=.2,random_state=42)
    base = Pipeline([('tfidf',TfidfVectorizer(max_features=1000,ngram_range=(1,2))),('svc',LinearSVC(random_state=42,max_iter=1000))])
    model = CalibratedClassifierCV(base,method='sigmoid',cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42),ensemble=False)
    model.fit(X_train,y_train)
    p = model.predict_proba(X_test); pred = model.predict(X_test)
    report=classification_report(y_test,pred,labels=LABELS,output_dict=True,zero_division=0)
    metrics={'accuracy':accuracy_score(y_test,pred),'macro_f1':report['macro avg']['f1-score'],'neutral_recall':report['Neutral']['recall'],'log_loss':log_loss(y_test,p,labels=model.classes_),'train_n':len(X_train),'test_n':len(X_test),'report':report,'confusion':confusion_matrix(y_test,pred,labels=LABELS).tolist()}
    (ROOT/'models').mkdir(exist_ok=True); (ROOT/'data').mkdir(exist_ok=True)
    joblib.dump(model,ROOT/'models/calibrated_svc.joblib')
    (ROOT/'data/metrics.json').write_text(json.dumps(metrics,indent=2))
    restored=joblib.load(ROOT/'models/calibrated_svc.joblib')
    assert np.allclose(p,restored.predict_proba(X_test)) and np.allclose(p.sum(axis=1),1)
    print(json.dumps(metrics,indent=2))
if __name__=='__main__':
    import sys
    train(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'P728-Dataset.xlsx')
