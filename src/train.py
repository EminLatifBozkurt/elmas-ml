"""Diamonds: bir veri kümesi, üç öğrenme görevi. python src/train.py"""
import os
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(name, '2')
import json, time, hashlib, platform, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, mean_absolute_error, mean_squared_error,
    r2_score, silhouette_score)
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results'
FIG = OUT/'figures'
SEED = 42
NUM = ['carat', 'depth', 'table', 'x', 'y', 'z']
CAT = ['color', 'clarity']
FEATURES = NUM + CAT

class QuantileClipper(TransformerMixin, BaseEstimator):
    """Sınırlar yalnız fit edilen eğitim kısmından öğrenilir."""
    def __init__(self, lower=.005, upper=.995):
        self.lower = lower
        self.upper = upper
    def fit(self, X, y=None):
        self.low_ = np.nanquantile(X, self.lower, axis=0)
        self.high_ = np.nanquantile(X, self.upper, axis=0)
        return self
    def transform(self, X):
        return np.clip(np.asarray(X), self.low_, self.high_)

def preprocess():
    return ColumnTransformer([
        ('numeric', Pipeline([('impute', SimpleImputer(strategy='median')),
            ('clip', QuantileClipper()), ('scale', StandardScaler())]), NUM),
        ('category', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
            ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), CAT)])

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG/name, dpi=160, bbox_inches='tight')
    plt.close()

def cls_metrics(y, pred):
    return dict(accuracy=accuracy_score(y,pred),
        precision_macro=precision_score(y,pred,average='macro',zero_division=0),
        recall_macro=recall_score(y,pred,average='macro',zero_division=0),
        f1_macro=f1_score(y,pred,average='macro',zero_division=0))

def reg_metrics(y, pred):
    mse = mean_squared_error(y,pred)
    return dict(mae=mean_absolute_error(y,pred),mse=mse,rmse=np.sqrt(mse),
        r2=r2_score(y,pred),mape_pct=np.mean(np.abs((np.asarray(y)-pred)/np.asarray(y)))*100)

def main():
    start=time.time()
    OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    raw_path=ROOT/'data/diamonds.csv'
    raw=pd.read_csv(raw_path)
    duplicates=int(raw.duplicated().sum())
    df=raw.drop_duplicates().copy()
    invalid=(df[['carat','x','y','z']]<=0).any(axis=1)
    invalid_count=int(invalid.sum())
    df=df.loc[~invalid].copy()
    # Aynı X'e sahip satırlar eğitim ve doğrulamaya dağılmasın.
    groups=pd.util.hash_pandas_object(df[FEATURES], index=False).to_numpy()
    outer=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    tr,te=next(outer.split(df[FEATURES],df.cut,groups))
    Xtr,Xte=df[FEATURES].iloc[tr],df[FEATURES].iloc[te]
    yc_tr,yc_te=df.cut.iloc[tr],df.cut.iloc[te]
    yr_tr,yr_te=df.price.iloc[tr],df.price.iloc[te]
    inner=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED+1)
    folds=list(inner.split(Xtr,yc_tr,groups[tr]))
    assert not set(groups[tr]).intersection(groups[te])
    for a,b in folds:
        assert not set(groups[tr][a]).intersection(groups[tr][b])
    assert len(FEATURES)==8 and not {'cut','price'}.intersection(FEATURES)
    pd.DataFrame({'source_row':df.index,'split':np.where(np.isin(np.arange(len(df)),te),'test','train'),
        'group':groups}).to_csv(OUT/'split_indices.csv',index=False)
    quant=Xtr[NUM].quantile([.005,.995]).T
    quant.columns=['lower_0.5pct','upper_99.5pct']
    quant.to_csv(OUT/'training_clip_limits.csv')
    q1,q3=Xtr[NUM].quantile(.25),Xtr[NUM].quantile(.75)
    iqr=q3-q1
    pd.DataFrame({'train_iqr_outliers':((Xtr[NUM]<q1-1.5*iqr)|(Xtr[NUM]>q3+1.5*iqr)).sum()}).to_csv(OUT/'outlier_counts.csv')
    df[NUM+['price']].describe().to_csv(OUT/'descriptive_statistics.csv')
    counts=pd.DataFrame({'all':df.cut.value_counts(),'train':yc_tr.value_counts(),'test':yc_te.value_counts()})
    counts.to_csv(OUT/'class_distribution.csv')
    quality=dict(raw_rows=len(raw),raw_columns=len(raw.columns),duplicate_rows=duplicates,
        nonpositive_removed=invalid_count,clean_rows=len(df),train_rows=len(tr),test_rows=len(te),
        missing_by_column=raw.isna().sum().to_dict(),features=FEATURES,
        train_test_shared_feature_groups=0,seed=SEED,
        sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest())
    (OUT/'data_quality.json').write_text(json.dumps(quality,indent=2),encoding='utf-8')
    counts['all'].plot.bar(color='#357ca5'); plt.ylabel('Gözlem sayısı'); plt.title('Kesim sınıflarının dağılımı')
    savefig('class_distribution.png')
    print('DATA',quality,flush=True)
    classifiers={
        'Dummy_most_frequent':DummyClassifier(strategy='most_frequent'),
        'RandomForest':RandomForestClassifier(n_estimators=120,min_samples_leaf=2,max_features='sqrt',random_state=SEED,n_jobs=2),
        'ANN_32':MLPClassifier(hidden_layer_sizes=(32,),alpha=.001,learning_rate_init=.001,
            max_iter=160,early_stopping=True,validation_fraction=.15,n_iter_no_change=15,random_state=SEED),
        'ANN_64_32':MLPClassifier(hidden_layer_sizes=(64,32),alpha=.001,learning_rate_init=.001,
            max_iter=160,early_stopping=True,validation_fraction=.15,n_iter_no_change=15,random_state=SEED)}
    class_rows=[]; fitted={}; cv_warnings=[]
    for name,model in classifiers.items():
        print('CLASSIFICATION',name,flush=True)
        pipe=Pipeline([('preprocess',preprocess()),('model',model)])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning)
            cv=cross_validate(pipe,Xtr,yc_tr,cv=folds,scoring='f1_macro',n_jobs=1,error_score='raise')
            pipe.fit(Xtr,yc_tr)
        cv_warnings.extend([name+': '+str(w.message) for w in caught])
        row=dict(model=name,cv_f1_mean=np.mean(cv['test_score']),cv_f1_std=np.std(cv['test_score']))
        for split,xx,yy in [('train',Xtr,yc_tr),('test',Xte,yc_te)]:
            row.update({f'{split}_{k}':v for k,v in cls_metrics(yy,pipe.predict(xx)).items()})
        if name.startswith('ANN'):
            row['epochs']=pipe.named_steps['model'].n_iter_
            plt.plot(pipe.named_steps['model'].loss_curve_,label=name)
        class_rows.append(row); fitted[name]=pipe
        pd.DataFrame(class_rows).to_csv(OUT/'classification_metrics.csv',index=False)
        pd.DataFrame({'fold':range(1,6),'f1_macro':cv['test_score']}).to_csv(OUT/f'cv_{name}.csv',index=False)
        print(row,flush=True)
    plt.legend(); plt.xlabel('Epoch'); plt.ylabel('Eğitim kaybı'); plt.title('ANN eğitim eğrileri')
    savefig('ann_loss.png')
    best=max(class_rows,key=lambda r:r['cv_f1_mean'])['model']
    for name,pipe in fitted.items():
        labels=pipe.classes_
        cm=confusion_matrix(yc_te,pipe.predict(Xte),labels=labels)
        pd.DataFrame(cm,index=labels,columns=labels).to_csv(OUT/f'confusion_{name}.csv')
        ConfusionMatrixDisplay(cm,display_labels=labels).plot(xticks_rotation=25,cmap='Blues',colorbar=False)
        plt.title(name+' - test'); savefig(f'confusion_{name}.png')
    pd.DataFrame({'source_row':df.index[te],'actual':yc_te,
        'prediction':fitted[best].predict(Xte)}).to_csv(OUT/'classification_test_predictions.csv',index=False)
    regressors={'Dummy_mean':DummyRegressor(strategy='mean'),'LinearRegression':LinearRegression(),
        'RandomForestRegressor':RandomForestRegressor(n_estimators=120,min_samples_leaf=2,max_features=1.,random_state=SEED,n_jobs=2)}
    reg_rows=[]; reg_fitted={}
    for name,model in regressors.items():
        print('REGRESSION',name,flush=True)
        pipe=Pipeline([('preprocess',preprocess()),('model',model)])
        cv=cross_validate(pipe,Xtr,yr_tr,cv=folds,scoring='neg_root_mean_squared_error',n_jobs=1,error_score='raise')
        pipe.fit(Xtr,yr_tr)
        row=dict(model=name,cv_rmse_mean=-np.mean(cv['test_score']),cv_rmse_std=np.std(cv['test_score']))
        for split,xx,yy in [('train',Xtr,yr_tr),('test',Xte,yr_te)]:
            row.update({f'{split}_{k}':v for k,v in reg_metrics(yy,pipe.predict(xx)).items()})
        reg_rows.append(row); reg_fitted[name]=pipe
        pd.DataFrame(reg_rows).to_csv(OUT/'regression_metrics.csv',index=False)
        pd.DataFrame({'fold':range(1,6),'rmse':-cv['test_score']}).to_csv(OUT/f'cv_{name}.csv',index=False)
        print(row,flush=True)
    bestreg=min(reg_rows,key=lambda r:r['cv_rmse_mean'])['model']
    pred=reg_fitted[bestreg].predict(Xte)
    pd.DataFrame({'source_row':df.index[te],'actual':yr_te,'prediction':pred}).to_csv(OUT/'regression_test_predictions.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].scatter(yr_te,pred,s=4,alpha=.25); axes[0].plot([0,19000],[0,19000],'r--')
    axes[0].set(xlabel='Gerçek fiyat (USD)',ylabel='Tahmin (USD)',title=bestreg)
    axes[1].scatter(pred,yr_te-pred,s=4,alpha=.25); axes[1].axhline(0,c='r',ls='--')
    axes[1].set(xlabel='Tahmin (USD)',ylabel='Artık (USD)',title='Test artık grafiği')
    savefig('regression_predictions.png')
    print('CLUSTERING',flush=True)
    prep=preprocess(); Z=prep.fit_transform(Xtr); Ztest=prep.transform(Xte)
    rng=np.random.default_rng(SEED); sample=rng.choice(len(Z),min(3000,len(Z)),replace=False)
    cluster_rows=[]; cluster_models={}
    for k in range(2,9):
        km=KMeans(n_clusters=k,n_init=10,random_state=SEED)
        labels=km.fit_predict(Z)
        score=silhouette_score(Z[sample],labels[sample])
        cluster_rows.append(dict(k=k,inertia=km.inertia_,silhouette=score))
        cluster_models[k]=km
        print('K',k,'silhouette',score,flush=True)
    ctable=pd.DataFrame(cluster_rows); ctable.to_csv(OUT/'clustering_scores.csv',index=False)
    k=int(ctable.loc[ctable.silhouette.idxmax(),'k']); km=cluster_models[k]
    profiles=Xtr.copy(); profiles['cluster']=km.labels_
    profile=profiles.groupby('cluster')[NUM].mean()
    profile.insert(0,'count',profiles.groupby('cluster').size())
    for col in CAT:
        profile[col+'_mode']=profiles.groupby('cluster')[col].agg(lambda v:v.mode().iloc[0])
    profile.to_csv(OUT/'cluster_profiles.csv')
    for col in CAT:
        pd.crosstab(profiles.cluster,profiles[col],normalize='index').to_csv(OUT/f'cluster_{col}_proportions.csv')
    pd.DataFrame({'source_row':Xtr.index,'cluster':km.labels_}).to_csv(OUT/'cluster_train_assignments.csv',index=False)
    pd.DataFrame({'source_row':Xte.index,'cluster':km.predict(Ztest)}).to_csv(OUT/'cluster_test_assignments.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(10,4)); axes[0].plot(ctable.k,ctable.inertia,'o-'); axes[0].set(xlabel='k',ylabel='Inertia',title='Dirsek yöntemi')
    axes[1].plot(ctable.k,ctable.silhouette,'o-'); axes[1].set(xlabel='k',ylabel='Silhouette',title='Sabit 3000 eğitim gözlemi')
    savefig('cluster_selection.png')
    coords=PCA(n_components=2,random_state=SEED).fit_transform(Z)
    plt.figure(figsize=(7,5)); plt.scatter(coords[sample,0],coords[sample,1],c=km.labels_[sample],s=5,cmap='viridis',alpha=.5)
    plt.xlabel('Birinci temel bileşen'); plt.ylabel('İkinci temel bileşen'); plt.title(f'K-Means: k={k}, PCA gösterimi')
    savefig('clusters_pca.png')
    summary=dict(selected_classifier=best,selected_regressor=bestreg,selected_k=k,
        silhouette_sample_size=len(sample),runtime_seconds=time.time()-start,
        python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,
        warnings=cv_warnings)
    (OUT/'run_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('FINISHED',summary,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
