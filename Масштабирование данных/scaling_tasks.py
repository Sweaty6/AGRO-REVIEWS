"""Практическая работа «Масштабирование данных», 11 заданий + вводные примеры.
Запуск: python scaling_tasks.py. Данные и графики сохраняются в results/.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,MinMaxScaler,RobustScaler,Normalizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
OUT=Path(__file__).parent/'results';OUT.mkdir(exist_ok=True)

def save_fig(fig,name):fig.savefig(OUT/name,dpi=140,bbox_inches='tight');plt.close(fig)
def stats_frame(z):
    x=pd.DataFrame(z)
    return pd.DataFrame({'mean':x.mean(),'std_ddof0':x.std(ddof=0),'median':x.median(), 'q25':x.quantile(.25),'q75':x.quantile(.75),'IQR':x.quantile(.75)-x.quantile(.25),'min':x.min(),'max':x.max()})
def norm_rows(x):
    return np.linalg.norm(x,axis=1)
class MyStandardScaler:
    def __init__(self):self.mean_=None;self.scale_=None
    def fit(self,X):
        x=np.asarray(X,float)
        if x.ndim!=2 or x.shape[0]==0 or not np.all(np.isfinite(x)):raise ValueError('Нужна двумерная конечная матрица')
        self.mean_=x.mean(axis=0);s=x.std(axis=0,ddof=0);self.scale_=np.where(s==0,1.,s);return self
    def transform(self,X):
        if self.mean_ is None:raise RuntimeError('Вызовите fit')
        z=np.asarray(X,dtype=float)
        if z.ndim!=2 or z.shape[1]!=len(self.mean_):raise ValueError('Неверная размерность')
        return (z-self.mean_)/self.scale_
    def fit_transform(self,X):return self.fit(X).transform(X)
    def inverse_transform(self,Z):
        if self.mean_ is None:raise RuntimeError('Вызовите fit')
        return np.asarray(Z,dtype=float)*self.scale_+self.mean_

def data_main():
    rng=np.random.default_rng(42);n=1000
    height=rng.uniform(15.,100.,n);leaf_area=rng.uniform(50.,2000.,n);moisture=rng.uniform(10.,40.,n)
    X=pd.DataFrame({'height_cm':height,'leaf_area_cm2':leaf_area,'moisture_percent':moisture,
          'temperature_c':rng.normal(22,4,n),'illumination_lux':rng.lognormal(9,.5,n),
          'soil_ph':rng.uniform(5,8,n),'nitrogen_mg_kg':rng.lognormal(3.5,.4,n),
          'stem_diameter_mm':1.5+.08*height+rng.normal(0,.8,n),
          'dry_mass_g':2+.015*leaf_area+rng.normal(0,1.5,n),
          'measurement_noise':rng.normal(0,1,n)})
    y=pd.Series(5+.4*height+.02*leaf_area-.7*moisture+rng.normal(0,3,n),name='target')
    return X,y

def run():
    res={}
    res['intro']={'example1_before':{'A':1,'B':2,'nearest':'A'},'example1_after':{'A':10,'B':2,'nearest':'B'},
      'example2':{'train':[0,.5,1],'new40':1.5},'example3':{'train':[-1,1],'new25':2},'example4':{'normalized':[.6,.8]},'bouquets_L1':[[1/3,2/3]]*2}
    plants=pd.DataFrame({'height_cm':[18.,22.,25.,29.,31.,35.,40.,44.,47.,50.],
       'leaf_area_cm2':[100.,150.,130.,180.,200.,170.,260.,230.,280.,300.]},index=list('ABCDEFGHIJ'))
    query=pd.DataFrame({'height_cm':[30.], 'leaf_area_cm2':[145.]},index=['C_query'])
    ds=stats_frame(plants);ds.to_csv(OUT/'01_plants_stats.csv',encoding='utf-8-sig')
    res['small_stats']=ds.to_dict('index')
    params={}
    for name,s in [('StandardScaler',StandardScaler()),('MinMaxScaler',MinMaxScaler()),('RobustScaler',RobustScaler())]:
        s.fit(plants[['height_cm']]);pa=s.transform(plants.loc[['A'],['height_cm']])[0,0];pq=s.transform(query[['height_cm']])[0,0]
        center=float(s.mean_[0]) if name=='StandardScaler' else float(s.data_min_[0]) if name=='MinMaxScaler' else float(s.center_[0])
        scale=float(s.scale_[0]) if name!='MinMaxScaler' else float(s.data_max_[0]-s.data_min_[0])
        manual_a=(18-center)/scale;manual_q=(30-center)/scale
        assert np.isclose(pa,manual_a) and np.isclose(pq,manual_q)
        params[name]={'center':center,'scale':scale,'A':pa,'query':pq}
    res['manual_scalers']=params
    def nn(df,q):
        return pd.Series(np.linalg.norm(df.to_numpy()-q.to_numpy(),axis=1),index=df.index).sort_values()
    original=nn(plants,query)
    nearest={'unscaled':str(original.index[0])};original.to_csv(OUT/'02_distance_unscaled.csv',header=['distance'],encoding='utf-8-sig')
    fig,axes=plt.subplots(2,2,figsize=(10,9));axes=axes.ravel()
    def draw(ax,A,q,title):
        ax.scatter(A[:,0],A[:,1]);ax.scatter(q[0],q[1],marker='x',s=80)
        for n,coord in zip(plants.index,A):ax.annotate(n,coord,xytext=(3,4),textcoords='offset points',fontsize=8)
        ax.set_title(title);ax.grid(alpha=.4)
    draw(axes[0],plants.to_numpy(),query.iloc[0].to_numpy(),'Исходные данные')
    for ax,(name,scaler) in zip(axes[1:],[('StandardScaler',StandardScaler()),('MinMaxScaler',MinMaxScaler()),('RobustScaler',RobustScaler())]):
        z=scaler.fit_transform(plants);q=scaler.transform(query)
        dist=pd.Series(np.linalg.norm(z-q,axis=1),index=plants.index).sort_values();nearest[name]=str(dist.index[0]);dist.to_csv(OUT/f'02_distance_{name}.csv',header=['distance'],encoding='utf-8-sig');draw(ax,z,q[0],name)
    fig.tight_layout();save_fig(fig,'02_neighbors.png')
    plants_mm=plants.copy();q_mm=query.copy();plants_mm['height_cm']*=10;q_mm['height_cm']*=10
    nearest['mm_unscaled']=str(nn(plants_mm,q_mm).index[0]);res['neighbors']=nearest
    assert nearest['unscaled']=='B' and nearest['mm_unscaled']=='D'
    invariance={}
    for name,ctor in [('standard',StandardScaler),('minmax',MinMaxScaler),('robust',RobustScaler)]:
        Z=ctor().fit_transform(plants);Zmm=ctor().fit_transform(plants_mm)
        invariance[name]=float(np.max(np.abs(Z-Zmm)))
        assert np.allclose(Z,Zmm)
    res['scale_units_invariance']=invariance
    extreme=pd.DataFrame({'height_cm':[45.],'leaf_area_cm2':[3000.]},index=['K']);pe=pd.concat([plants,extreme])
    effects={};fig,axs=plt.subplots(1,3,figsize=(12,4))
    for ax,(name,ctor) in zip(axs,[('StandardScaler',StandardScaler),('MinMaxScaler',MinMaxScaler),('RobustScaler',RobustScaler)]):
        z1=ctor().fit(plants).transform(plants);z2=ctor().fit(pe).transform(plants)
        effects[name]={'spread_clean_leaf':float(np.std(z1[:,1])),'spread_with_extreme_leaf':float(np.std(z2[:,1])),'max_shift':float(np.max(np.abs(z1-z2)))}
        ax.scatter(z1[:,0],z1[:,1],label='без K');ax.scatter(z2[:,0],z2[:,1],label='с K');ax.set_title(name);ax.legend(fontsize=8);ax.grid(alpha=.3)
    save_fig(fig,'03_extreme.png');res['extreme']=effects
    v=np.array([[3.,4.],[6.,8.],[4.,3.],[0.,0.]])
    n2=Normalizer(norm='l2').fit_transform(v);n1=Normalizer(norm='l1').fit_transform(v);nmax=Normalizer(norm='max').fit_transform(v);zs=StandardScaler().fit_transform(v)
    assert np.allclose(n2[:2],[.6,.8]) and np.allclose(n2[-1],[0,0]) and np.allclose(n1[:2].sum(axis=1),1)
    assert np.allclose(np.linalg.norm(n2[:3],axis=1),1)
    assert np.allclose(nmax[:3].max(axis=1),1)
    v_mm=v.copy();v_mm[:,0]*=10
    res['row_norm']={'l2':n2.tolist(),'l1':n1.tolist(),'max':nmax.tolist(),'standard_scaled':zs.tolist(),'first_column_times10_l2':Normalizer().fit_transform(v_mm).tolist()}
    fig,axs=plt.subplots(1,2,figsize=(10,5))
    for a,xvec,title in [(axs[0],v,'Исходные векторы'),(axs[1],n2,'L2-нормирование')]:
        for xy in xvec[:3]:a.arrow(0,0,*xy,head_width=.1,length_includes_head=True)
        a.grid();a.set_aspect('equal');a.set_title(title);a.set(xlabel='x1',ylabel='x2')
    axs[1].plot(np.cos(np.linspace(0,2*np.pi,300)),np.sin(np.linspace(0,2*np.pi,300)),ls='--')
    save_fig(fig,'04_row_norms.png')
    profiles=np.array([[1.,2.,3.],[10.,20.,30.],[3.,2.,1.]])
    up=Normalizer().fit_transform(profiles);D=np.linalg.norm(profiles[:,None]-profiles[None],axis=2);Du=np.linalg.norm(up[:,None]-up[None],axis=2)
    cosine=up@up.T;assert np.allclose(Du**2,2-2*cosine,atol=1e-12)
    res['profiles']={'normed':up.tolist(),'euclidean_before':D.tolist(),'euclidean_after':Du.tolist(),'cosine_similarity':cosine.tolist(),'max_identity_error':float(np.max(np.abs(Du**2-(2-2*cosine))))}
    train=np.array([[10.],[20.],[30.]]);new=np.array([[40.],[100.]])
    correct=MinMaxScaler().fit(train);wrong=MinMaxScaler().fit(new);leaky=MinMaxScaler().fit(np.vstack([train,new]))
    res['leakage']={'proper_new':correct.transform(new).ravel().tolist(),'refit_new':wrong.transform(new).ravel().tolist(),'leaky_train':leaky.transform(train).ravel().tolist()}
    assert np.allclose(correct.transform(new).ravel(),[1.5,4.5])
    X,y=data_main();Xtrain,Xtest,ytrain,ytest=train_test_split(X,y,test_size=.3,random_state=42)
    assert Xtrain.shape==(700,10) and Xtest.shape==(300,10) and not X.isna().any().any()
    res['main_dataset']={'train':list(Xtrain.shape),'test':list(Xtest.shape),'missing':int(X.isna().sum().sum()),'types':{c:str(d) for c,d in X.dtypes.items()}}
    stats_frame(Xtrain).to_csv(OUT/'06_main_train_stats.csv',encoding='utf-8-sig')
    scale_results={};fig,axes=plt.subplots(3,4,figsize=(15,9))
    features=['height_cm','illumination_lux','nitrogen_mg_kg']
    for j,(name,ctor) in enumerate([('raw',None),('standard',StandardScaler),('minmax',MinMaxScaler),('robust',RobustScaler)]):
        z=Xtrain if ctor is None else pd.DataFrame(ctor().fit_transform(Xtrain),columns=Xtrain.columns,index=Xtrain.index)
        stats_frame(z).to_csv(OUT/f'06_stats_{name}.csv',encoding='utf-8-sig');scale_results[name]={'mean_height':float(z.height_cm.mean()),'std_height':float(z.height_cm.std(ddof=0))}
        for i,feature in enumerate(features):axes[i,j].hist(z[feature],bins=30);axes[i,j].set_title(name+': '+feature,fontsize=9)
    fig.tight_layout();save_fig(fig,'06_histograms.png')
    s=StandardScaler().fit(Xtrain);rest_error=float(np.max(np.abs(Xtrain.to_numpy()-s.inverse_transform(s.transform(Xtrain)))))
    assert rest_error<1e-9;res['train_scaling']={'stats':scale_results,'max_inverse_error':rest_error}
    ctors=[('Без масштабирования','passthrough'),('StandardScaler',StandardScaler()),('MinMaxScaler',MinMaxScaler()),('RobustScaler',RobustScaler())]
    predictions={};models={};rows=[]
    for label,scaler in ctors:
        pipe=Pipeline([('scale',scaler),('model',LinearRegression())]).fit(Xtrain,ytrain);models[label]=pipe
        for subset,xs,ys in [('train',Xtrain,ytrain),('test',Xtest,ytest)]:
            pred=pipe.predict(xs);predictions[(label,subset)]=pred
            rows.append({'method':label,'split':subset,'MAE':float(mean_absolute_error(ys,pred)), 'RMSE':float(np.sqrt(mean_squared_error(ys,pred))), 'R2':float(r2_score(ys,pred))})
    quality=pd.DataFrame(rows);quality.to_csv(OUT/'07_regression_quality.csv',index=False,encoding='utf-8-sig')
    baseline=models['Без масштабирования'];rest_comp={}
    for label,_ in ctors[1:]:
        pp=models[label]
        rest_comp[label]={'max_pred_diff_train':float(np.max(np.abs(predictions[(label,'train')]-predictions[('Без масштабирования','train')]))),
           'max_pred_diff_test':float(np.max(np.abs(predictions[(label,'test')]-predictions[('Без масштабирования','test')])))}
        assert rest_comp[label]['max_pred_diff_test']<1e-7
    res['ols']={'quality':rows,'differences':rest_comp}
    fig,axes=plt.subplots(2,2,figsize=(11,9))
    for ax,(name,_) in zip(axes.ravel(),ctors):
        p=predictions[(name,'test')];ax.scatter(p,ytest.to_numpy()-p,alpha=.35,s=15);ax.axhline(0,ls='--');ax.set(xlabel='Предсказание',ylabel='Остаток',title=name,xlim=(20,100),ylim=(-15,15))
    # dynamic limits same for all, but not artificially clipped
    allp=np.concatenate([predictions[(name,'test')] for name,_ in ctors]);alle=np.concatenate([ytest.to_numpy()-predictions[(name,'test')] for name,_ in ctors]);
    for ax in axes.ravel():ax.set_xlim(allp.min()-3,allp.max()+3);ax.set_ylim(alle.min()-3,alle.max()+3)
    save_fig(fig,'07_residuals.png')
    mine=MyStandardScaler();scaled=mine.fit_transform(Xtrain);official=StandardScaler().fit(Xtrain)
    assert np.allclose(scaled,official.transform(Xtrain)) and np.allclose(mine.inverse_transform(scaled),Xtrain)
    try:MyStandardScaler().transform(Xtest);raise AssertionError('Ожидалась ошибка')
    except RuntimeError:pass
    const=np.array([[5.,1.],[5.,3.]]);assert MyStandardScaler().fit(const).scale_[0]==1
    res['custom_scaler']={'max_dif':float(np.max(np.abs(scaled-official.transform(Xtrain)))),'constant_feature_scale':1}
    model_sc=models['StandardScaler'].named_steps['model'];sc=models['StandardScaler'].named_steps['scale']
    w=model_sc.coef_/sc.scale_;intercept=model_sc.intercept_-np.sum(model_sc.coef_*sc.mean_/sc.scale_)
    independent=Xtest.to_numpy()@w+intercept
    err=float(np.max(np.abs(independent-models['StandardScaler'].predict(Xtest))))
    assert err<1e-8 and np.allclose(w,baseline.named_steps['model'].coef_,atol=1e-8)
    res['coefficients_original']={'intercept':float(intercept),'coefficients':dict(zip(X.columns,w.tolist())),'max_pred_dif':err}
    corrupted=Xtrain.copy();rng=np.random.default_rng(42);affected=rng.choice(corrupted.index,size=round(.02*len(corrupted)),replace=False)
    corrupted.loc[affected,'leaf_area_cm2']*=10
    extra={}
    for name,ctor in [('standard',StandardScaler),('minmax',MinMaxScaler),('robust',RobustScaler)]:
        clean=ctor().fit(Xtrain);bad=ctor().fit(corrupted)
        clean_t=clean.transform(Xtrain);bad_t=bad.transform(Xtrain)
        extra[name]={'leaf_std_clean':float(np.std(clean_t[:,1])),'leaf_std_corrupted':float(np.std(bad_t[:,1])), 'max_abs_shift':float(np.max(np.abs(clean_t-bad_t)))}
    res['outliers_main']={'count':len(affected),'scalers':extra}
    rng=np.random.default_rng(42);Xgd=rng.normal(size=(400,2))*np.array([1.,100.]);ygd=3+2*Xgd[:,0]+.03*Xgd[:,1]+rng.normal(0,.5,400)
    Xtr,Xte,ytr,yte=train_test_split(Xgd,ygd,test_size=.3,random_state=42);sg=StandardScaler().fit(Xtr)
    Araw=Xtr-sg.mean_;Ascaled=sg.transform(Xtr);ybar=ytr.mean();yc=ytr-ybar
    def gd(A,target,steps):
        H=A.T@A/len(target);eigs=np.linalg.eigvalsh(H);eta=.9/eigs[-1];w=np.zeros(A.shape[1]);history=[]
        for k in range(steps+1):
            err=A@w-target;history.append(float(np.mean(err**2)))
            if k<steps:w-=eta*(A.T@err/len(target))
        return w,np.asarray(history),eta,float(eigs[-1]/eigs[0])
    ols=LinearRegression().fit(Xtr,ytr);gdres={}
    fig,ax=plt.subplots(figsize=(8,5))
    for steps in [100,1000,10000]:
        gdres[str(steps)]={}
        for label,A in [('raw',Araw),('scaled',Ascaled)]:
            w,loss,eta,condition=gd(A,yc,steps)
            p=ybar+(Xte-sg.mean_)@w if label=='raw' else ybar+sg.transform(Xte)@w
            gdres[str(steps)][label]={'RMSE':float(np.sqrt(mean_squared_error(yte,p))), 'max_diff_ols':float(np.max(np.abs(p-ols.predict(Xte)))), 'step':float(eta),'condition':condition,'train_mse_final':float(loss[-1])}
            if steps==10000:ax.plot(loss,label=label)
    ax.axhline(mean_squared_error(ytr,ols.predict(Xtr)),ls='--',label='точный МНК');ax.set(xlabel='Итерация',ylabel='MSE (лог. шкала)',title='Градиентный спуск до и после стандартизации');ax.set_yscale('log');ax.legend();ax.grid();save_fig(fig,'11_gradient.png')
    assert gdres['10000']['scaled']['max_diff_ols']<.03
    res['gradient_descent']=gdres
    (OUT/'results.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
    print('SCALING PASS: neighbors',nearest,'RMSE test',quality.query("split=='test'")[['method','RMSE']].to_dict('records'),'max inverse',rest_error,'GD',gdres['10000'])
if __name__=='__main__':run()
