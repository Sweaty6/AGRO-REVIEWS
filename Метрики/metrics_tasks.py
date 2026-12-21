"""Метрики, нормы и геометрия пространства признаков: задачи 1–6 и дополнительные 1–4.
Запуск python metrics_tasks.py. Результаты сохраняются в results/.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.spatial import distance
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).parent/'results';OUT.mkdir(exist_ok=True)
class Metric:
    """Нормы/расстояния по формулам; SciPy применяется исключительно для тестов."""
    @staticmethod
    def _vector(x):
        try:x=np.asarray(x,dtype=float)
        except (TypeError,ValueError) as exc:raise ValueError('Ожидается числовой вектор') from exc
        if x.ndim!=1 or not x.size or not np.all(np.isfinite(x)):raise ValueError('Ожидается непустой конечный одномерный вектор')
        return x
    @staticmethod
    def _pair(x,y):
        x,y=Metric._vector(x),Metric._vector(y)
        if x.shape!=y.shape:raise ValueError('Размерности должны совпадать')
        return x,y
    @staticmethod
    def norm_l1(x):return float(np.sum(np.abs(Metric._vector(x))))
    @staticmethod
    def norm_l2(x):return float(np.sqrt(np.sum(Metric._vector(x)**2)))
    @staticmethod
    def norm_linf(x):return float(np.max(np.abs(Metric._vector(x))))
    @staticmethod
    def euclidean(x,y):x,y=Metric._pair(x,y);return Metric.norm_l2(x-y)
    @staticmethod
    def manhattan(x,y):x,y=Metric._pair(x,y);return Metric.norm_l1(x-y)
    @staticmethod
    def chebyshev(x,y):x,y=Metric._pair(x,y);return Metric.norm_linf(x-y)
    @staticmethod
    def minkowski(x,y,p=3):
        x,y=Metric._pair(x,y)
        if not np.isscalar(p) or not np.isfinite(p) or p<1:raise ValueError('p должно быть конечным и >= 1')
        return float(np.sum(np.abs(x-y)**p)**(1/p))
    @staticmethod
    def cosine(x,y):
        x,y=Metric._pair(x,y);nx,ny=Metric.norm_l2(x),Metric.norm_l2(y)
        if not nx or not ny:raise ValueError('Нулевой вектор в косинусном расстоянии')
        return float(1-np.clip(np.dot(x,y)/(nx*ny),-1.,1.))
    @staticmethod
    def canberra(x,y):
        x,y=Metric._pair(x,y);den=np.abs(x)+np.abs(y)
        return float(np.sum(np.divide(np.abs(x-y),den,out=np.zeros_like(den),where=den!=0)))
    @staticmethod
    def braycurtis(x,y):
        x,y=Metric._pair(x,y);den=np.sum(np.abs(x+y))
        if den==0:raise ValueError('Не определено при нулевом знаменателе')
        return float(np.sum(np.abs(x-y))/den)
    @staticmethod
    def hamming(x,y):x,y=Metric._pair(x,y);return float(np.mean(x!=y))

def check_raises(fn,*args,**kwargs):
    try:fn(*args,**kwargs)
    except ValueError:return True
    raise AssertionError(f'{fn.__name__}: ожидался ValueError')

def pairwise(X,func):return np.array([[func(x,y) for y in X] for x in X])

def run():
    results={};a=np.array([3.,-4.]);b=np.ones(4);c=np.zeros(4)
    norms=pd.DataFrame([{'Вектор':n,'L1':Metric.norm_l1(x),'L2':Metric.norm_l2(x),'Linf':Metric.norm_linf(x)} for n,x in [('a',a),('b',b),('c',c)]])
    assert norms[['L1','L2','Linf']].values.tolist()==[[7,5,4],[4,2,1],[0,0,0]]
    for x in [a,b,c]:
        assert np.isclose(Metric.norm_l1(x),np.linalg.norm(x,1))
        assert np.isclose(Metric.norm_l2(x),np.linalg.norm(x,2))
        assert np.isclose(Metric.norm_linf(x),np.linalg.norm(x,np.inf))
    norms.to_csv(OUT/'01_norms.csv',index=False,encoding='utf-8-sig')
    results['norms']=norms.to_dict('records')
    r=np.array([3.,5.,2.,7.])-np.array([2.5,4.,2.5,8.])
    mae=Metric.norm_l1(r)/len(r);mse=Metric.norm_l2(r)**2/len(r);rmse=np.sqrt(mse)
    assert np.isclose(mae,np.mean(np.abs(r))) and np.isclose(mse,np.mean(r*r))
    assert all(np.isclose(method(r),method(r[::-1])) for method in (Metric.norm_l1,Metric.norm_l2,Metric.norm_linf))
    results['residuals']={'r':r.tolist(),'L1':Metric.norm_l1(r),'L2':Metric.norm_l2(r),'Linf':Metric.norm_linf(r),'MAE':mae,'MSE':mse,'RMSE':rmse}
    x=np.array([1.,2.,3.]);y=np.array([4.,6.,3.])
    compare=[(Metric.euclidean,distance.euclidean),(Metric.manhattan,distance.cityblock),(Metric.chebyshev,distance.chebyshev),(Metric.minkowski,lambda a,b:distance.minkowski(a,b,p=3)),(Metric.cosine,distance.cosine),(Metric.canberra,distance.canberra),(Metric.braycurtis,distance.braycurtis),(Metric.hamming,distance.hamming)]
    for fn,ref in compare: assert np.isclose(fn(x,y),ref(x,y),rtol=1e-9,atol=1e-12),fn.__name__
    for fn,args in [(Metric.norm_l1,([],)),(Metric.norm_l2,([1,np.nan],)),(Metric.euclidean,([1,2],[3])),(Metric.cosine,([0,0],[1,0])),(Metric.minkowski,([1,2],[3,4]))]:
        check_raises(fn,*args,**({'p':.5} if fn==Metric.minkowski else {}))
    assert np.isclose(Metric.euclidean(x,x),0)
    results['implementation_tests']='Восемь реализаций совпали со SciPy; проверки ошибок прошли.'
    sq={'xz':(2-0)**2,'xy':(1-0)**2,'yz':(2-1)**2}
    aa=np.array([1.,0]);bb=np.array([np.sqrt(3)/2,.5]);cc=np.array([.5,np.sqrt(3)/2])
    cosine_triangle=[Metric.cosine(aa,cc),Metric.cosine(aa,bb)+Metric.cosine(bb,cc)]
    assert sq['xz']>sq['xy']+sq['yz'] and cosine_triangle[0]>cosine_triangle[1]
    results['axioms']={'squared_distance':sq,'cosine_triangle':cosine_triangle,'cosine_identity':Metric.cosine([1,0],[2,0])}
    axis=np.linspace(-2.4,4.4,501);U,V=np.meshgrid(axis,axis)
    fig,ax=plt.subplots(figsize=(7,7))
    for label,z in [('L1',np.abs(U)+np.abs(V)),('L2',np.hypot(U,V)),('Linf',np.maximum(np.abs(U),np.abs(V))),('L3',(np.abs(U)**3+np.abs(V)**3)**(1/3))]:
        ax.contour(U,V,z,levels=[1],linewidths=2);ax.plot([],[],label=label)
    ax.set(xlim=(-1.3,1.3),ylim=(-1.3,1.3),xlabel='x1',ylabel='x2',title='Единичные шары для норм L1, L2, L∞ и L3');ax.legend();ax.grid();ax.set_aspect('equal');fig.savefig(OUT/'05_unit_balls.png',dpi=155,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,7))
    u,v=np.meshgrid(np.linspace(0,4,501),np.linspace(-1,3,501))
    for label,z in [('L1',np.abs(u-2)+np.abs(v-1)),('L2',np.hypot(u-2,v-1)),('Linf',np.maximum(np.abs(u-2),np.abs(v-1)))]:
        ax.contour(u,v,z,levels=[2],linewidths=2);ax.plot([],[],label=label)
    ax.plot(2,1,'ko');ax.set(xlabel='x1',ylabel='x2',title='Шары радиуса 2 с центром (2, 1)');ax.legend();ax.grid();ax.set_aspect('equal');fig.savefig(OUT/'05_radius2.png',dpi=155,bbox_inches='tight');plt.close(fig)
    X=np.array([[2.,0.],[1.2,1.2],[.5,2.5],[3.,1.],[2.4,2.4]])
    names=np.array(list('ABCDE'));q=np.zeros(2)
    table=pd.DataFrame({'object':names,'L1':[Metric.manhattan(q,v) for v in X], 'L2':[Metric.euclidean(q,v) for v in X], 'Linf':[Metric.chebyshev(q,v) for v in X]})
    table.to_csv(OUT/'06_query_distances.csv',index=False,encoding='utf-8-sig')
    results['nearest']={col:names[np.isclose(table[col],table[col].min())].tolist() for col in ('L1','L2','Linf')}
    results['query_distances']=table.to_dict('records')
    fig,ax=plt.subplots(figsize=(6,6));ax.scatter(X[:,0],X[:,1]);ax.scatter(*q,marker='*',s=150)
    for name,xy in zip(names,X):ax.annotate(name,xy,xytext=(5,6),textcoords='offset points')
    ax.annotate('q',(0,0),xytext=(8,0),textcoords='offset points');ax.grid();ax.set(xlabel='Признак 1',ylabel='Признак 2',title='Объекты и запрос q=(0,0)');ax.set_aspect('equal');fig.savefig(OUT/'06_points.png',dpi=155,bbox_inches='tight');plt.close(fig)
    results['matrices']={}
    for name,func in [('euclidean',Metric.euclidean),('manhattan',Metric.manhattan),('cosine',Metric.cosine)]:
        d=pairwise(X,func);assert np.allclose(d,d.T) and np.allclose(np.diag(d),0)
        pd.DataFrame(d,index=names,columns=names).to_csv(OUT/f'06_matrix_{name}.csv',encoding='utf-8-sig')
        results['matrices'][name]={'nearest':{names[i]:names[np.isclose(d[i],np.min(np.delete(d[i],i))) & (np.arange(5)!=i)].tolist() for i in range(5)},'zero_distinct_pairs':[(str(names[i]),str(names[j])) for i in range(5) for j in range(i+1,5) if np.isclose(d[i,j],0)]}
    unit=X/np.linalg.norm(X,axis=1,keepdims=True)
    assert np.allclose(np.sum((unit[:,None,:]-unit[None,:,:])**2,axis=2),2*pairwise(X,Metric.cosine),atol=1e-12)
    results['unit_directions']={'unit_vectors':unit.tolist(),'matched':[(str(names[i]),str(names[j])) for i in range(5) for j in range(i+1,5) if np.allclose(unit[i],unit[j])]}
    t=np.linspace(0,2*np.pi,400);fig,ax=plt.subplots(figsize=(6,6));ax.plot(np.cos(t),.5*np.sin(t));ax.grid();ax.set_aspect('equal');ax.set(xlabel='x1',ylabel='x2',title='Взвешенная геометрия a1=1, a2=4');fig.savefig(OUT/'extra_weighted.png',dpi=155,bbox_inches='tight');plt.close(fig)
    rng=np.random.default_rng(42);triples=rng.normal(size=(1000,3,3))
    violations={}
    for name,func in [('L1',Metric.manhattan),('L2',Metric.euclidean),('Linf',Metric.chebyshev)]:
        v=sum(func(u,w)>func(u,v)+func(v,w)+1e-10 for u,v,w in triples)
        assert v==0;violations[name]=v
    results['triangle_tests']=violations
    (OUT/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2,default=float),encoding='utf-8')
    print('METRICS PASS:',len(compare),'методов проверено; 1000 троек; ближайшие:',results['nearest'],'остатки:',results['residuals'])
if __name__=='__main__':run()
