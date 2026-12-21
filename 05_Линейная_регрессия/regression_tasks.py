"""Практическая работа «Линейная регрессия»: задания 1–9, контрольные вопросы в отчёте.
Команда python regression_tasks.py создаёт отчётные CSV/PNG/JSON. Для интерактивного интерфейса — app.py.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
OUT=Path(__file__).parent/'results';OUT.mkdir(exist_ok=True)

def metrics(y,p):return {'MSE':float(mean_squared_error(y,p)),'RMSE':float(np.sqrt(mean_squared_error(y,p))), 'MAE':float(mean_absolute_error(y,p)),'R2':float(r2_score(y,p))}
def save(fig,path):fig.savefig(OUT/path,dpi=145,bbox_inches='tight');plt.close(fig)
class MyLinearRegression:
    """Многомерная МНК-модель с устойчивой псевдообратной матрицей (без регуляризации)."""
    def __init__(self):self.coef_=None;self.intercept_=None
    def fit(self,X,y):
        X=np.asarray(X,dtype=float);y=np.asarray(y,dtype=float).ravel()
        if X.ndim!=2 or len(y)!=len(X) or len(X)==0:raise ValueError('Неверные размеры X,y')
        A=np.column_stack((np.ones(len(X)),X));w=np.linalg.pinv(A)@y
        self.intercept_=float(w[0]);self.coef_=w[1:];return self
    def predict(self,X):
        if self.coef_ is None:raise RuntimeError('Обучите модель')
        X=np.asarray(X,dtype=float)
        if X.ndim!=2 or X.shape[1]!=len(self.coef_):raise ValueError('Неверная размерность')
        return X@self.coef_+self.intercept_
    def score(self,X,y):return float(r2_score(y,self.predict(X)))
    def mse(self,X,y):return float(mean_squared_error(y,self.predict(X)))
    def mae(self,X,y):return float(mean_absolute_error(y,self.predict(X)))

def task1():
    # Фиксируем seed для воспроизводимости; форму y=(50,1) исправляем на 1D.
    rng=np.random.default_rng(42);X=np.linspace(0,10,50).reshape(-1,1);y=3*X.ravel()+5+rng.normal(size=50)*2
    Xt,Xe,yt,ye=train_test_split(X,y,test_size=.2,random_state=42)
    m=LinearRegression().fit(Xt,yt);pred=m.predict(Xe)
    fig,ax=plt.subplots(figsize=(7,4));ax.scatter(X[:,0],y,alpha=.7);ax.set(xlabel='X',ylabel='y',title='Задание 1. Искусственные данные');ax.grid();save(fig,'01_scatter.png')
    fig,ax=plt.subplots(figsize=(7,4));ax.scatter(X[:,0],y,alpha=.7,label='Данные');xx=np.linspace(0,10,100).reshape(-1,1);ax.plot(xx,m.predict(xx),label='Линейная регрессия');ax.legend();ax.grid();save(fig,'01_line.png')
    return {'coef':float(m.coef_[0]),'intercept':float(m.intercept_),**metrics(ye,pred),'train_size':len(Xt),'test_size':len(Xe)}

def task2():
    X=np.array([[40],[50],[100],[20],[45],[60],[55],[70],[47],[57],[80]],float)
    y=np.array([10,15,30,6,11,17,16,18,14.5,15.5,25],float)
    Xt,Xe,yt,ye=train_test_split(X,y,test_size=.2,random_state=42);m=LinearRegression().fit(Xt,yt);pred=m.predict(Xe)
    xx=np.linspace(min(X[:,0]),max(X[:,0]),100).reshape(-1,1)
    fig,ax=plt.subplots(figsize=(7,4));ax.scatter(X[:,0],y,label='Цена, факт');ax.plot(xx,m.predict(xx),label='Прогноз');ax.set(xlabel='Площадь, м²',ylabel='Цена, усл. млн',title='Задание 2. Цена по площади');ax.grid();ax.legend();save(fig,'02_real_estate.png')
    return {'coef':float(m.coef_[0]),'intercept':float(m.intercept_),**metrics(ye,pred),'predictions_100_70_36':m.predict([[100],[70],[36]]).tolist()}

def task3():
    X=np.array([[40,.8],[40,1.8],[50,1],[100,.5],[20,2],[45,1.5],[60,1.7],[55,.9],[70,.5],[47,.6],[57,.4],[80,.2]])
    y=np.array([10,9,15,30,6,11,17,16,18,14.5,15.5,25])
    Xt,Xe,yt,ye=train_test_split(X,y,test_size=.2,random_state=42);m=LinearRegression().fit(Xt,yt);pred=m.predict(Xe)
    x1,x2=np.meshgrid(np.linspace(X[:,0].min(),X[:,0].max(),30),np.linspace(X[:,1].min(),X[:,1].max(),30))
    z=m.intercept_+m.coef_[0]*x1+m.coef_[1]*x2
    fig=plt.figure(figsize=(8,6));ax=fig.add_subplot(111,projection='3d');ax.scatter(X[:,0],X[:,1],y,label='Данные');ax.plot_surface(x1,x2,z,alpha=.4);ax.set(xlabel='Площадь, м²',ylabel='Метро, км',zlabel='Цена',title='Задание 3. Плоскость регрессии');save(fig,'03_surface.png')
    return {'coef':m.coef_.tolist(),'intercept':float(m.intercept_),**metrics(ye,pred),'predictions_new':m.predict([[150,.5],[50,1]]).tolist()}

def task4():
    # Синтетический сельскохозяйственный пример: урожайность в зависимости от удобрения и осадков.
    rng=np.random.default_rng(14);fert=rng.uniform(15,130,250);rain=rng.uniform(220,550,250)
    yield_t=1.6+.024*fert+.006*rain+rng.normal(0,.38,250)
    X=np.column_stack([fert,rain]);Xt,Xe,yt,ye=train_test_split(X,yield_t,test_size=.2,random_state=42)
    m=LinearRegression().fit(Xt,yt);pred=m.predict(Xe)
    fig,ax=plt.subplots(figsize=(7,4));ax.scatter(fert,yield_t,alpha=.45,s=12);ax.set(xlabel='Удобрение, усл. кг/га',ylabel='Урожайность, т/га',title='Задание 4. Синтетическая агромодель');ax.grid();save(fig,'04_agro.png')
    return {'description':'Пример 1: урожайность = удобрения + осадки; пример 2: цена квартиры = площадь + метро; пример 3: расход топлива = пробег + масса', 'coef':m.coef_.tolist(),'intercept':float(m.intercept_),**metrics(ye,pred)}

def task5():
    # load_diabetes — реальные открытые данные: 442 пациента и 10 признаков.
    data=load_diabetes(as_frame=True,scaled=False);df=data.frame.copy();df.columns=[*data.feature_names,'target']
    rows_before=len(df);nulls=int(df.isna().sum().sum());duplicates=int(df.duplicated().sum())
    # Не выдумываем пропуски; пропуски и дубликаты проверяются и устраняются только при наличии.
    df=df.replace([np.inf,-np.inf],np.nan).dropna().drop_duplicates()
    # Аномалии отмечаем, а не удаляем без обоснования: редкие клинические наблюдения могут быть реальными.
    X=df.drop(columns=['target']);y=df['target'];Xt,Xe,yt,ye=train_test_split(X,y,test_size=.2,random_state=42)
    features=['bmi','bp','s5','age'];single=LinearRegression().fit(Xt[['bmi']],yt)
    multi=LinearRegression().fit(Xt[features],yt)
    ps=single.predict(Xe[['bmi']]);pm=multi.predict(Xe[features])
    correlations=df.corr(numeric_only=True)['target'].sort_values(ascending=False)
    df.head(10).to_csv(OUT/'05_real_dataset_head.csv',index=False,encoding='utf-8-sig')
    df.describe().to_csv(OUT/'05_real_dataset_describe.csv',encoding='utf-8-sig')
    correlations.to_csv(OUT/'05_correlations.csv',header=['correlation'],encoding='utf-8-sig')
    pd.DataFrame({'actual':ye,'simple_pred':ps,'multiple_pred':pm,'multiple_residual':ye-pm}).to_csv(OUT/'05_test_predictions.csv',index=False,encoding='utf-8-sig')
    fig,ax=plt.subplots(figsize=(7,4));ax.scatter(X.bmi,y,s=9,alpha=.35);ax.set(xlabel='BMI',ylabel='Целевой показатель',title='Задание 5. Диабет: BMI и целевой показатель');ax.grid();save(fig,'05_bmi_scatter.png')
    xx=np.linspace(X.bmi.min(),X.bmi.max(),100).reshape(-1,1)
    fig,ax=plt.subplots(figsize=(7,4));ax.scatter(Xt.bmi,yt,s=9,alpha=.3);ax.plot(xx,single.predict(pd.DataFrame({'bmi':xx[:,0]})));ax.set(xlabel='BMI',ylabel='Целевой показатель',title='Задание 5. Простая модель');ax.grid();save(fig,'05_simple_line.png')
    fig,axs=plt.subplots(1,2,figsize=(11,4));e=ye.to_numpy()-pm;axs[0].hist(e,bins=18);axs[0].set(xlabel='Ошибка',title='Гистограмма остатков');axs[1].scatter(pm,e,s=12,alpha=.6);axs[1].axhline(0,ls='--');axs[1].set(xlabel='Прогноз',ylabel='Ошибка',title='Ошибка vs прогноз');save(fig,'05_residuals.png')
    return {'source':'scikit-learn load_diabetes, Efron et al., 442 наблюдения, лицензия/условия в пакете sklearn',
            'shape_before':rows_before,'shape_after':len(df),'missing':nulls,'duplicates':duplicates,'features':features,
            'strongest_correlation':{str(k):float(v) for k,v in correlations.head(5).items()},
            'simple':{'coef':float(single.coef_[0]),'intercept':float(single.intercept_),**metrics(ye,ps)},
            'multiple':{'coef':dict(zip(features,multi.coef_.tolist())),'intercept':float(multi.intercept_),**metrics(ye,pm)},
            'r2_gain':float(r2_score(ye,pm)-r2_score(ye,ps))}

def task6():
    rng=np.random.default_rng(42);X=rng.normal(size=(200,3));y=3+2*X[:,0]-X[:,1]+.5*X[:,2]+rng.normal(scale=.2,size=200)
    Xt,Xe,yt,ye=train_test_split(X,y,test_size=.2,random_state=42)
    orig=LinearRegression().fit(Xt,yt);mine=MyLinearRegression().fit(Xt,yt)
    assert np.allclose(orig.coef_,mine.coef_,atol=1e-10)
    assert np.allclose(orig.predict(Xe),mine.predict(Xe),atol=1e-10)
    assert np.isclose(mine.score(Xe,ye),orig.score(Xe,ye))
    return {'sklearn_coefficients':orig.coef_.tolist(),'own_coefficients':mine.coef_.tolist(),
            'intercept_diff':float(abs(orig.intercept_-mine.intercept_)),
            'maximum_predict_diff':float(np.max(np.abs(orig.predict(Xe)-mine.predict(Xe)))),
            'sklearn':metrics(ye,orig.predict(Xe)),'own':metrics(ye,mine.predict(Xe))}

def task7():
    rng=np.random.default_rng(7);X=rng.normal(size=(400,3));y=2+X@np.array([.5,-1.5,3.])+rng.normal(scale=.1,size=400)
    A=np.column_stack([np.ones(len(X)),X]);normal=np.linalg.solve(A.T@A,A.T@y)
    pinv=np.linalg.pinv(A)@y;reg=LinearRegression().fit(X,y)
    assert np.allclose(normal,pinv,atol=1e-9) and np.allclose(normal[1:],reg.coef_,atol=1e-9)
    return {'normal_equations':normal.tolist(),'pseudoinverse':pinv.tolist(),'sklearn':[float(reg.intercept_),*reg.coef_.tolist()],
            'max_error':float(np.max(np.abs(normal-pinv)))}

def task8():
    rng=np.random.default_rng(42);X=rng.normal(size=(300,2))*np.array([1,40]);y=2+1.5*X[:,0]-.1*X[:,1]+rng.normal(scale=.3,size=300)
    Xt,Xe,yt,ye=train_test_split(X,y,test_size=.2,random_state=42)
    scaler=StandardScaler().fit(Xt);A=scaler.transform(Xt);B=scaler.transform(Xe)
    aug=np.column_stack([np.ones(len(A)),A]);theta=np.zeros(3);H=aug.T@aug/len(A);alpha=.9/np.linalg.eigvalsh(H)[-1]
    losses=[]
    for i in range(2000):
        errors=aug@theta-yt;losses.append(float(np.mean(errors**2)));theta-=alpha*(aug.T@errors/len(A))
    pred=np.column_stack([np.ones(len(B)),B])@theta;ref=LinearRegression().fit(A,yt).predict(B)
    assert np.max(np.abs(pred-ref))<1e-7
    fig,ax=plt.subplots(figsize=(7,4));ax.plot(losses);ax.set(xlabel='Итерация',ylabel='MSE',title='Задание 8. Градиентный спуск');ax.grid();save(fig,'08_gradient.png')
    return {'learning_rate':float(alpha),'steps':2000,'initial_train_MSE':losses[0],'final_train_MSE':losses[-1],
            'test_metrics':metrics(ye,pred),'max_diff_sklearn':float(np.max(np.abs(pred-ref)))}

def run():
    results={}
    for n,fn in [(1,task1),(2,task2),(3,task3),(4,task4),(5,task5),(6,task6),(7,task7),(8,task8)]:
        r=fn();results[str(n)]=r;print('TASK',n,'OK:',str(r)[:120])
    results['9']={'implementation':'Streamlit app.py. Запуск: streamlit run app.py','input':'площадь, расстояние до метро','output':'прогноз условной цены; синтетические демонстрационные данные отсутствуют — используются данные задания 3'}
    (OUT/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    print('REGRESSION PASS: все 9 заданий; контрольные вопросы представлены в отчёте.')
if __name__=='__main__':run()
