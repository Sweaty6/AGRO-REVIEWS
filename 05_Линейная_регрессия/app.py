"""Задание 9. Streamlit-интерфейс. Установка: pip install streamlit scikit-learn numpy"""
import numpy as np
import streamlit as st
from sklearn.linear_model import LinearRegression
X=np.array([[40,.8],[40,1.8],[50,1],[100,.5],[20,2],[45,1.5],[60,1.7],[55,.9],[70,.5],[47,.6],[57,.4],[80,.2]])
y=np.array([10,9,15,30,6,11,17,16,18,14.5,15.5,25])
model=LinearRegression().fit(X,y)
st.set_page_config(page_title='Прогноз цены',layout='centered')
st.title('Прогноз стоимости недвижимости')
st.caption('Учебные данные из задания 3. Оценка демонстрационная; не рыночный прогноз.')
area=st.number_input('Площадь (м²)',min_value=1.,max_value=500.,value=60.,step=1.)
metro=st.number_input('Расстояние до метро (км)',min_value=0.,max_value=30.,value=1.,step=.1)
if st.button('Рассчитать прогноз'):
    st.metric('Расчётная цена (условные млн руб.)',f'{model.predict([[area,metro]])[0]:.2f}')
st.write('Модель: цена = ',round(float(model.intercept_),3),' + ',round(float(model.coef_[0]),3),' × площадь + ',round(float(model.coef_[1]),3),' × расстояние')
