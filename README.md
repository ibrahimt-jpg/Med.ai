import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import time
import random
from streamlit.components.v1 import html
import json


ARAD = ["حمى", "سعال", "التهاب الحلق", "ضيق تنفس", "آلام عضلية",
        "إسهال", "قيء", "طفح جلدي", "تيبس الرقبة", "ألم عند التبول"]


data = [
    # الإنفلونزا
    [1, 1, 1, 0, 1, 0, 0, 0, 0, 0, "الإنفلونزا"],
    [1, 1, 1, 0, 1, 0, 0, 0, 0, 0, "الإنفلونزا"],
    [1, 1, 0, 0, 1, 0, 0, 0, 0, 0, "الإنفلونزا"],
    
    # COVID-19
    [1, 1, 0, 1, 1, 1, 0, 0, 0, 0, "COVID-19"],
    [1, 1, 0, 1, 1, 0, 0, 0, 0, 0, "COVID-19"],
    [1, 1, 0, 1, 1, 1, 1, 0, 0, 0, "COVID-19"],
    
    # التهاب الحلق العقدي
    [1, 0, 1, 0, 0, 0, 0, 0, 0, 0, "التهاب الحلق العقدي"],
    [1, 0, 1, 0, 0, 0, 0, 0, 0, 0, "التهاب الحلق العقدي"],
    [1, 0, 1, 0, 1, 0, 0, 0, 0, 0, "التهاب الحلق العقدي"],
    
    # التهاب الأذن الوسطى
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, "التهاب الأذن الوسطى"],
    [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, "التهاب الأذن الوسطى"],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, "التهاب الأذن الوسطى"],
    
    # التهاب المعدة والأمعاء
    [1, 0, 0, 0, 0, 1, 1, 0, 0, 0, "التهاب المعدة والأمعاء"],
    [1, 0, 0, 0, 0, 1, 1, 0, 0, 0, "التهاب المعدة والأمعاء"],
    [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, "التهاب المعدة والأمعاء"],
    
    # عدوى المسالك البولية
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, "عدوى المسالك البولية"],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, "عدوى المسالك البولية"],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, "عدوى المسالك البولية"],
    
    # الالتهاب الرئوي
    [1, 1, 0, 1, 1, 0, 0, 0, 0, 0, "الالتهاب الرئوي"],
    [1, 1, 0, 1, 0, 0, 0, 0, 0, 0, "الالتهاب الرئوي"],
    [1, 1, 0, 1, 1, 0, 0, 0, 0, 0, "الالتهاب الرئوي"],
    
    # جدري الماء
    [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, "جدري الماء"],
    [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, "جدري الماء"],
    [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, "جدري الماء"],
    
    # التهاب السحايا
    [1, 0, 0, 0, 1, 0, 1, 0, 1, 0, "التهاب السحايا"],
    [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, "التهاب السحايا"],
    [1, 0, 0, 0, 0, 0, 1, 0, 1, 0, "التهاب السحايا"],
    
    # الملاريا
    [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, "الملاريا"],
    [1, 0, 0, 0, 1, 0, 1, 0, 0, 0, "الملاريا"],
    [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, "الملاريا"]
]

columns = ARAD + ["label"]
DF = pd.DataFrame(data, columns=columns)

# تدريب النموذج
X = DF.drop("label", axis=1)
y = DF["label"]
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(x_train, y_train)
y_pred = model.predict(x_test)

A = accuracy_score(y_test, y_pred)
joblib.dump(model, 'my_random_forest_model.joblib')

# إنشاء واجهة Streamlit 
st.set_page_config(
    page_title="🤖 مساعد التشخيص الطبي الخارق",
    page_icon="🤖",
    layout="wide"
)

# CSS مخصص للأنيميشن والتأثيرات
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@300;400;600;700&display=swap');

* {
    font-family: 'Cairo', sans-serif;
}

body {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    color: white;
}

.stApp {
    background: transparent;
}

.main-header {
    text-align: center;
    font-size: 3em;
    font-weight: 700;
    background: linear-gradient(45deg, #ff6b6b, #4ecdc4, #45b7d1);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: glow 2s ease-in-out infinite alternate;
    margin-bottom: 30px;
}

@keyframes glow {
    from { text-shadow: 0 0 10px #ff6b6b, 0 0 20px #ff6b6b; }
    to { text-shadow: 0 0 20px #4ecdc4, 0 0 30px #4ecdc4; }
}

.symptom-card {
    background: rgba(255, 255, 255, 0.1);
    padding: 20px;
    border-radius: 15px;
    margin: 10px;
    border: 2px solid transparent;
    transition: all 0.3s ease;
    animation: float 3s ease-in-out infinite;
}

@keyframes float {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-10px); }
}

.symptom-card:hover {
    border-color: #4ecdc4;
    transform: scale(1.05);
}

.predict-button {
    background: linear-gradient(45deg, #ff6b6b, #4ecdc4);
    border: none;
    padding: 15px 30px;
    font-size: 1.2em;
    border-radius: 25px;
    color: white;
    font-weight: bold;
    cursor: pointer;
    animation: pulse 2s infinite;
}

@keyframes pulse {
    0% { transform: scale(1); }
    50% { transform: scale(1.05); }
    100% { transform: scale(1); }
}

.result-card {
    background: rgba(255, 255, 255, 0.2);
    padding: 30px;
    border-radius: 20px;
    border: 3px solid #4ecdc4;
    animation: resultAppear 1s ease-out;
}

@keyframes resultAppear {
    from { 
        opacity: 0;
        transform: translateY(50px) scale(0.8);
    }
    to { 
        opacity: 1;
        transform: translateY(0) scale(1);
    }
}

.stars {
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    z-index: -1;
}

.star {
    position: absolute;
    background: white;
    border-radius: 50%;
    animation: twinkle 5s infinite;
}

@keyframes twinkle {
    0%, 100% { opacity: 0; }
    50% { opacity: 1; }
}
</style>
""", unsafe_allow_html=True)

# إضافة النجوم المتحركة في الخلفية
st.markdown("""
<div class="stars">
    <div class="star" style="top: 10%; left: 20%; width: 3px; height: 3px; animation-delay: 0s;"></div>
    <div class="star" style="top: 20%; left: 80%; width: 2px; height: 2px; animation-delay: 1s;"></div>
    <div class="star" style="top: 30%; left: 40%; width: 4px; height: 4px; animation-delay: 2s;"></div>
    <div class="star" style="top: 40%; left: 60%; width: 3px; height: 3px; animation-delay: 3s;"></div>
    <div class="star" style="top: 50%; left: 10%; width: 2px; height: 2px; animation-delay: 4s;"></div>
</div>
""", unsafe_allow_html=True)

# الواجهة الرئيسية
st.markdown('<h1 class="main-header">🤖 مساعد التشخيص الطبي الخارق</h1>', unsafe_allow_html=True)

# قسم الأعراض
st.markdown("### 🌟 اختر الأعراض التي تشعر بها:")
cols = st.columns(3)

user_symptoms = {}
for i, symptom in enumerate(ARAD):
    with cols[i % 3]:
        user_symptoms[symptom] = st.checkbox(
            f"🔹 {symptom}", 
            key=symptom,
            help=f"اختر إذا كنت تعاني من {symptom}"
        )

# زر التنبؤ
if st.button("🎯 ابدأ التشخيص الخارق", key="predict", use_container_width=True):
    with st.spinner('🔮 جاري التحليل...'):
        time.sleep(2)
        
        # تحويل الأعراض إلى نموذج
        input_data = [1 if user_symptoms[symptom] else 0 for symptom in ARAD]
        
        # التنبؤ
        prediction = model.predict([input_data])[0]
        probabilities = model.predict_proba([input_data])[0]
        
        # عرض النتائج مع تأثيرات خاصة
        st.markdown("---")
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.markdown(f"### 🎉 النتيجة: **{prediction}**")
        
        # عرض الاحتمالات
        st.markdown("### 📊 نسب الاحتمالات:")
        for disease, prob in zip(model.classes_, probabilities):
            progress_color = "#ff6b6b" if prob > 0.7 else "#4ecdc4" if prob > 0.3 else "#45b7d1"
            st.markdown(f"""
            **{disease}**: {prob:.2%}
            <div style="background: rgba(255,255,255,0.2); border-radius: 10px; margin: 5px 0;">
                <div style="background: {progress_color}; width: {prob*100}%; height: 20px; border-radius: 10px; transition: width 2s ease;"></div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # تأثير اهتزاز
        st.markdown("""
        <script>
        function vibrate() {
            if (navigator.vibrate) {
                navigator.vibrate([100, 50, 100]);
            }
        }
        vibrate();
        </script>
        """, unsafe_allow_html=True)

# معلومات إضافية
st.markdown("---")
st.markdown("### 💡 ملاحظات:")
st.info("""
- هذا التطبيق هو لأغراض تعليمية فقط
- لا تغني النتائج عن استشارة الطبيب
- الدقة الحالية: {:.2%}
""".format(A))

st.success("🚀 تم تطوير هذا النظام باستخدام الذكاء الاصطناعي المتقدم!")
