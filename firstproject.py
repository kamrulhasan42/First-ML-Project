import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import streamlit as st  # ইন্টারফেস বানানোর জন্য

# ==========================================
# ধাপ ১: তোমার মডেলটি তৈরি ও ট্রেইন করা
# ==========================================

data = {
    'GPA': [3.0, 3.2, 3.5, 3.8, 4.0, 2.8, 3.3, 3.9],
    'Test_Score': [500, 550, 600, 650, 700, 480, 580, 680],
    'Admitted': [0, 0, 1, 1, 1, 0, 1, 1] 
}
df = pd.DataFrame(data)

X = df[['GPA', 'Test_Score']]
y = df['Admitted']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)


# ==========================================
# ধাপ ২: সাধারণ মানুষের জন্য ইন্টারফেস (UI)
# ==========================================

# ওয়েবসাইটের নাম ও টাইটেল
st.title("🎓 বিশ্ববিদ্যালয় ভর্তি সম্ভাবনা যাচাই অ্যাপ")
st.write("আপনার GPA এবং টেস্ট স্কোর দিয়ে সহজেই চেক করুন ভর্তির সুযোগ কতটুকু!")

st.markdown("---")

# সাধারণ মানুষের ইনপুট নেওয়ার সহজ বক্স ও স্লাইডার
gpa = st.number_input("আপনার GPA লিখুন (যেমন: 3.50):", min_value=0.0, max_value=4.0, value=3.5, step=0.01)
test_score = st.slider("আপনার টেস্ট স্কোর সিলেক্ট করুন:", min_value=200, max_value=800, value=600, step=1)

st.markdown("---")

# বাটন চাপলে রেজাল্ট দেখাবে
if st.button("ভর্তির সম্ভাবনা পরীক্ষা করুন", type="primary"):
    # ইনপুট ডেটাকে মডেলের উপযোগী করা
    user_input = np.array([[gpa, test_score]])
    
    # প্রেডিকশন এবং সম্ভাব্যতা বের করা
    prediction = model.predict(user_input)
    probabilities = model.predict_proba(user_input)
    
    # চান্স পাওয়ার পারসেন্টেজ বের করা
    admission_chance = probabilities[0][1] * 100
    
    # সাধারণ মানুষের বোঝার মতো করে সুন্দরভাবে রেজাল্ট দেখানো
    if prediction[0] == 1:
        st.success(f"🎉 **অভিনন্দন!** আপনার ভর্তি হওয়ার প্রবল সম্ভাবনা রয়েছে।")
        st.metric(label="চান্স পাওয়ার সম্ভাবনা", value=f"{admission_chance:.2f}%")
    else:
        st.error(f"❌ **দুঃখিত!** এই স্কোর নিয়ে ভর্তি হওয়ার সম্ভাবনা বেশ কম।")
        st.metric(label="চান্স পাওয়ার সম্ভাবনা", value=f"{admission_chance:.2f}%")
