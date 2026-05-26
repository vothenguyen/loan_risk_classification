import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Thiết lập giao diện trang web
st.set_page_config(page_title="Hệ thống duyệt vay vốn", layout="wide")

# 1. TẢI MÔ HÌNH & SCALER
@st.cache_resource
def load_models():
    # Tải mô hình
    model = joblib.load('xgboost_model.pkl')
    # Tải Scaler (ColumnTransformer của nhóm)
    try:
        preprocessor = joblib.load('preprocessor.pkl')
    except:
        preprocessor = None 
        st.warning("Không tìm thấy file preprocessor.pkl, sẽ bỏ qua bước Scale.")
    return model, preprocessor

xgb_model, preprocessor = load_models()

# 2. GIAO DIỆN DASHBOARD (Trực quan hóa dữ liệu)
st.title("🏦 Hệ thống Dự đoán Phê duyệt Khoản vay")
st.write("---")

try:
    df_sample = pd.read_csv('sample_data.csv')
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Thu nhập trung bình theo Trạng thái duyệt")
        income_stats = df_sample.groupby('loan_status')['annual_income'].mean().reset_index()
        income_stats['loan_status'] = income_stats['loan_status'].map({0: 'Từ chối', 1: 'Được duyệt'})
        st.bar_chart(income_stats.set_index('loan_status'))

    with col2:
        st.subheader("Tỷ lệ duyệt theo Mục đích vay")
        intent_stats = df_sample.groupby('loan_intent')['loan_status'].mean().sort_values(ascending=False)
        st.bar_chart(intent_stats * 100) 
        
except FileNotFoundError:
    st.warning("⚠️ Không tìm thấy file sample_data.csv để vẽ biểu đồ.")

st.write("---")

# 3. FORM NHẬP LIỆU KHÁCH HÀNG & THANH CẤU HÌNH
st.header("📝 Nhập thông tin Khách hàng")

# THÊM TÍNH NĂNG SLIDER NGƯỠNG DUYỆT (ĂN ĐIỂM Ở ĐÂY)
st.sidebar.header("⚙️ Cấu hình Hệ thống (Admin)")
threshold = st.sidebar.slider("Ngưỡng duyệt vay (Threshold)", min_value=0.1, max_value=0.9, value=0.5, step=0.05, 
                              help="Tăng ngưỡng này nếu muốn ngân hàng duyệt khắt khe hơn.")

with st.form("customer_form"):
    col_a, col_b, col_c = st.columns(3)
    
    with col_a:
        age = st.number_input("Tuổi (Age)", min_value=18, max_value=100, value=25)
        annual_income = st.number_input("Thu nhập năm ($)", min_value=1000, value=50000)
        years_employed = st.number_input("Số năm làm việc", value=3.0)
        occupation_status = st.selectbox("Nghề nghiệp", ["Employed", "Self-Employed", "Student", "Unemployed"])
        loan_intent = st.selectbox("Mục đích vay", ["Education", "Personal", "Medical", "Venture", "Homeimprovement", "Debtconsolidation"])

    with col_b:
        loan_amount = st.number_input("Số tiền vay ($)", value=10000)
        interest_rate = st.number_input("Lãi suất (%)", value=10.5)
        credit_score = st.number_input("Điểm tín dụng", min_value=300, max_value=850, value=700)
        credit_history_years = st.number_input("Năm lịch sử tín dụng", value=5.0)
        product_type = st.selectbox("Loại sản phẩm", ["Personal Loan", "Credit Card", "Auto Loan", "Mortgage"])

    with col_c:
        savings_assets = st.number_input("Tài sản tiết kiệm ($)", value=20000)
        current_debt = st.number_input("Nợ hiện tại ($)", value=5000)
        # Ẩn DTI và LTI đi để hệ thống tự tính cho thông minh
        payment_to_income_ratio = st.number_input("PTI Ratio (Tỷ lệ trả nợ/Thu nhập)", value=0.05, step=0.01)
        defaults_on_file = st.number_input("Số lần vỡ nợ", value=0)
        delinquencies_last_2yrs = st.number_input("Trả chậm 2 năm qua", value=0)

    submitted = st.form_submit_button("🚀 Dự đoán Hồ sơ")

# 4. XỬ LÝ VÀ DỰ ĐOÁN
if submitted:
    # AUTO-CALCULATE CÁC TỶ LỆ (Tránh việc user nhập dữ liệu mâu thuẫn)
    calc_dti = current_debt / annual_income if annual_income > 0 else 0
    calc_lti = loan_amount / annual_income if annual_income > 0 else 0

    # Gom dữ liệu thành DataFrame 1 dòng
    input_data = pd.DataFrame({
        'age': [age], 'years_employed': [years_employed], 'annual_income': [annual_income],
        'credit_score': [credit_score], 'credit_history_years': [credit_history_years],
        'savings_assets': [savings_assets], 'current_debt': [current_debt],
        'loan_amount': [loan_amount], 'interest_rate': [interest_rate],
        'debt_to_income_ratio': [calc_dti], 'loan_to_income_ratio': [calc_lti], 
        'payment_to_income_ratio': [payment_to_income_ratio], 'defaults_on_file': [defaults_on_file],
        'delinquencies_last_2yrs': [delinquencies_last_2yrs],
        'occupation_status': [occupation_status], 'product_type': [product_type], 'loan_intent': [loan_intent]
    })

    # --- A. FEATURE ENGINEERING ---
    input_data['Is_High_Risk_DTI'] = (input_data['debt_to_income_ratio'] > 0.43).astype(int)
    input_data['Has_Prior_Default'] = ((input_data['defaults_on_file'] > 0) | (input_data['delinquencies_last_2yrs'] > 0)).astype(int)
    input_data['Estimated_Monthly_Payment'] = (input_data['loan_amount'] * (1 + input_data['interest_rate']/100)) / 48
    input_data['Total_Debt_to_Credit_Score'] = input_data['current_debt'] / input_data['credit_score']

    # --- B. ONE-HOT ENCODING ---
    input_data = pd.get_dummies(input_data, columns=['occupation_status', 'product_type', 'loan_intent'], drop_first=True)
    
    # Xử lý dứt điểm lỗi chữ Numpy (str_)
    input_data.columns = [str(col) for col in input_data.columns]
    expected_cols = [str(col) for col in xgb_model.feature_names_in_] 
    
    for col in expected_cols:
        if col not in input_data.columns:
            input_data[col] = 0
            
    input_data = input_data[expected_cols]

# --- C. SCALING ---
    if preprocessor is not None:
        # 1. Lấy đúng danh sách cột và thứ tự mà Scaler cần (từ lúc train)
        original_cols = preprocessor.feature_names_in_
        
        # 2. Bù các cột bị thiếu vào form nhập
        for col in original_cols:
            if col not in input_data.columns:
                input_data[col] = 0
                
        # 3. Ép dữ liệu về đúng thứ tự gốc để Scaler không bị "lé"
        input_data_for_scaler = input_data[original_cols]
        
        # 4. Tiến hành Scale
        scaled_array = preprocessor.transform(input_data_for_scaler)
        
        # 5. Scale xong thì đưa mảng về lại thành DataFrame và ép đúng thứ tự của XGBoost
        input_data = pd.DataFrame(scaled_array, columns=expected_cols)
        
    # --- D. CHẠY MÔ HÌNH VỚI THRESHOLD ĐỘNG ---
    prob = xgb_model.predict_proba(input_data)[0][1] 
    
    st.subheader("📊 Kết quả Phân tích từ XGBoost")
    
    # Đánh giá dựa trên thanh kéo Slider của Admin
    if prob >= threshold:
        st.success(f"🎉 HỒ SƠ ĐỦ ĐIỀU KIỆN DUYỆT! (Xác suất an toàn: {prob*100:.2f}%) - Ngưỡng áp dụng: {threshold}")
        st.balloons()
    else:
        st.error(f"⚠️ HỒ SƠ BỊ TỪ CHỐI! (Xác suất an toàn: {prob*100:.2f}%) - Ngưỡng áp dụng: {threshold}")
        if input_data['debt_to_income_ratio'][0] > 0.43:
            st.warning("💡 Gợi ý: Tỷ lệ nợ/thu nhập (DTI) đang quá cao. Yêu cầu khách hàng thanh toán bớt nợ hiện tại.")