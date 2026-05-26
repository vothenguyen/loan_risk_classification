import streamlit as st
import pandas as pd
import plotly.express as px
import os
import joblib
import logging

# ==========================================
# CẤU HÌNH LOGGING ĐỂ TRÁNH LẶP LOG
# ==========================================
import logging
import os

# 1. Đảm bảo thư mục logs tồn tại
os.makedirs('logs', exist_ok=True)

# 2. Khởi tạo logger
logger = logging.getLogger("thamdinh_logger")
logger.setLevel(logging.INFO)

# 3. "Vũ khí bí mật": Xóa sạch các handlers cũ đang bám trên logger do Streamlit rerun
logger.handlers.clear()

# 4. Tạo File Handler mới và gắn vào
file_handler = logging.FileHandler('logs/user_inputs.log', mode='a', encoding='utf-8')
file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
file_handler.setFormatter(file_formatter)
logger.addHandler(file_handler)

# 5. Ngăn không cho log lan truyền lên root logger (Tránh việc in lặp ra CMD)
logger.propagate = False
# ==========================================

# ==========================================
# CẤU HÌNH TRANG WEB
# ==========================================
st.set_page_config(page_title="Hệ Thống Phê Duyệt Tín Dụng", layout="wide", page_icon="🏦")

st.title("🏦 HỆ THỐNG PHÊ DUYỆT TÍN DỤNG TỰ ĐỘNG")
st.markdown("---")

# ==========================================
# PHẦN 1: DASHBOARD BIỂU ĐỒ (EDA)
# ==========================================
st.header("📊 Tổng quan Dữ liệu Lịch sử (2025)")

# Dùng cache để tối ưu tốc độ tải trang, không đọc lại CSV mỗi lần user tương tác
@st.cache_data
def load_data():
    return pd.read_csv("data/Loan_approval_data_2025.csv")

try:
    df = load_data()
    
    # Map loan_status: 1 = Approved (Duyệt), 0 = Rejected (Từ chối)
    df['loan_status_label'] = df['loan_status'].map({1: 'Duyệt', 0: 'Từ chối'})
    
    row1_col1, row1_col2 = st.columns(2)
    row2_col1, row2_col2 = st.columns(2)

    with row1_col1:
        # Cột loan_status
        fig1 = px.pie(df, names='loan_status_label', title="1. Phân phối Trạng thái duyệt vay", hole=0.4, color_discrete_sequence=['#2ecc71', '#e74c3c'])
        st.plotly_chart(fig1, width='stretch')

    with row1_col2:
        # Cột occupation_status
        fig2 = px.histogram(df, x='occupation_status', color='loan_status_label', barmode='group', title="2. Nghề nghiệp & Tỷ lệ duyệt")
        st.plotly_chart(fig2, width='stretch')

    with row2_col1:
        # Cột product_type
        fig3 = px.histogram(df, x='product_type', color='loan_status_label', barmode='group', title="3. Loại sản phẩm & Tỷ lệ duyệt")
        st.plotly_chart(fig3, width='stretch')

    with row2_col2:
        # Cột loan_intent
        fig4 = px.histogram(df, x='loan_intent', color='loan_status_label', barmode='group', title="4. Mục đích vay & Tỷ lệ duyệt")
        st.plotly_chart(fig4, width='stretch')

except FileNotFoundError:
    st.error("⚠️ Không tìm thấy file dữ liệu. Vui lòng đảm bảo file `Loan_approval_data_2025.csv` đang nằm đúng trong thư mục `../data/`")

st.markdown("---")

# ==========================================
# PHẦN 2: FORM ĐĂNG KÝ VÀ DỰ ĐOÁN
# ==========================================
st.header("📝 Đơn Đăng ký Thẩm định Vay")

with st.form("prediction_form"):
    col1, col2, col3 = st.columns(3)
    
    # 1. NHÓM NHÂN KHẨU HỌC & YÊU CẦU VAY
    with col1:
        st.subheader("👤 Thông tin Cá nhân & Nhu cầu")
        age = st.number_input("Tuổi", min_value=18, max_value=80, value=40)
        
        # Ánh xạ từ chữ sang số (Bạn cần chỉnh lại số 0,1,2 cho khớp với lúc encode tập train)
        occup_dict = {'Employed': 0, 'Student': 1, 'Self-Employed': 2}
        occupation_status_label = st.selectbox("Nghề nghiệp", list(occup_dict.keys()))
        years_employed = st.number_input("Thâm niên làm việc (Năm)", min_value=0.0, value=3.0, step=0.5)
        
        product_dict = {'Credit Card': 0, 'Personal Loan': 1, 'Line of Credit': 2}
        product_type_label = st.selectbox("Sản phẩm vay", list(product_dict.keys()))
        
        intent_dict = {'Business': 0, 'Home Improvement': 1, 'Debt Consolidation': 2, 'Education': 3, 'Personal': 4, 'Medical': 5}
        loan_intent_label = st.selectbox("Mục đích vay", list(intent_dict.keys()))
        
        loan_amount = st.number_input("Số tiền muốn vay ($)", min_value=100.0, value=10000.0, step=500.0)
        
        # --- THÊM TRƯỜNG THỜI GIAN TRẢ NỢ Ở ĐÂY ---
        loan_term_months = st.number_input("Thời gian trả nợ (tháng)", min_value=1, value=60, step=1)

    # 2. NHÓM TÀI CHÍNH
    with col2:
        st.subheader("💰 Hồ sơ Tài chính")
        annual_income = st.number_input("Thu nhập hằng năm ($)", min_value=1000.0, value=50000.0, step=1000.0)
        current_debt = st.number_input("Dư nợ hiện tại ($)", min_value=0.0, value=5000.0, step=500.0)
        savings_assets = st.number_input("Tài sản tiết kiệm ($)", min_value=0.0, value=10000.0, step=500.0)
        credit_score = st.slider("Điểm tín dụng (Credit Score)", min_value=300, max_value=850, value=650)
        credit_history_years = st.number_input("Lịch sử tín dụng (Năm)", min_value=0.0, value=5.0, step=1.0)

    # 3. NHÓM LỊCH SỬ TÍN DỤNG & CẤU HÌNH NGÂN HÀNG (Mặc định)
    with col3:
        st.subheader("🏦 Báo động đỏ & Cấu hình NH")
        st.caption("Ngân hàng quản lý - Có thể điều chỉnh để Demo")
        
        interest_rate = st.number_input("Lãi suất áp dụng (%)", min_value=1.0, max_value=40.0, value=10.5, step=0.1)
        defaults_on_file = st.selectbox("Từng vỡ nợ? (defaults_on_file)", [0, 1], index=0, format_func=lambda x: "Không (0)" if x == 0 else "Có (1)")
        delinquencies_last_2yrs = st.number_input("Số lần trễ hạn (2 năm qua)", min_value=0, value=0)
        derogatory_marks = st.selectbox("Hồ sơ pháp lý xấu? (derogatory_marks)", [0, 1], index=0, format_func=lambda x: "Không (0)" if x == 0 else "Có (1)")

    # Nút bấm chạy thẩm định
    submit_button = st.form_submit_button("🚀 Thẩm Định Hồ Sơ Vay", width='stretch')

# ==========================================
# PHẦN 3: XỬ LÝ & DỰ ĐOÁN
# ==========================================
if submit_button:
    # --- AUTO FEATURE ENGINEERING ---
    has_prior_default = 1 if (defaults_on_file == 1 or delinquencies_last_2yrs > 0) else 0
    
    # --- CẬP NHẬT CÔNG THỨC: Sử dụng biến loan_term_months thay cho số 60 ---
    estimated_monthly_payment = (loan_amount * (1 + interest_rate / 100)) / loan_term_months
    
    total_debt_to_credit_score = current_debt / credit_score if credit_score > 0 else 0
    debt_to_income_ratio = (current_debt) / annual_income if annual_income > 0 else 0
    loan_to_income_ratio = loan_amount / annual_income if annual_income > 0 else 0
    payment_to_income_ratio = estimated_monthly_payment / (annual_income / 12) if annual_income > 0 else 0

    st.markdown("---")
    st.info("🔄 Đang xử lý dữ liệu và tính toán trọng số rủi ro...")

    try:
        # 1. LOAD TRỌNG SỐ VÀ MODEL
        preprocessor = joblib.load("weight/preprocessor.joblib")
        model = joblib.load("weight/best_xgboost_model.joblib")

        # Lấy danh sách cột mong đợi một cách an toàn
        try:
            if hasattr(preprocessor, 'feature_names_in_'):
                expected_cols = list(preprocessor.feature_names_in_)
            elif hasattr(preprocessor, 'get_feature_names_out'):
                expected_cols = list(preprocessor.get_feature_names_out())
            else:
                expected_cols = []
        except Exception:
            expected_cols = []

        # 2. KHỞI TẠO BẢN GHI VỚI TOÀN SỐ 0 (nếu có danh sách cột)
        user_dict = {col: 0 for col in expected_cols}

        # 3. ĐIỀN CÁC GIÁ TRỊ SỐ VÀO BẢN GHI (thêm nếu cột không có trong expected_cols)
        user_dict['age'] = age
        user_dict['years_employed'] = years_employed
        user_dict['annual_income'] = annual_income
        user_dict['credit_score'] = credit_score
        user_dict['credit_history_years'] = credit_history_years
        user_dict['savings_assets'] = savings_assets
        user_dict['current_debt'] = current_debt
        user_dict['defaults_on_file'] = defaults_on_file
        user_dict['delinquencies_last_2yrs'] = delinquencies_last_2yrs
        user_dict['derogatory_marks'] = derogatory_marks
        user_dict['Has_Prior_Default'] = has_prior_default
        user_dict['Estimated_Monthly_Payment'] = estimated_monthly_payment
        user_dict['Total_Debt_to_Credit_Score'] = total_debt_to_credit_score
        user_dict['loan_amount'] = loan_amount
        user_dict['interest_rate'] = interest_rate
        user_dict['debt_to_income_ratio'] = debt_to_income_ratio
        user_dict['loan_to_income_ratio'] = loan_to_income_ratio
        user_dict['payment_to_income_ratio'] = payment_to_income_ratio

        # 4. KÍCH HOẠT ONE-HOT ENCODING DỰA TRÊN LỰA CHỌN CỦA USER
        occ_col = f'occupation_status_{occupation_status_label}'
        if occ_col in expected_cols or occ_col not in user_dict:
            user_dict[occ_col] = 1
            
        prod_col = f'product_type_{product_type_label}'
        if prod_col in expected_cols or prod_col not in user_dict:
            user_dict[prod_col] = 1
            
        intent_col = f'loan_intent_{loan_intent_label}'
        if intent_col in expected_cols or intent_col not in user_dict:
            user_dict[intent_col] = 1

        # 5. CHUYỂN ĐỔI THÀNH DATAFRAME CHUẨN ĐỂ ĐƯA VÀO MODEL
        user_data = pd.DataFrame([user_dict])

        # Nếu ta có expected_cols, đảm bảo thứ tự và có đầy đủ cột (fill 0 với cột thiếu)
        if expected_cols:
            user_data = user_data.reindex(columns=expected_cols, fill_value=0)

        # =============== THÊM ĐOẠN CODE NÀY VÀO ===============
        # Tạo chuỗi dữ liệu để log ra terminal
        log_str = "\n" + "="*50 + "\n"
        log_str += "🚀 DỮ LIỆU NGƯỜI DÙNG TRƯỚC KHI ĐƯA VÀO MODEL 🚀\n"
        log_str += f"Kích thước: {user_data.shape}\n"
        log_str += "-"*50 + "\n"
        log_str += user_data.T.to_string(header=False) + "\n"
        log_str += "="*50

        # Ghi log ra terminal (warning để nổi bật)
        logger.warning(log_str)
        # ======================================================

        # Hiển thị các biến ẩn cho Demo (chỉ những cột tồn tại)
        with st.expander("🔍 Bấm vào đây để xem các chỉ số ẩn (Auto Feature Engineering) đã được tự động tính:"):
            cols_to_show = [c for c in ['Has_Prior_Default', 'Estimated_Monthly_Payment', 'debt_to_income_ratio', 'Total_Debt_to_Credit_Score'] if c in user_data.columns]
            
            # 1. Tạo một từ điển (dictionary) ánh xạ tên gốc -> tên tiếng Việt
            rename_dict = {
                'Has_Prior_Default': 'Từng có nợ xấu',
                'Estimated_Monthly_Payment': 'Ước tính trả Hàng tháng ($)',
                'debt_to_income_ratio': 'Tỷ lệ Nợ hiện tại/ Thu nhập',
                'Total_Debt_to_Credit_Score': 'Tỷ lệ Nợ hiện tại/ Điểm tín dụng'
            }
            
            # 2. Tạo một bảng mới chỉ dành riêng cho việc hiển thị và đổi tên
            display_df = user_data[cols_to_show].rename(columns=rename_dict)
            
            # 3. In bảng đã đổi tên ra giao diện
            st.dataframe(display_df)

        # 6. SCALE VÀ DỰ ĐOÁN
        user_data_scaled_array = preprocessor.transform(user_data)

        # Trả kết quả trực tiếp từ mảng scale (model thường nhận array)
        # Mapping: prediction=1 là Duyệt, prediction=0 là Từ chối
        prediction = model.predict(user_data_scaled_array)[0]
        prob = model.predict_proba(user_data_scaled_array)[0]
        # prob[0] = xác suất Từ chối (class 0)
        # prob[1] = xác suất Duyệt (class 1)
        
        st.markdown("### 🏆 KẾT QUẢ THẨM ĐỊNH TỰ ĐỘNG:")
        if prediction == 1:
            st.success(f"✅ ĐỦ ĐIỀU KIỆN DUYỆT VAY. Tỷ lệ an toàn cao: **{prob[1]:.2%}**")
            st.progress(float(prob[1]))
            st.balloons()
        else:
            st.error(f"❌ TỪ CHỐI KHOẢN VAY. Phát hiện rủi ro nợ xấu ở mức: **{prob[0]:.2%}**")
            st.progress(float(prob[0]))
            
    except FileNotFoundError:
        st.error("⚠️ Không tìm thấy file model. Vui lòng kiểm tra lại đường dẫn tới thư mục `weight/`")
    except Exception as e:
        st.error("⚠️ Có lỗi xảy ra trong quá trình xử lý.")
        st.write("Chi tiết lỗi:", e)
        
# ==========================================
# PHẦN 4: GIẢI THÍCH MÔ HÌNH (SHAP XAI)
# ==========================================
st.markdown("---")
st.markdown("### <span style='color: #3498db;'>🧠 LÝ DO ĐẰNG SAU QUYẾT ĐỊNH (EXPLAINABLE AI)</span>", unsafe_allow_html=True)

import shap
import matplotlib.pyplot as plt
import numpy as np

with st.spinner("Đang phân tích các yếu tố tác động đến hồ sơ này..."):
    try:
        # --- PATCH SHAP ĐỂ FIX BASE_SCORE ---
        import shap.explainers._tree as shap_tree
        import builtins
        
        original_float = builtins.float
        
        def patched_float(x):
            if isinstance(x, str) and x.startswith('['):
                x = x.strip('[]')
            return original_float(x)
        
        original_init = shap_tree.XGBTreeModelLoader.__init__
        
        def patched_loader_init(self, original_model):
            builtins.float = patched_float
            try:
                return original_init(self, original_model)
            finally:
                builtins.float = original_float
        
        shap_tree.XGBTreeModelLoader.__init__ = patched_loader_init
        
        # --- SỬA LỖI LỆCH PHA (EARLY STOPPING DRIFT) ---
        booster = model.get_booster()
        if hasattr(model, 'best_iteration') and model.best_iteration is not None:
            # Chỉ lấy số cây tối ưu theo best_iteration
            booster = booster[: model.best_iteration + 1]
            
        explainer = shap.TreeExplainer(booster)
        # ------------------------------------------------
        
        shap_values = explainer(user_data_scaled_array, check_additivity=False)
        vals = shap_values.values
        base = shap_values.base_values
        
        if len(vals.shape) == 3:
            vals = vals[0, :, 1]
            base = base[0, 1] if isinstance(base, np.ndarray) else base
        elif len(vals.shape) == 2:
            vals = vals[0]
            base = base[0] if isinstance(base, (np.ndarray, list)) else base

        if isinstance(base, (np.ndarray, list)):
            base = np.squeeze(base).item()
        base = float(base)
        vals = np.array(vals, dtype=float).flatten()

        fig, ax = plt.subplots(figsize=(10, 6))
        
        feature_importance = sorted(zip(user_data.columns, np.abs(vals)), key=lambda x: x[1], reverse=True)
        top_features = [f[0] for f in feature_importance[:10]]
        top_indices = [list(user_data.columns).index(f) for f in top_features]
        
        rename_dict = {
            'age': 'Tuổi',
            'years_employed': 'Thâm niên (Năm)',
            'annual_income': 'Thu nhập Hàng năm ($)',
            'credit_score': 'Điểm tín dụng',
            'credit_history_years': 'Lịch sử tín dụng (Năm)',
            'savings_assets': 'Tài sản tiết kiệm ($)',
            'current_debt': 'Dư nợ hiện tại ($)',
            'loan_amount': 'Số tiền vay ($)',
            'interest_rate': 'Lãi suất (%)',
            'Estimated_Monthly_Payment': 'Trả góp hàng tháng ($)',
            'debt_to_income_ratio': 'Tỷ lệ Nợ/Thu nhập',
            'Has_Prior_Default': 'Từng vỡ nợ/Trễ hạn',
            'Total_Debt_to_Credit_Score': 'Tỷ lệ Nợ/Điểm tín dụng',
            'loan_to_income_ratio': 'Tỷ lệ Vay/Thu nhập',
            'payment_to_income_ratio': 'Tỷ lệ Trả góp/Thu nhập'
        }

        top_labels = []
        for f in top_features:
            raw_val = user_data.iloc[0][f]
            if isinstance(raw_val, (float, np.floating)):
                val_str = f"{raw_val:.2f}".rstrip('0').rstrip('.') if '.' in f"{raw_val:.2f}" else f"{raw_val}"
            else:
                val_str = str(raw_val)
            feature_name_vn = rename_dict.get(f, f)
            top_labels.append(f"{feature_name_vn} = {val_str}")

        top_vals = vals[top_indices]
        
        # Tính điểm xuất phát cho từng thanh bar (logic chuẩn waterfall)
        starts = [base]
        for val in top_vals[:-1]:
            starts.append(starts[-1] + val)
        
        colors = ['#27ae60' if v > 0 else '#e74c3c' for v in top_vals]
        
        # Vẽ từng bar và đường nối (connecting lines)
        for i, (val, start, color) in enumerate(zip(top_vals, starts, colors)):
            ax.barh(i, val, left=start, color=color, alpha=0.8, edgecolor='black', linewidth=0.5)
            
            # Căn chỉnh text nằm giữa thanh bar
            text_x = start + (val / 2)
            ax.text(text_x, i, f"{val:+.2f}", va='center', ha='center', color='white', fontweight='bold', fontsize=9)
            
            # Vẽ đường nối đứt nét từ bar này sang bar kia
            if i < len(top_vals) - 1:
                ax.plot([start + val, start + val], [i - 0.4, i + 1.4], color='gray', linestyle=':', linewidth=1.5, alpha=0.6)
        
        # FIX BUGS: Vẽ thanh Base Value có độ rộng đàng hoàng
        ax.barh(len(top_features), base, left=0, color='gray', alpha=0.5, edgecolor='black', linewidth=0.5)
        ax.text(base / 2, len(top_features), f"{base:.3f}", va='center', ha='center', color='black', fontweight='bold', fontsize=9)
        
        # FIX BUGS: Vẽ thanh Prediction (Dùng np.sum(vals) để cộng tất cả đặc trưng, đảm bảo chính xác)
        pred_value = base + np.sum(vals)
        ax.barh(len(top_features) + 1, pred_value, left=0, color='#3498db', alpha=0.8, edgecolor='black', linewidth=0.5)
        ax.text(pred_value / 2, len(top_features) + 1, f"{pred_value:.3f}", va='center', ha='center', color='white', fontweight='bold', fontsize=9)
        
        ax.set_yticks(range(len(top_features) + 2))
        ax.set_yticklabels(top_labels + ['Điểm Cơ sở (Base Value)', 'Điểm Dự đoán (Prediction)'])
        
        ax.set_xlabel('Điểm SHAP (Mức độ tác động trên không gian Log-odds)')
        ax.set_title('Phân tích chi tiết mức độ đóng góp của từng yếu tố')
        
        ax.axvline(x=0, color='black', linewidth=0.8) # Cột mốc 0 chuẩn xác
        ax.axvline(x=base, color='gray', linestyle='--', linewidth=1, alpha=0.7)
        ax.grid(axis='x', alpha=0.3)
        ax.invert_yaxis()
        
        plt.tight_layout()
        
        col_chart, col_text = st.columns([2, 1])
        with col_chart:
            st.pyplot(fig)
            plt.clf() 
            
        with col_text:
            st.info("""
            **Cách đọc biểu đồ:**
            * **Trục tung (Y):** Cặp "Yếu tố = Giá trị khách hàng nhập".
            * **Trục hoành (X):** Điểm SHAP (log-odds).
            * **Màu xanh lá 🟢:** Ảnh hưởng tích cực → Hỗ trợ **duyệt vay**.
            * **Màu đỏ 🔴:** Ảnh hưởng tiêu cực → Kéo về phía **từ chối**.
            * **Thanh dưới cùng:** Thể hiện tổng điểm mô hình dự đoán.
            """)
            
    except Exception as e:
        st.error(f"⚠️ Lỗi khởi tạo biểu đồ SHAP: `{e}`")
        logger.error("SHAP Exception details:", exc_info=True)