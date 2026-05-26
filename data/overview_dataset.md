# 1. Nhóm Định danh (Identifier)

`customer_id` (Mã khách hàng)
- Chuỗi định danh duy nhất cho mỗi hồ sơ.
- Đây là nhiễu (*Noise*).
- Cần loại bỏ (*Drop*) cột này trước khi huấn luyện mô hình để tránh hiện tượng **Overfitting**.
- Mã ID không mang lại bất kỳ giá trị dự đoán toán học nào.

# 2. Nhóm Nhân khẩu học (Demographics)

`age` (Tuổi)
- Độ tuổi của người đi vay.

`occupation_status` (Tình trạng nghề nghiệp)
- Phân loại công việc:
   - Số lượng nhãn (Cardinality): 3
   - Các giá trị: ['Employed' 'Student' 'Self-Employed']
- Là biến phân loại danh mục (*Categorical Variable*).

`years_employed` (Số năm làm việc)
- Thâm niên trong công việc hiện tại.
- Phản ánh mức độ ổn định tài chính.
- chuẩn hóa bằng `StandardScaler`

# 3. Nhóm Hồ sơ tài chính (Financial Profile)

`annual_income` (Thu nhập hằng năm)

`credit_score` (Điểm tín dụng)

`credit_history_years` (Độ dài lịch sử tín dụng)
- Số năm khách hàng tham gia hệ thống tín dụng.

`savings_assets` (Tài sản tiết kiệm)
- Giá trị tài sản dự phòng.

`current_debt` (Dư nợ hiện tại)
- Tổng số tiền khách hàng đang nợ.

# 4. Nhóm Hành vi tín dụng "Báo động đỏ" (Credit Behaviour)

`defaults_on_file` (Lịch sử vỡ nợ)
- Khách hàng đã từng "bùng nợ" hay chưa.
- Là biến nhị phân (*Binary Variable*).


`delinquencies_last_2yrs` (Trễ hạn thanh toán 2 năm qua)
- Số lần trả nợ trễ hạn.

`derogatory_marks` (Hồ sơ xấu)
- Các vấn đề pháp lý nghiêm trọng:
- Là biến nhị phân

`Has_Prior_Default` Cờ từng có nợ xấu hoặc nợ quá hạn
 = [((df_fe['defaults_on_file'] == 1) | 'delinquencies_last_2yrs' > 0)].astype(int)

`Estimated_Monthly_Payment` Số tiền trả ước tính hàng tháng (Giả định vay 5 năm = 60 tháng)
= (['loan_amount'] * (1 + ['interest_rate'] / 100)) / 60

Total_Debt_to_Credit_Score Tỉ lệ Tổng nợ / Điểm tín dụng
 = 'current_debt' / 'credit_score'

# 5. Nhóm Yêu cầu khoản vay (Loan Request)

`product_type` (Loại sản phẩm)
   - Số lượng nhãn (Cardinality): 3
   - Các giá trị: ['Credit Card' 'Personal Loan' 'Line of Credit']

`loan_intent` (Mục đích vay)
   - Số lượng nhãn (Cardinality): 6
   - Các giá trị: ['Business' 'Home Improvement' 'Debt Consolidation' 'Education' 'Personal'
 'Medical']

`loan_amount` (Số tiền vay)
- Quy mô khoản vay.

`interest_rate` (Lãi suất)
- Lãi suất áp dụng cho khoản vay.

# 6. Nhóm Chỉ số rủi ro (Calculated Ratios)

`debt_to_income_ratio` (DTI - Tỷ lệ Nợ trên Thu nhập)
- Tỷ lệ phần trăm thu nhập dùng để trả nợ.
- Đây là **Feature quan trọng thứ 2**.
- Thông thường:
  - $DTI > 50\%$ sẽ bị hệ thống tự động loại.

`loan_to_income_ratio` (Tỷ lệ Khoản vay trên Thu nhập)
- So sánh quy mô khoản vay với khả năng kiếm tiền.

`payment_to_income_ratio` (Tỷ lệ Thanh toán trên Thu nhập)
- Đo áp lực trả nợ hằng tháng.

# 7. Biến Mục tiêu (Target Variable)

`loan_status` (Trạng thái khoản vay)
- Kết quả cuối cùng:
  - Approved 1
  - Rejected 0