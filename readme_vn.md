# Hệ Thống Dự Đoán Phê Duyệt Khoản Vay (Loan Approval Prediction System)

## Tổng quan
Dự án này là một ứng dụng web dựa trên học máy (machine learning) để dự đoán các quyết định phê duyệt khoản vay. Ứng dụng sử dụng mô hình XGBoost được huấn luyện trên dữ liệu vay vốn lịch sử để đánh giá mức độ uy tín tín dụng của người đăng ký. Hệ thống cung cấp một bảng điều khiển (dashboard) tương tác để trực quan hóa dữ liệu và một biểu mẫu để người dùng nhập thông tin và nhận kết quả dự đoán thời gian thực.

## Các tính năng chính

- **Bảng điều khiển tương tác**: Hiển thị biểu đồ phân phối phê duyệt khoản vay, tỷ lệ phê duyệt theo tình trạng nghề nghiệp, loại sản phẩm và mục đích vay.
- **Dự đoán thời gian thực**: Người dùng có thể nhập chi tiết hồ sơ (tuổi, thu nhập, việc làm, chi tiết khoản vay,...) và nhận kết quả phê duyệt ngay lập tức.
- **Tự động tạo đặc trưng (Feature Engineering)**: Ứng dụng tự động tính toán các chỉ số phái sinh như tỷ lệ nợ trên thu nhập (DTI), tỷ lệ khoản vay trên thu nhập, ước tính số tiền trả hàng tháng, tổng nợ trên điểm tín dụng và các cờ cảnh báo nợ xấu trước đó.
- **Tích hợp tiền xử lý dữ liệu**: Ứng dụng tải bộ tiền xử lý đã được huấn luyện (ColumnTransformer) để chuẩn hóa và biến đổi dữ liệu đầu vào đồng nhất với quy trình huấn luyện.
- **Giải thích mô hình (Explainability)**: Hiển thị xác suất dự đoán và cung cấp biểu đồ SHAP để hiểu rõ mức độ đóng góp của từng đặc trưng vào kết quả cuối cùng.

## Cấu trúc thư mục và tệp tin

- `app.py`: Tệp chạy ứng dụng Streamlit chính.
- `weight/best_xgboost_model.joblib`: Mô hình XGBoost đã được huấn luyện.
- `weight/preprocessor.joblib`: Bộ tiền xử lý ColumnTransformer (bao gồm RobustScaler cho thu nhập/khoản vay/tài sản và StandardScaler cho các đặc trưng khác).
- `data/Loan_approval_data_2025.csv`: Tập dữ liệu lịch sử dùng cho các biểu đồ dashboard.
- `src/XGBoost_model.ipynb`: Notebook chi tiết quá trình huấn luyện mô hình XGBoost.
- `src/full_pipeline.ipynb`: Notebook hiển thị toàn bộ quy trình tiền xử lý và huấn luyện.
- `src/processed_data.ipynb`: Notebook chi tiết các bước làm sạch và biến đổi dữ liệu.
- `data/Train_Preprocessed_Dataset.csv`: Tập dữ liệu huấn luyện đã qua tiền xử lý.
- `data/Test_Preprocessed_Dataset.csv`: Tập dữ liệu kiểm thử đã qua tiền xử lý.
- `data/Full_Preprocessed_Dataset.csv`: Toàn bộ tập dữ liệu đã qua tiền xử lý.
- `data/overview_dataset.md`: Mô tả tổng quan về các đặc trưng trong tập dữ liệu.
- `logs/`: Thư mục chứa nhật ký nhập liệu của người dùng (tạo ra khi ứng dụng chạy).
- `Andrew-Ng-Machine-Learning-Notes-master/`: Tài liệu học tập bổ sung (không thuộc mã nguồn ứng dụng).

## Hướng dẫn cài đặt và khởi chạy

1.  **Clone repository** (nếu chưa thực hiện).
2.  **Cài đặt các thư viện cần thiết**. Khuyến khích sử dụng môi trường ảo (virtual environment).
    ```bash
    pip install streamlit pandas numpy joblib scikit-learn xgboost shap plotly
    ```
3.  **Di chuyển vào thư mục dự án** có chứa tệp `app.py`.
4.  **Chạy ứng dụng Streamlit**:
    ```bash
    streamlit run app.py
    ```
5.  Mở trình duyệt web theo địa chỉ URL cục bộ được hiển thị (thường là `http://localhost:8501`).

## Cơ chế hoạt động của ứng dụng

1.  **Tải Mô hình và Bộ tiền xử lý**: Ứng dụng tải mô hình XGBoost (`best_xgboost_model.joblib`) và đường ống tiền xử lý (`preprocessor.joblib`) từ thư mục `weight/` ngay khi khởi động (sử dụng cache để tối ưu hiệu suất).
2.  **Trực quan hóa Dashboard**: Sau khi tải, ứng dụng đọc tệp `data/Loan_approval_data_2025.csv` để tạo ra 4 biểu đồ:
    *   Biểu đồ tròn hiển thị phân phối khoản vay được duyệt vs. bị từ chối.
    *   Biểu đồ cột nhóm theo tình trạng nghề nghiệp.
    *   Biểu đồ cột nhóm theo loại sản phẩm.
    *   Biểu đồ cột nhóm theo mục đích vay.
3.  **Biểu mẫu nhập liệu**: Người dùng điền thông tin người đăng ký:
    *   Nhân khẩu học: Tuổi, nghề nghiệp, thâm niên làm việc.
    *   Chi tiết khoản vay: Số tiền vay, thời hạn vay (tháng), loại sản phẩm, mục đích, lãi suất.
    *   Tài chính: Thu nhập năm, nợ hiện tại, tài sản tiết kiệm, điểm tín dụng, độ dài lịch sử tín dụng.
    *   Lịch sử tín dụng: Từng vỡ nợ, số lần trễ hạn (2 năm qua), hồ sơ pháp lý xấu.
4.  **Kỹ thuật tạo đặc trưng**: Khi biểu mẫu được gửi, ứng dụng tự động tính toán:
    *   `has_prior_default` = 1 nếu (có lịch sử vỡ nợ hoặc trễ hạn > 0), ngược lại = 0.
    *   `estimated_monthly_payment` = (Số tiền vay * (1 + Lãi suất / 100)) / Thời hạn vay.
    *   `debt_to_income_ratio` = Nợ hiện tại / Thu nhập năm.
    *   `loan_to_income_ratio` = Số tiền vay / Thu nhập năm.
    *   `payment_to_income_ratio` = Khoản trả hàng tháng / (Thu nhập năm / 12).
    *   `total_debt_to_credit_score` = Nợ hiện tại / Điểm tín dụng.
5.  **Tiền xử lý**: Dữ liệu đầu vào được định dạng thành dictionary khớp với các đặc trưng mong đợi. Các biến phân loại (nghề nghiệp, sản phẩm, mục đích) được mã hóa One-hot. Dữ liệu sau đó được biến đổi qua `preprocessor.joblib`.
6.  **Dự đoán**: Dữ liệu đã xử lý được đưa vào mô hình XGBoost để lấy xác suất phê duyệt (class 1) và từ chối (class 0). Ngưỡng mặc định là 0.5.
7.  **Hiển thị kết quả**: Ứng dụng hiển thị xác suất, quyết định cuối cùng và biểu đồ SHAP waterfall để giải thích các yếu tố ảnh hưởng.

## Chi tiết mô hình

*   **Thuật toán**: XGBoost (`XGBClassifier`), lưu trữ qua `joblib`.
*   **Dữ liệu huấn luyện**: Mô hình được huấn luyện trên phiên bản đã tiền xử lý của tập dữ liệu phê duyệt khoản vay. Các bước bao gồm:
    *   Xử lý giá trị thiếu và giá trị ngoại lai (outliers).
    *   Mã hóa One-hot cho các biến: `occupation_status`, `product_type`, `loan_intent`.
    *   Chuẩn hóa đặc trưng bằng `ColumnTransformer`:
        *   `RobustScaler` cho `annual_income`, `loan_amount`, `savings_assets` (để giảm ảnh hưởng của nhiễu/ngoại lai).
        *   `StandardScaler` cho tất cả các đặc trưng số còn lại.
*   **Hiệu suất**: Theo các notebook huấn luyện, mô hình đạt hiệu suất cao với Độ chính xác (Accuracy) > 0.90 và ROC-AUC > 0.95.

## Lưu ý

*   Các biểu đồ dashboard phụ thuộc vào tệp `data/Loan_approval_data_2025.csv`. Nếu thiếu tệp này, phần dashboard sẽ báo lỗi nhưng chức năng dự đoán vẫn hoạt động bình thường.
*   Bộ tiền xử lý yêu cầu tên cột và thứ tự chính xác. Ứng dụng đảm bảo tính tương thích bằng cách:
    *   Lấy danh sách đặc trưng mong đợi từ bộ tiền xử lý.
    *   Khởi tạo dữ liệu người dùng với giá trị mặc định là 0 cho tất cả các cột.
    *   Điền các giá trị người dùng nhập và kết quả mã hóa One-hot.
    *   Tái lập chỉ mục (Reindex) ma trận dữ liệu cuối cùng để khớp hoàn toàn với mô hình.
*   Dự đoán sử dụng ngưỡng xác suất mặc định 0.5. Hiện chưa có thanh trượt điều chỉnh ngưỡng rủi ro cho người dùng.
*   Dữ liệu đầu vào (cả thô và phái sinh) được lưu vào `logs/user_inputs.log` để phục vụ kiểm tra và gỡ lỗi.

## Cải tiến trong tương lai

*   Thêm các phương pháp giải thích mô hình chi tiết hơn (ví dụ: SHAP dependence plots, force plots).
*   Triển khai xác thực người dùng và theo dõi lịch sử dự đoán.
*   Cho phép xử lý hàng loạt (batch processing) qua việc tải tệp lên.
*   Tích hợp cơ sở dữ liệu để lưu trữ nhật ký dự đoán, phục vụ giám sát mô hình và phát hiện lệch dữ liệu (drift detection).
*   Triển khai ứng dụng lên nền tảng đám mây (Streamlit Community Cloud, AWS, Heroku).
*   Thêm thanh trượt điều chỉnh ngưỡng (threshold) để mô phỏng các khẩu vị rủi ro khác nhau.
*   Bổ sung Model Card và Datasheet để tăng tính minh bạch của mô hình.

---
*Được phát triển như một phần của đồ án học máy tại Trường Đại học Công nghệ Thông tin (UIT).*
