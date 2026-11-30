# HaUI Student Performance & Academic Risk Prediction System

Ứng dụng desktop (Python + PyQt6) hỗ trợ phân tích dữ liệu học tập, dự đoán điểm thi cuối kỳ và đánh giá nguy cơ học vụ cho sinh viên Đại học Công nghiệp Hà Nội (HaUI).

## Tính năng chính

- **Nhập & kiểm tra dữ liệu (`Dữ liệu sinh viên`)**: hỗ trợ CSV/Excel (`.csv`, `.xls`, `.xlsx`), tự động ánh xạ tên cột tiếng Việt/Anh, kiểm tra miền giá trị và phát hiện bản ghi trùng theo khóa `(student_id, course_id, semester)`, lưu phiên cục bộ bằng SQLite (`data/session_student.db`).
- **Phân tích dữ liệu EDA (`Phân tích dữ liệu`)**: thống kê mô tả đa chỉ số, nhận định sư phạm tự động và 7 loại biểu đồ tiếng Việt (Histogram, KDE, Count, Boxplot, Violin, Scatter + hồi quy, Heatmap tương quan).
- **Huấn luyện & đánh giá mô hình (`Mô hình dự đoán`)**:
  - Chế độ **tăng cường (mặc định)**: chia phân tầng 80/20 theo 5 phân vị điểm (hoặc `GroupShuffleSplit` khi trùng `student_id`), 6 đặc trưng sư phạm phi rò rỉ (`EducationalFeatureEngineer`), kiểm định chéo **10-fold Stratified CV**, Early Stopping (40 vòng), so sánh ứng viên XGBoost, CatBoost và tổ hợp `WeightedEnsembleRegressor (XGBoost + CatBoost)` tối ưu trọng số trên dự đoán OOF.
  - Chế độ **tiêu chuẩn nhanh**: 5-fold CV với 8 cấu hình XGBoost.
  - Đánh giá **16 chỉ số độ chính xác** trên tập Test độc lập trước khi refit, kèm 4 biểu đồ đánh giá tiếng Việt trực tiếp trên giao diện (Thực tế vs Dự đoán & Phần dư, MAE theo 4 khoảng điểm, TreeSHAP, MAE theo nhóm sinh viên).
- **So sánh đa thuật toán & Thực nghiệm UCI (`Huấn luyện và so sánh`)**:
  - **Tab HaUI**: so sánh đồng thời 7 thuật toán (`Baseline Mean`, `Ridge`, `Lasso`, `Random Forest`, `XGBoost`, `CatBoost`, `Ensemble XGB+CatBoost`) chọn theo CV MAE, kèm phân tích loại bỏ nhóm đặc trưng (Ablation) và độ nhạy hồi quy Lasso theo $\alpha$.
  - **Tab UCI Student Performance**: đối chiếu XGBoost, Random Forest và CatBoost bằng 5-fold Stratified CV trên tập `por` (649 bản ghi) và `mat` (395 bản ghi), kèm biểu đồ so sánh trực quan và luồng học chuyển giao.
- **Dự đoán điểm & Nguy cơ học vụ**: dự đoán điểm thi cuối kỳ, giải thích đóng góp cộng tính TreeSHAP cho từng sinh viên, tính điểm tổng kết học phần (có/không TX2) và chấm điểm nguy cơ học vụ theo 7 thành phần trọng số cùng cờ vượt ngưỡng nghỉ học > 30%.

## Yêu cầu môi trường

- Python 3.10 trở lên (kiểm thử chính trên Python 3.11, Windows 10/11)
- Các thư viện chính: `PyQt6`, `pandas`, `numpy`, `scikit-learn`, `xgboost`, `catboost`, `matplotlib`, `seaborn`, `openpyxl`, `joblib`

## Cài đặt và khởi chạy

```powershell
git clone https://github.com/huybinh4356/haui_student_prediction.git
cd haui_student_prediction
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Trên Windows có thể chạy nhanh `setup.bat` để cài môi trường và `run.bat` để mở ứng dụng (hoặc chạy `python main.py`).

## Huấn luyện và thực nghiệm qua dòng lệnh

```powershell
# Huấn luyện mô hình tăng cường (10-fold Stratified CV + Feature Engineering + Ensemble)
python scripts/train_final_exam_model.py data/du_lieu_lich_su_huan_luyen_chuan_hoa.csv --mode enhanced

# Chạy so sánh 7 thuật toán + Ablation + Lasso trên dữ liệu HaUI
python scripts/benchmark_models.py

# Chạy thực nghiệm độc lập trên dữ liệu UCI Student Performance
python scripts/train_uci_student_performance.py --subject por
python scripts/train_uci_student_performance.py --subject mat
```

## Kiểm thử

```powershell
python -m compileall -q src tests
python -m pytest tests/unit -q
```

## Cấu trúc thư mục

```text
haui_student_prediction/
├── main.py
├── pyproject.toml
├── requirements.txt
├── scripts/
├── src/haui_student_prediction/
│   ├── config/
│   ├── data/
│   ├── eda/
│   ├── features/
│   ├── ml/
│   ├── risk/
│   ├── scoring/
│   ├── services/
│   ├── storage/
│   └── ui/
├── tests/
├── data/
├── models/
└── outputs/
```

## Ghi chú dữ liệu

- Không đẩy dữ liệu sinh viên thật, tệp cơ sở dữ liệu `.db`, artifact `.joblib` hay tệp báo cáo nháp `.docx` lên Git.
- Nguồn bộ dữ liệu thực nghiệm công khai: Cortez, P. (2008), *Student Performance*, UCI Machine Learning Repository, DOI `10.24432/C5TG7T`, giấy phép CC BY 4.0.
