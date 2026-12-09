# Thư mục `data/` (Không đẩy file dữ liệu nặng lên Git)

File dữ liệu thô (`train.csv`, `test.csv`, `data_split.csv`) được `.gitignore` loại trừ khỏi GitHub để giữ repo nhẹ và chuẩn.

## Quy ước bắt buộc với `data_split.csv`

1. Cả nhóm dùng chung đúng 1 file `data_split.csv` (85% `dev` chia 5-Fold Stratified + 15% `holdout` niêm phong đến Tuần 4).
2. Khi đọc và ghép `data_split.csv` trong bất kỳ mô hình nào (Logistic Regression, Random Forest, LightGBM, XGBoost, CatBoost), **bắt buộc** giữ đúng thứ tự dòng theo `id`:

```python
from src.contract import load_and_align_dev_split

dev_df = load_and_align_dev_split(train_df, split_df)
```

Hàm trên sẽ tự động lọc `split == "dev"` và thực hiện `.sort_values("id").reset_index(drop=True)` để mảng `oof_*.npy` của mọi thành viên khớp 100% từng giao dịch khi ghép Ensemble.

