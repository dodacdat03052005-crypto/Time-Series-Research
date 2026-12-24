# Hướng dẫn sử dụng Framework Nghiên cứu Time Series (Từ A đến Z)

Tài liệu này viết theo từng bước cụ thể, copy-paste là chạy. Không cần nhớ lệnh Git hay Colab.

---

## Phần 1 — Thiết lập lần đầu (chỉ làm 1 lần duy nhất)

### 1.1. Tạo repo trống trên GitHub & đẩy code lên
1. Mở trình duyệt, vào https://github.com/new
2. Điền:
   - **Repository name**: ví dụ `Time-Series-Research`
   - Chọn **Private** (nếu muốn giữ riêng) hoặc **Public**
   - **KHÔNG** tích vào `Add a README file`, `Add .gitignore`, hay `Choose a license` (để repo hoàn toàn trống).
3. Bấm **Create repository**.
4. Copy đường dẫn HTTPS dạng `https://github.com/<ten-cua-ban>/<ten-repo>.git`.
5. Mở PowerShell trong thư mục `d:\AIC_lab\Time_series_research` và chạy đúng 3 lệnh sau (thay `<URL_REPO>` bằng link bạn vừa copy):
   ```powershell
   git remote add origin <URL_REPO>
   git branch -M main
   git push -u origin main
   ```
6. Nếu GitHub bật cửa sổ đăng nhập → bấm **Sign in with your browser** → xác nhận là xong.

> Kiểm tra lại: tải lại trang GitHub của bạn, thấy đủ file `run.py`, `models/`, `tools/`, `notebooks/`, `AGENTS.md` là thành công.

---

### 1.2. Tải dataset benchmark & đặt đúng chỗ trên Google Drive
Trên Google Drive Desktop của bạn, thư mục gốc đã được tạo sẵn tại:
```text
G:\My Drive\TS_Research\
├── datasets\      <-- đặt dữ liệu benchmark ở đây
├── checkpoints\   <-- Colab tự lưu trọng số tốt nhất ở đây (theo nhánh)
└── results\       <-- Colab tự ghi experiments.csv ở đây
```

**Nguồn tải chính thức từ THUML (Time-Series-Library):**
- **Trang README gốc của TSLib** (có link Google Drive chính chủ tổng hợp toàn bộ dataset): https://github.com/thuml/Time-Series-Library#get-started
- **Mirror Hugging Face** (tải trực tiếp từng file CSV, không cần giải nén): https://huggingface.co/datasets/thuml/Time-Series-Library/tree/main

**Bắt buộc đặt đúng tên thư mục & tên file** dưới `G:\My Drive\TS_Research\datasets\` để khớp 100% với code và file config:

| Tập dữ liệu | Đường dẫn đặt trên máy (Drive Desktop) | `data` trong config | `enc_in` | `freq` |
| :--- | :--- | :--- | :---: | :---: |
| ETTh1 | `G:\My Drive\TS_Research\datasets\ETT-small\ETTh1.csv` | `ETTh1` | 7 | `h` |
| ETTh2 | `G:\My Drive\TS_Research\datasets\ETT-small\ETTh2.csv` | `ETTh2` | 7 | `h` |
| ETTm1 | `G:\My Drive\TS_Research\datasets\ETT-small\ETTm1.csv` | `ETTm1` | 7 | `t` |
| ETTm2 | `G:\My Drive\TS_Research\datasets\ETT-small\ETTm2.csv` | `ETTm2` | 7 | `t` |
| Weather | `G:\My Drive\TS_Research\datasets\weather\weather.csv` | `custom` | 21 | `h` |
| Electricity (ECL) | `G:\My Drive\TS_Research\datasets\electricity\electricity.csv` | `custom` | 321 | `h` |
| Traffic | `G:\My Drive\TS_Research\datasets\traffic\traffic.csv` | `custom` | 862 | `h` |
| Exchange | `G:\My Drive\TS_Research\datasets\exchange_rate\exchange_rate.csv` | `custom` | 8 | `d` |
| ILI | `G:\My Drive\TS_Research\datasets\illness\national_illness.csv` | `custom` | 7 | `w` |

> Mẹo bắt đầu nhanh: đầu tiên chỉ cần tải **`ETTh1.csv`** đặt vào `G:\My Drive\TS_Research\datasets\ETT-small\ETTh1.csv` (file nhỏ ~2.6 MB), chờ biểu tượng Drive Desktop báo đồng bộ xong rồi chạy thử Colab.

---

### 1.3. Tạo tài khoản & lấy W&B API Key (tùy chọn — để xem biểu đồ loss)
1. Vào https://wandb.ai/site → đăng ký/đăng nhập miễn phí (bằng GitHub hoặc Google).
2. Vào https://wandb.ai/authorize → bấm **Copy** đoạn API key.
3. Khi mở Google Colab:
   - Nhìn thanh bên trái, bấm biểu tượng **Chìa khóa (Secrets)**.
   - Bấm **+ Add new secret**.
   - **Name**: `WANDB_API_KEY` (viết hoa y hệt).
   - **Value**: dán API key vừa copy.
   - Bật công tắc **Notebook access**.
4. Nếu chưa muốn dùng W&B, chỉ cần đặt `USE_WANDB = False` ở Cell 1 trên Colab — kết quả vẫn tự lưu đầy đủ vào `experiments.csv` trên Drive.

> **Lưu ý bảo mật**: KHÔNG bao giờ dán API key vào file code hoặc đẩy lên GitHub.

---

### 1.4. Chạy thử baseline đầu tiên trên Google Colab
1. Mở https://colab.research.google.com/
2. Chọn tab **GitHub** → dán link repo GitHub của bạn (nếu repo **Private**, tích `Include private repos`) → mở file **`notebooks/colab_runner.ipynb`**.
   *(Hoặc upload trực tiếp file `notebooks/colab_runner.ipynb` từ máy tính lên Colab.)*
3. Chọn GPU: menu **Runtime → Change runtime type → T4 GPU → Save**.
4. Ở **Cell 1 (Config)**, kiểm tra lại 4 dòng:
   - `REPO_URL = "https://github.com/<ten-cua-ban>/<ten-repo>.git"`
   - `BRANCH = "main"`
   - `DRIVE_ROOT = "/content/drive/MyDrive/TS_Research"`
   - `CONFIG_PATH = "configs/baselines/dlinear_etth1.yaml"`
   - *(Nếu repo là **Private**, tạo thêm 1 Colab Secret tên `GITHUB_TOKEN` chứa Personal Access Token có quyền `repo`, hoặc notebook sẽ hỏi khi clone.)*
5. Bấm chạy lần lượt **Cell 1 → Cell 2 → Cell 3 → Cell 4 → Cell 5**.
6. Xong Cell 4:
   - File `G:\My Drive\TS_Research\results\experiments.csv` tự có thêm 1 dòng kết quả (`mse`, `mae`, `params_m`, `train_time_sec`, `branch`, `commit`).
   - File `checkpoint.pth` tốt nhất tự được copy vào `G:\My Drive\TS_Research\checkpoints\main\...\checkpoint.pth`.

---

## Phần 2 — Quy trình thử nghiệm ý tưởng mới hàng ngày

### Bước A: Bảo AI code ý tưởng (trên máy local)
Chỉ cần nhắn trong chat với Antigravity, ví dụ:
> *"Dùng skill `new-idea`, tạo nhánh mới `idea/revIN-freq` và code model `FreqMLP` kết hợp FFT + Linear, tạo config trên ETTh1 và chạy smoke test."*

AI sẽ tự:
1. Tạo nhánh `idea/<ten-y-tuong>` tách từ `main` (giữ `main` luôn sạch).
2. Viết model vào `models/<TenModel>.py` (không chạm `data_provider/` hay `utils/metrics.py`).
3. Tạo file config `configs/ideas/<ten-y-tuong>.yaml`.
4. Chạy `tools/smoke_test.py` trên CPU máy local cho đến khi báo **`PASS`**.

### Bước B: Đẩy nhánh ý tưởng lên GitHub
Chạy 3 lệnh mà AI đưa cho bạn, ví dụ:
```powershell
git add .
git commit -m "feat: add FreqMLP idea"
git push -u origin HEAD
```

### Bước C: Chạy trên Colab
Mở `notebooks/colab_runner.ipynb`, chỉ sửa **2 dòng** trong Cell 1:
```python
BRANCH = "idea/revIN-freq"
CONFIG_PATH = "configs/ideas/revin-freq.yaml"
```
Rồi bấm chạy lại Cell 1 → Cell 4. (Khi bạn sửa code và `git push` lại cùng nhánh, chạy lại Cell 2 sẽ tự tải commit mới nhất!)

### Bước D: So sánh kết quả với baseline
Trên Colab (Cell 5):
```bash
python tools/compare_results.py --data ETTh1 --pred_len 96
```
Hoặc ngay trên máy tính (đọc thẳng từ Drive Desktop):
```powershell
.venv\Scripts\python.exe tools\compare_results.py --csv "G:\My Drive\TS_Research\results\experiments.csv" --data ETTh1 --pred_len 96
```

---

## Phần 3 — Sổ tay lệnh Git & Tool hay dùng (khi quên tra ở đây)

| Việc cần làm | Lệnh (chạy trong `d:\AIC_lab\Time_series_research`) |
| :--- | :--- |
| Xem đang ở nhánh nào & file nào đã sửa | `git status -sb` |
| Xem danh sách tất cả nhánh | `git branch -a` |
| Tạo nhánh ý tưởng mới từ `main` | `git checkout main; git checkout -b idea/<ten>` |
| Lưu & đẩy thay đổi lần đầu của nhánh mới | `git add .; git commit -m "mo ta"; git push -u origin HEAD` |
| Đẩy thay đổi các lần sau (cùng nhánh) | `git add .; git commit -m "mo ta"; git push` |
| Chuyển về nhánh `main` | `git checkout main` |
| Hủy mọi sửa đổi chưa commit của 1 file | `git checkout -- <duong-dan-file>` |
| Xóa nhánh ý tưởng thất bại | `git checkout main; git branch -D idea/<ten>; git push origin --delete idea/<ten>` |
| Test nhanh model trên CPU local | `.venv\Scripts\python.exe tools\smoke_test.py --model <TenModel>` |
| Kiểm tra lệnh chạy của file YAML (không train) | `.venv\Scripts\python.exe tools\run_config.py --config configs/ideas/<ten>.yaml --dry_run` |
| So sánh bảng MSE/MAE từ Drive | `.venv\Scripts\python.exe tools\compare_results.py --csv "G:\My Drive\TS_Research\results\experiments.csv"` |

---

## Phần 4 — Cách xử lý nhanh lỗi hay gặp

- **Colab báo `FileNotFoundError: Dataset file not found`**: kiểm tra lại đường dẫn file trên Drive Desktop có đúng bảng ở Mục 1.2 chưa, và chờ Drive Desktop đồng bộ xong.
- **Colab báo `CUDA out of memory`**: giảm `batch_size` (32 → 16 hoặc 8) trong file YAML hoặc ở Cell 4 thêm `--batch_size 16`.
- **Colab train chậm khi đọc dataset lớn (Traffic, Electricity)**: đổi `COPY_DATA_TO_LOCAL = True` ở Cell 1 để copy dữ liệu 1 lần vào SSD tạm `/content/dataset_local`.
- **Git báo không cho `checkout` vì có file đang sửa dở**: chạy `git stash` rồi `git checkout main` (lấy lại sau bằng `git stash pop`).
- **Quên tạo nhánh mới, lỡ sửa trên `main`**: chạy `git checkout -b idea/<ten>` (Git sẽ mang toàn bộ thay đổi chưa commit sang nhánh mới, sau đó commit bình thường).
