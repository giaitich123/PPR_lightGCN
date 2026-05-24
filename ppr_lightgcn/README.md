# PPR-LightGCN trên MovieLens 1M

Triển khai **PPR-LightGCN** (đề xuất) song song với **LightGCN** baseline
[He et al., SIGIR 2020] trên dữ liệu MovieLens 1M, gồm đầy đủ huấn luyện BPR
và đánh giá full-ranking Recall@K / NDCG@K.

Toàn bộ project được viết để chạy trực tiếp trong **PyCharm + Python 3.10**.

Hai mô hình chia sẻ chung embedding, BPR loss, evaluator — **chỉ khác duy nhất
một dòng trong hàm `propagate()`**:

| Mô hình       | Công thức lan truyền                                                      | Tổng hợp lớp            |
|---------------|---------------------------------------------------------------------------|-------------------------|
| LightGCN      | `E^(k+1) = Ã E^(k)`                                                       | trung bình k = 0..K     |
| PPR-LightGCN  | `E^(k+1) = (1-α) Ã E^(k) + α E^(0)`                                       | lấy E^(K), không trộn   |

PPR đã "nhúng" trọng số hình học `α(1-α)^k` thẳng vào lan truyền, ứng với bộ
lọc hữu tỷ `p_PPR(λ) = α / (1 - (1-α)λ)` khi K → ∞ (xem báo cáo §4).


---

## Cấu trúc thư mục

```
ppr_lightgcn/
├── data_loader.py        # MovieLens 1M loading + bipartite Ã + BPR sampler
├── models.py             # LightGCN và PPRLightGCN (chung interface BPR)
├── evaluator.py          # Recall@K, NDCG@K, Dirichlet energy
├── train.py              # Driver huấn luyện so sánh hai mô hình
├── sweep.py              # Quét (K, α) — phục vụ Q1, Q2, Q3
├── spectral_analysis.py  # Vẽ đáp ứng phổ giải tích (không huấn luyện)
├── smoke_test.py         # Kiểm tra pipeline trên dữ liệu giả nhỏ
├── README.md             # File này
└── data/                 # (bạn tự tạo) chứa ml-1m/ratings.dat
    └── ml-1m/
        └── ratings.dat
```


---

## 1. Yêu cầu môi trường

| Thành phần | Phiên bản |
|------------|-----------|
| Python     | 3.10      |
| torch      | ≥ 2.0     |
| numpy      | ≥ 1.23    |
| pandas     | ≥ 1.5     |
| scipy      | ≥ 1.10    |
| matplotlib | ≥ 3.6 (chỉ cho `spectral_analysis.py`) |

CUDA không bắt buộc — code tự phát hiện và chạy CPU nếu không có GPU. Trên
ML-1M, một epoch CPU mất ~5–10 giây; một full run 100–200 epoch là khả thi
chỉ với CPU.


---

## 2. Cài đặt trong PyCharm

### 2.1 Mở project

- Giải nén thư mục `ppr_lightgcn/` vào nơi bạn muốn.
- Trong PyCharm: **File → Open…** rồi chọn thư mục `ppr_lightgcn`.
- PyCharm sẽ hỏi "Trust project?" — chọn **Trust Project**.

### 2.2 Tạo virtual environment với Python 3.10

- **File → Settings → Project: ppr_lightgcn → Python Interpreter**
- Click bánh răng ⚙ ở góc trên phải → **Add Interpreter → Add Local Interpreter…**
- Chọn **Virtualenv Environment → New**
- **Location**: để mặc định (`<project>/venv`)
- **Base interpreter**: chọn Python 3.10 (nếu chưa có, cài
  [python.org/downloads](https://www.python.org/downloads/release/python-31011/)
  trước rồi quay lại đây).
- **OK**.

### 2.3 Cài thư viện

Mở **Terminal** trong PyCharm (Alt+F12) — terminal sẽ tự active venv vừa tạo
(prompt có `(venv)`). Chạy:

```bash
pip install --upgrade pip
pip install torch numpy pandas scipy matplotlib
```

Hoặc dùng GUI: **View → Tool Windows → Python Packages**, gõ tên từng package
và bấm Install.

Sau khi cài xong, kiểm tra:

```bash
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
```

### 2.4 Tải dữ liệu MovieLens 1M

**Cách 1 (mọi OS):** mở trình duyệt, tải
`https://files.grouplens.org/datasets/movielens/ml-1m.zip`, giải nén vào
`<project>/data/ml-1m/`. Kết quả mong đợi:

```
ppr_lightgcn/data/ml-1m/
├── README
├── movies.dat
├── ratings.dat   <-- file chính ta dùng
└── users.dat
```

**Cách 2 (Linux/Mac, hoặc Git Bash trên Windows):**

```bash
mkdir -p data && cd data
wget https://files.grouplens.org/datasets/movielens/ml-1m.zip
unzip ml-1m.zip
cd ..
```

**Cách 3 (chỉ Python, tiện trong PyCharm):** chạy đoạn này trong **Python
Console** (View → Tool Windows → Python Console):

```python
import urllib.request, zipfile, pathlib
pathlib.Path("data").mkdir(exist_ok=True)
urllib.request.urlretrieve(
    "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
    "data/ml-1m.zip",
)
with zipfile.ZipFile("data/ml-1m.zip") as z:
    z.extractall("data/")
print("Done. ratings.dat exists:", pathlib.Path("data/ml-1m/ratings.dat").exists())
```


---

## 3. Cấu hình Run Configurations trong PyCharm

Vào **Run → Edit Configurations… → +  → Python** và tạo từng config dưới đây.
Với cả ba, **Working directory** đặt là thư mục project (`.../ppr_lightgcn`)
và **Python interpreter** chọn venv vừa tạo.

### 3.1 Smoke test (kiểm tra pipeline — không cần tải dữ liệu)

| Field | Value |
|-------|-------|
| Name  | `smoke_test` |
| Script path | `<project>/smoke_test.py` |
| Parameters | *(để trống)* |
| Working directory | `<project>` |

Chạy ▶: phải in ra Recall@10 / NDCG@10 cho cả hai mô hình trên dữ liệu giả,
PPR-LightGCN có lợi thế nhẹ.

### 3.2 Spectral analysis (phân tích phổ giải tích)

| Field | Value |
|-------|-------|
| Name  | `spectral` |
| Script path | `<project>/spectral_analysis.py` |
| Parameters | *(để trống)* |
| Working directory | `<project>` |

Chạy ▶: in lại Table 1 + lưu `spectral_response.png` trong project root.

### 3.3 Training (chạy thật trên ML-1M)

| Field | Value |
|-------|-------|
| Name  | `train_default` |
| Script path | `<project>/train.py` |
| Parameters | `--data_path ./data/ml-1m/ratings.dat` |
| Working directory | `<project>` |

Có thể clone config này và sửa Parameters cho từng thí nghiệm khác (mục 5).

### 3.4 Sweep (K, α)

| Field | Value |
|-------|-------|
| Name  | `sweep` |
| Script path | `<project>/sweep.py` |
| Parameters | `--data_path ./data/ml-1m/ratings.dat --epochs 100` |
| Working directory | `<project>` |

Sweep này chạy ~24 config (4 K × (1 LGN + 5 α PPR)); ước tính 30–90 phút trên
CPU, 5–15 phút trên GPU.


---

## 4. Chạy nhanh lần đầu

Thứ tự khuyến nghị:

1. **Smoke test** → đảm bảo môi trường + code đều ổn.
2. **Spectral analysis** → kiểm tra trực quan bộ lọc, không cần GPU/dữ liệu.
3. **Training mặc định** → có số liệu Q1 chính.
4. **Sweep** → có heatmap (K, α) để báo cáo.

Lệnh CLI tương ứng nếu bạn thích chạy ngoài PyCharm:

```bash
python smoke_test.py
python spectral_analysis.py
python train.py --data_path ./data/ml-1m/ratings.dat
python sweep.py
```


---

## 5. Bảng ánh xạ thí nghiệm Q1–Q5 (báo cáo §8.4)

| Câu hỏi | Parameters (PyCharm Run Config) |
|---------|---------------------------------|
| **Q1** — PPR có vượt LightGCN ở cùng K?         | `--data_path ./data/ml-1m/ratings.dat --n_layers 3 --alpha 0.1` |
| **Q2** — Ở K=1 PPR có giữ được hiệu năng?       | `--data_path ./data/ml-1m/ratings.dat --n_layers 1 --alpha 0.15` |
| **Q3** — α tối ưu phụ thuộc gì?                  | chạy `sweep.py` rồi đọc CSV |
| **Q4** — Over-smoothing qua Dirichlet energy     | `--data_path ./data/ml-1m/ratings.dat --n_layers 4 --log_dirichlet` |
| **Q5** — Kết hợp với SimGCL/LightGCL             | cần code SSL riêng; hook là hàm `propagate()` của `PPRLightGCN` |
| **Ablation B** — α cố định vs học được           | `--data_path ./data/ml-1m/ratings.dat --model ppr --learnable_alpha` |

Lưu file JSON kết quả để phân tích sau: thêm `--save_json out/run1.json`.


---

## 6. Cách đọc output

### 6.1 `train.py`

Mỗi `eval_every` epoch sẽ in:

```
[PPR-LightGCN(K=3, α=0.1)] ep  20 | loss=0.0421 bpr=0.0395 | R@20=0.2387 N@20=0.1812 | 5.3s + 1.1s *
```

- `loss`, `bpr` — loss tổng và phần BPR thuần.
- `R@20`, `N@20` — Recall@20, NDCG@20 full-ranking.
- `5.3s + 1.1s` — thời gian huấn luyện + đánh giá epoch đó.
- `*` — đánh dấu best so xa.

Cuối cùng có **Summary** so sánh hai mô hình và % cải thiện.

### 6.2 `sweep.py`

Sinh `sweep_results.csv` với các cột:

```
model, K, alpha, recall@k, ndcg@k, dirichlet, time_s
```

Mở bằng PyCharm hoặc Excel; có thể vẽ heatmap (K × α) trong notebook khác.

### 6.3 `spectral_analysis.py`

In Table 1 + lưu `spectral_response.png` gồm 2 panel cạnh nhau:

- **Trái**: `p_LGN(λ)` với K=1,2,3,4 — thấy rõ tính không đơn điệu trên [-1,1].
- **Phải**: `g_K(λ)` với α=0.05, 0.1, 0.2, 0.3 + đường giới hạn `p_PPR` — thấy
  rõ hiệu ứng đơn điệu thông thấp.


---

## 7. Ghi chú quan trọng về Table 1 trong báo cáo

Khi chạy `spectral_analysis.py`, bạn sẽ thấy:

```
Table 1 reproduction (K=3, alpha=0.1)
    lambda      p_LGN        g_K      p_PPR
      1.00     1.0000     1.0000     1.0000
      0.50     0.4688     0.2564     0.1818
      0.00     0.2500     0.1000     0.1000
     -1.00     0.0000    -0.6380     0.0526
```

So với Table 1 trong báo cáo (trang 8):

```
λ            1     0.5    0     -1
p_LGN     1.000  0.469  0.250   0.000
g_K       1.000  0.194  0.100   0.053   <-- HÀNG NÀY CÓ VẤN ĐỀ
p_PPR     1.000  0.182  0.100   0.053
```

Hàng `g_K` ở Table 1 đang **ghi nhầm giá trị giới hạn `p_PPR`** thay vì giá
trị thực của đa thức bậc K=3. Mệnh đề 4.1 và Định lý 4.4 trong báo cáo đều
đúng về mặt toán; chỉ riêng bảng số là sai.

Kết luận định tính (`p_PPR(λ) < p_LGN(λ)` với mọi `λ < 1`) **vẫn đúng**, nhưng
ý nghĩa thực nghiệm thay đổi: ở K nhỏ (K=3) bộ lọc đa thức `g_K` chưa hội tụ
đến `p_PPR` tại các tần số âm — đặc biệt `g_3(-1) = -0.638` thay vì gần 0.
Lợi thế lý thuyết tối đa chỉ xuất hiện rõ khi K tăng (mà đúng lúc đó
LightGCN bắt đầu over-smooth).

→ **Khuyến nghị**: cập nhật Table 1 trong báo cáo bằng số `g_K` đúng, và bổ
sung 1–2 dòng phân tích rằng PPR cần K ≥ 4–5 để gần đáp ứng phổ lý tưởng.


---

## 8. Một số chi tiết triển khai đáng lưu ý

- **Khởi tạo giống hệt nhau giữa hai mô hình.** `train.py` reseed RNG trước
  khi khởi tạo từng mô hình, nên `E^(0)` giống nhau giữa LightGCN và
  PPR-LightGCN. Chênh lệch hiệu năng đo được chỉ do propagation, không phải
  do "may rủi khởi tạo".

- **L2 chỉ trên các dòng `E^(0)` đụng đến trong batch.** Theo đúng paper
  LightGCN gốc, không phải toàn bộ ma trận embedding.

- **`Ã` là `torch.sparse_coo_tensor` coalesce sẵn.** Mỗi bước lan truyền là
  một `torch.sparse.mm` với chi phí `O(|E|·d)`.

- **Negative sampling vectorized.** Dùng CSR mask + rejection sampling theo
  batch; gần như luôn dừng sau 1–2 vòng.

- **Dirichlet energy.** Tính qua `||E||²_F - tr(E^⊤ Ã E)`, đo độ biến thiên
  của embedding trên đồ thị — chỉ số chính cho Q4.

- **Suy luận điểm bất động.** `PPRLightGCN.propagate_to_fixed_point` cài
  Algorithm 2 trong báo cáo, lặp đến hội tụ. Hữu ích để cache embedding
  offline khi phục vụ.


---

## 9. Khắc phục lỗi thường gặp

**`ModuleNotFoundError: No module named 'torch'`**
→ Bạn đang chạy bằng interpreter không phải venv. Vào **Run → Edit
Configurations**, kiểm tra "Python interpreter" trỏ về venv của project.

**`FileNotFoundError: ./data/ml-1m/ratings.dat`**
→ Working directory không đúng. Trong Run Configuration, đặt **Working
directory** = thư mục project, không phải thư mục chứa script.

**`UserWarning: Sparse invariant checks…`**
→ Cảnh báo PyTorch ≥ 2.0, **không phải lỗi**. Có thể bỏ qua hoặc thêm
`torch.sparse.check_sparse_tensor_invariants.enable(False)` ở đầu
`data_loader.py` nếu muốn tắt hẳn.

**RAM bị đầy khi build `Ã`**
→ ML-1M không gặp (chỉ ~10K nodes). Nếu mở rộng lên dataset lớn hơn, đảm bảo
giữ `Ã` ở dạng sparse, đừng `.to_dense()`.

**Train rất chậm trên CPU**
→ Giảm `--epochs` và `--eval_every`, hoặc thử `--batch_size 4096` nếu RAM đủ.
Cũng có thể dùng `--early_stop 5` để dừng sớm.

**PyCharm báo "Unresolved reference" cho `torch` dù chạy được**
→ PyCharm cần index lại venv. Thử **File → Invalidate Caches… → Invalidate
and Restart**.

**Mã chạy với Python ≠ 3.10**
→ Code dùng `from __future__ import annotations` nên type hints kiểu
`dict[int, set[int]]` vẫn ổn từ Python 3.9 trở lên. Tuy nhiên đề bài là
Python 3.10 — nếu gặp lỗi cú pháp ở phiên bản khác, hãy đảm bảo
PyCharm thực sự dùng 3.10 (xem góc dưới phải PyCharm hiển thị phiên bản).


---

## 10. Kế hoạch thực nghiệm gợi ý (báo cáo §8)

Thứ tự logic để hoàn thiện báo cáo thực nghiệm:

1. `train.py --n_layers 3 --alpha 0.1` → **Q1** (số chính: PPR vs LightGCN).
2. `train.py --n_layers 1 --alpha 0.15` → **Q2** (PPR ở K=1).
3. `sweep.py` → **Q3** (chọn α tối ưu, vẽ heatmap K × α).
4. `train.py --n_layers 4 --log_dirichlet` cho cả hai model → **Q4**
   (so sánh Dirichlet energy theo epoch).
5. (tuỳ chọn) `train.py --model ppr --learnable_alpha` → **Ablation B**
   (α học được có giúp gì không).
6. (tuỳ chọn) Cài Multi-pole filter (báo cáo §7.2) bằng cách tạo subclass
   mới của `_BaseGCN`, propagate `J` luồng song song rồi cộng có trọng số.
7. (tuỳ chọn) Tích hợp với SimGCL/LightGCL — hook là `PPRLightGCN.propagate()`.

Tất cả kết quả nên được lưu qua `--save_json out/<exp_name>.json` để dễ
tái tạo bảng/biểu đồ sau này.


---

## 11. Hằng số tham khảo & kỳ vọng

Trên ML-1M với cấu hình mặc định, theo các bài LightGCN-family đã công bố
(không phải số chạy thực của project này — bạn cần tự chạy để có số chính
xác):

| Mô hình         | Recall@20 (~kỳ vọng) | NDCG@20 (~kỳ vọng) |
|-----------------|----------------------|--------------------|
| LightGCN (K=3)  | 0.22 – 0.27          | 0.18 – 0.22        |
| PPR-LightGCN    | kỳ vọng ≥ baseline   | kỳ vọng ≥ baseline |

Khoảng dao động phụ thuộc cách tiền xử lý (rating threshold, k-core, tỉ lệ
split). Nếu số của bạn lệch nhiều hơn ±5%, kiểm tra lại:
- Ngưỡng rating (mặc định 4 — sách báo có khi dùng 1).
- K-core (mặc định 10).
- Tỉ lệ test (mặc định 0.2 random per user).