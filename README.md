# Học có Teacher theo CTDE cho MAgent Battle-Zones: LOMAQ-T và PPO-T

**Môn học:** Tác tử thông minh và Robot  
**Thành viên:** Vũ Thị Kim Chi (23021489), Nguyễn Đoàn Hoài Thương (23021733), Lò Châu Minh (23021627)

Kho lưu trữ này chứa mã nguồn, hai notebook huấn luyện nộp bài, các trọng số mô hình đã huấn luyện, log thực nghiệm và kịch bản đánh giá đi kèm báo cáo *"Học có teacher theo CTDE: kết hợp bot nhìn toàn cục với học tăng cường đa tác tử cho MAgent Battle-Zones"*.

---

## 1. Cấu trúc thư mục

| Đường dẫn | Mô tả |
|---|---|
| `notebooks/` | Hai notebook nộp chính thức: `value_based_LOMAQ-T.ipynb` (value-based) và `policy_based_PPO-T.ipynb` (policy-based). |
| `policies/` | Các tệp trọng số TorchScript (`.pt`) tương thích trực tiếp với `load_policy()` và `evaluate()` của starter kit, gồm 3 lượt seed chính, các mô hình ablation, checkpoint 147k bước và tập đối thủ cố định. |
| `bzmarl/` | Gói Python dùng cho đánh giá, benchmark, bot teacher (`strong_bot.py`) và mã nguồn phát triển giai đoạn trước khi thống nhất giao thức. |
| `scripts/` | Các kịch bản đánh giá đối kháng (`benchmark.py`, `panel_eval.py`) và tổng hợp bảng biểu (`make_tables.py`). |
| `results/` | Dữ liệu thô từ các lần chạy chính (`main/`), ablation (`ablation/`) và ma trận đối kháng (`eval/eval_rows.jsonl`). |
| `reports/` | Bảng kết quả tổng hợp từ dữ liệu thô (`tables.md`, `tables.json`). |
| `tests/` | Bộ kiểm tra tính nhất quán của gói nộp (`test_package.py`). |
| `archive/` | Các notebook lưu trữ từ giai đoạn phát triển trước khi thống nhất giao thức (`notebooks_pre_unified/`). |

---

## 2. Hai notebook nộp và tái lập huấn luyện

Hai notebook trong `notebooks/` dùng chung **giao thức** (môi trường, phần thưởng, bot teacher, lịch đối thủ, chọn checkpoint, xuất mô hình và `evaluate()` chính thức) và chỉ khác nhau ở 6 ô thuật toán (tiêu đề, kiến trúc mạng, hàm cập nhật, hai vòng huấn luyện và ghi chú Subtask B). Tính nhất quán này được kiểm tra tự động bởi `tests/test_package.py`.

### Chạy trên Kaggle
1. Tải lên notebook trong `notebooks/` lên Kaggle.
2. Gắn dataset `kimanh2002/battle-zones` và model `kimanh2002/base-policy`.
3. Chọn **GPU T4**, bật **Save & Run All** (tổng thời gian huấn luyện giới hạn $\le 60$ phút: 13 phút cho `easy`, 42 phút cho `hard`, thời gian dư từ `easy` tự chuyển sang `hard`).

### Cấu hình thực nghiệm (Mục 4 trong notebook)

Mặc định hai notebook được đặt đúng theo lượt nộp chính thức (`RUN_SEED_INDEX = 0`, `ABLATION = "none"`):

| Biến cấu hình | Giá trị mặc định | Các giá trị khác |
|---|---|---|
| `RUN_SEED_INDEX` | `0` — cặp seed `(easy, hard) = (321, 457)` | `1`: `(322, 458)`; `2`: `(323, 459)` (3 lượt độc lập trong báo cáo) |
| `ABLATION` | `"none"` — cấu hình nộp đầy đủ | `"no_online"` (bỏ nhãn teacher trực tuyến)<br>`"no_rl"` (chỉ BC + DAgger)<br>`"no_teacher"` (RL thuần)<br>`"easy_no_teacher"` (bỏ teacher trên `easy`) |

Đầu ra của mỗi lần chạy gồm `{lomaq|mappo}_easy.pt`, `{lomaq|mappo}_hard.pt` (tệp `hard` dùng chung cho Subtask A và Subtask B), `results_A.json`, `training_stats.json`, `learning_progress.jsonl` và biểu đồ đường cong huấn luyện.

---

## 3. Quy trình chọn mô hình nộp cho Subtask B

Do không có tập baseline ẩn của Subtask B, mô hình đề cử được lựa chọn qua ba bước (Mục V-B trong báo cáo):

1. **Chọn họ thuật toán:** Trên tập đối thủ gồm `base`, `MAPPO-RL`, `LOMAQ-PFSP`, `LOMAQ-Bot`, bot teacher và họ còn lại (50 ván/cặp trên `hard`, cầm đỏ), `PPO-T` đạt $S = 0{,}91 \pm 0{,}01$, vượt trội so với `LOMAQ-T` ($S = 0{,}57 \pm 0{,}07$).
2. **Chọn lượt chạy bằng đấu vòng tròn:** Ba lượt `PPO-T` đạt điểm trung bình sát nhau trên tập đối thủ ($0{,}90$; $0{,}91$; $0{,}92$), nên được cho đấu vòng tròn trực tiếp hai chiều (50 ván mỗi chiều). Lượt `(321, 457)` (`policies/ppot_s1_hard.pt`) đứng đầu với $S$ trung bình hai chiều là $0{,}73$.
3. **Chọn checkpoint và kiểm tra tái lập:** Trong lượt `(321, 457)`, bước chọn checkpoint giữ bản cuối ở `213 020` bước. Đây là lượt mặc định (`RUN_SEED_INDEX = 0`) của notebook nộp và là tệp đề cử cho Subtask B.

---

## 4. Sử dụng mô hình đã huấn luyện

Các tệp `.pt` trong `policies/` ở định dạng TorchScript `(N, 13, 13, 7) -> (N, 21)` logits, chỉ sử dụng quan sát cục bộ và có thể nạp trực tiếp bằng `load_policy()` của starter kit hoặc qua `bzmarl.agent.load_agent`:

```python
from bzmarl.agent import load_agent

red  = load_agent("policies/ppot_s1_hard.pt")        # mô hình nộp (lượt 321, 457)
blue = load_agent("policies/lomaqt_s1_hard.pt@1.0")  # ghi đè nhiệt độ lấy mẫu T (0 = greedy)
bot  = load_agent("teacher")                         # bot teacher nhìn toàn cục (chỉ dùng khi huấn luyện/đánh giá)
actions = red.act(obs)
```

| Nhóm tệp trong `policies/` | Mô tả |
|---|---|
| `{lomaqt,ppot}_s{1,2,3}_{easy,hard}.pt` | 6 cặp mô hình chính tương ứng 3 cặp seed `s1: (321, 457)`, `s2: (322, 458)`, `s3: (323, 459)`. |
| `ablation/ppot_abl_*.pt` | Các biến thể ablation của `PPO-T` trên seed `(321, 457)` (`no_online`, `no_rl`, `no_teacher`). |
| `checkpoints_147k/ppot_s{1,2,3}_step147456.pt` | Checkpoint `PPO-T` tại `147 456` bước `hard` để đối chiếu cùng số bước với `LOMAQ-T` (Mục VII-E). |
| `opponents/{mappo_rl,lomaq_pfsp,lomaq_bot}.pt` | Các mô hình cố định từ quá trình phát triển dùng làm đối thủ đánh giá. |

*Lưu ý:* Bot teacher (`bzmarl/strong_bot.py`) đọc trạng thái toàn cục nên chỉ dùng trong lúc huấn luyện và đánh giá nội bộ qua `bzmarl.common.evaluate_with_bots`. `base_policy` thuộc starter kit của môn học nên không được đính kèm trong thư mục này.

---

## 5. Đánh giá, tổng hợp bảng và kiểm thử

### Cài đặt môi trường cục bộ (tùy chọn, dùng khi chạy benchmark ngoài Kaggle)
```bash
pip install -r requirements.txt
pip install <duong_dan_toi_battle_zones>   # yêu cầu Linux hoặc trình biên dịch g++ để build engine
```

### Chạy đánh giá đối kháng
```bash
# Đấu vòng tròn đổi màu (50 ván/cặp, seed chính thức)
python scripts/benchmark.py --agents policies/ppot_s1_hard.pt policies/lomaqt_s1_hard.pt \
       --opponents teacher base=path/base_policy_hard.pt --episodes 50 --jobs 4

# Giả lập Subtask B: tệp đề cử cầm đỏ đấu với một thư mục baseline
python scripts/benchmark.py --agents policies/ppot_s1_hard.pt --opponents "baselines/*.pt" --red-only --jobs 4

# Tái lập toàn bộ kế hoạch đánh giá trong báo cáo (ghi vào results/eval/eval_rows.jsonl, hỗ trợ chạy tiếp)
python scripts/panel_eval.py --plan all --base path/base_policy_hard.pt --jobs 4
```

### Tổng hợp bảng biểu và chạy kiểm thử
```bash
python scripts/make_tables.py   # sinh lại reports/tables.md và reports/tables.json từ results/
python tests/test_package.py    # kiểm tra cấu trúc notebook, cú pháp và khớp số liệu (không cần GPU)
```

| Bảng / Mục trong báo cáo | Nguồn dữ liệu trong `results/` | Cách sinh |
|---|---|---|
| Bảng IV (Subtask A, 3 lượt) | `main/*/results_A.json` | Notebook nộp (`RUN_SEED_INDEX` = `0, 1, 2`) |
| Bảng V (So sánh hai họ) | `main/*/training_stats.json`, `eval/eval_rows.jsonl` | Notebook nộp và `panel_eval.py --plan h2h` |
| Bảng VI (Đấu vòng tròn PPO-T) | `eval/eval_rows.jsonl` (nhóm `rr`) | `panel_eval.py --plan rr` |
| Bảng VIII, IX, X (Ablation) | `ablation/*/results_A.json`, `eval/eval_rows.jsonl` | Notebook nộp với biến `ABLATION` và `panel_eval.py --plan abl` |
| Bảng XI (Quét nhiệt độ thực thi) | `eval/eval_rows.jsonl` (nhóm `temp`) | `panel_eval.py --plan temp` |
| Mục VII-E (So cùng số bước 147k) | `eval/eval_rows.jsonl` (nhóm `p147`) | `panel_eval.py --plan p147` |

Mọi giá trị `mean ± std` được tính theo độ lệch chuẩn mẫu (`ddof = 1`) qua 3 lần chạy. Các số liệu phát triển trước khi thống nhất giao thức được tổng hợp trong Mục VI và Phụ lục (Bảng XVI, XVII) của báo cáo; mã nguồn tham khảo tương ứng nằm trong `bzmarl/` và `archive/notebooks_pre_unified/`.
