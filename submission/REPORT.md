# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: OceanPark - 1 Người(Trần Việt Thịnh - 2A202603661) · Máy: Intel Core i5-11300H, 8 GB RAM, NVIDIA GeForce GTX 1650 4 GB VRAM (Vulkan) · Engine + phiên bản: llama.cpp b13070 (llama-server, Windows Vulkan)
Model: Qwen3-1.7B (máy 8 GB RAM nên dùng `--tier 8gb` thay cho Qwen3-8B của đề) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng `llama-server` (`llama.cpp b13070`, backend Vulkan trên GeForce GTX 1650) với **`Qwen3-1.7B-Q4_K_M.gguf`**, **`-np 1`** (`-c 4096`), và bố cục prompt **Layout A** (đặt khối system + 18 tool cố định ở đầu, timestamp và câu hỏi ở cuối). Dưới SLO đã ghi trước (`TTFT p95 ≤ 2 s`, `ITL ≤ 100 ms`), cấu hình `-np 1` đạt knee **1.2 req/s** (goodput tối đa **1.15 req/s**, ITL p50 ổn định **15 ms**), vượt xa `-np 2` và `-np 4` (cùng tụt về `0.2 req/s` do áp lực VRAM 4 GB). Bản `Qwen3-1.7B-Q4_K_M` **qua gate** ở cả Cửa 1 lẫn Cửa 3 (`mean KLD = 0.0277`, `top-1 = 85.1 %`, `VN = 20/30`), đồng thời tăng tốc decode thêm ~63 % so với `Q8_0`.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | `Qwen3-1.7B-Q4_K_M.gguf` | `results/quant.json` |
| Số slot (-np) | `1` | `results/sweep.json` |
| Knee dưới SLO (req/s) | `1.2` | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức dùng cho attention chuẩn (GQA): `bytes/token = 2 × layers × kv_heads × head_dim × bytes_per_element` (với FP16 là 2 byte/phần tử). Kết quả tính cho 5 config Qwen3: `Qwen3-0.6B` và `Qwen3-1.7B` = **114.688 B/token** (28 × 8 × 128, tức 448,00 MiB ở `-c 4096`); `Qwen3-4B` và `Qwen3-8B` = **147.456 B/token** (36 × 8 × 128, 576,00 MiB); `Qwen3-14B` = **163.840 B/token** (40 × 8 × 128, 640,00 MiB).

Đối chiếu trực tiếp với `llama-server` (`Qwen3-1.7B-Q4_K_M.gguf`, `-c 4096`, `-v`):
- KV `f16`: tính **448,00 MiB**, server cấp phát **448,0 MiB** (lệch **+0,00 %**).
- KV `q8_0` (`-fa on`): tính **238,00 MiB**, server cấp phát **238,0 MiB** (lệch **+0,00 %**, mỗi block 32 phần tử Q8_0 tốn 34 byte gồm 32 byte int8 + 2 byte scale fp16).

Hai số khớp tuyệt đối (lệch 0 %) vì Qwen3 dùng GQA chuẩn trên toàn bộ các layer, không có sliding window hay layer tuyến tính/MLA.

## 2 · Thứ tự prompt

Dự đoán trước khi đo: Layout A (giữ khối system + 18 tool cố định ở đầu) sẽ tái sử dụng được phần lớn prefix cache nên TTFT rất thấp; Layout B (đặt timestamp thay đổi lên đầu) làm hỏng prefix match ngay từ đầu nên phải prefill lại gần như toàn bộ ~3k token và chậm hơn A nhiều lần. Dự đoán `--cache-reuse 256` sẽ không cứu được B vì token timestamp mới ở đầu chặn vòng khớp cache.

Kết quả đo (20 lượt mỗi biến thể, `-np 1`, `Qwen3-1.7B-Q4_K_M.gguf`):
- **A (`--cache-reuse 0`):** TTFT trung vị **188 ms**, `cache_n` trung vị **2.990**, `prompt_n` trung vị **42** (tái sử dụng ~98,6 % prefix).
- **B (`--cache-reuse 0`):** TTFT trung vị **5.673 ms**, `cache_n` trung vị **14**, `prompt_n` trung vị **3.018** (chậm hơn A khoảng **30,2 lần**).
- **B (`--cache-reuse 256`):** TTFT trung vị **5.621 ms**, `cache_n` trung vị **14**, `prompt_n` trung vị **3.018** (chậm hơn A khoảng **29,9 lần**, hầu như không cải thiện).

Kết quả khớp hoàn toàn với dự đoán: đặt timestamp thay đổi ở đầu phá vỡ prefix cache ngay sau 14 token đầu tiên, buộc server phải prefill lại 3.018 token mỗi lượt. Cơ chế `--cache-reuse 256` trong `llama-server` chỉ bỏ qua token thừa trong cache (ví dụ khi cắt bớt lịch sử hội thoại), không bỏ qua token mới bị thay đổi trong prompt, nên không cứu được Layout B.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): `mean KLD ≤ 0,05`; `trùng token đầu (top-1) ≥ 85 %`; `tụt điểm tiếng Việt ≤ 5 điểm %`. Lý do: giữ phân phối đầu ra gần bản gốc và chấp nhận sai lệch tối đa 1–2/30 câu trên tác vụ vận hành tiếng Việt. *(Dùng chính `Qwen3-1.7B-Q8_0.gguf` làm base logits 8 chunk × 512 token do chưa có file base logits 16-bit của `1.7B`).*

| Bản quant | Kích thước (GiB) | `tg128` (t/s, ×5) | `pp512` (t/s, ×5) | Mean KLD | Top-1 % | VN (/30) | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-1.7B-Q4_K_M` | 1.03 | 85.1 ± 2.2 | 690 | 0.0277 | 85.1 | 20 (66.7 %) | **QUA** |
| `Qwen3-1.7B-Q8_0` | 1.71 | 52.3 ± 0.8 | 734 | 0.0000 | 100.0 | 21 (70.0 %) | **QUA** |

**Nhận xét:** Quant từ `Q8_0` xuống `Q4_K_M` tăng tốc rõ rệt pha **decode** (`52,3 → 85,1 t/s`, nhanh hơn ~63 %, vì decode bị nghẽn băng thông VRAM nên giảm dung lượng trọng số giúp đọc nhanh hơn), nhưng **không tăng tốc pha prefill** (`734 → 690 t/s`, thậm chí giảm nhẹ ~6 % do prefill bị nghẽn tính toán và tốn chi phí dequantize). Cả hai bản đều **qua gate** (`Q4_K_M` đạt `KLD = 0,0277 ≤ 0,05`, `top-1 = 85,1 % ≥ 85 %`, tụt `3,3 điểm %` trên 30 câu tiếng Việt ≤ 5 điểm %), nên chọn `Qwen3-1.7B-Q4_K_M` để chạy tiếp Bước 4.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Đo open-loop Poisson (20 request/mức, cùng seed 22 cho mọi mức, `--n-predict 32`, `ignore_eos`, prefix chung đã warm-up sẵn trên mọi slot, `-c = 4096 × -np`) với `Qwen3-1.7B-Q4_K_M.gguf` trên các mức rate `0.2, 0.35, 0.5, 0.75, 1.0, 1.2, 1.5, 1.9 req/s`:

| `-np` | `-c` | 1 req một mình (TTFT / e2e) | Knee (req/s) | Goodput max (req/s) | ITL p50 (ms) | p95 TTFT tại `0.5 req/s` |
|---:|---:|---|---:|---:|---:|---:|
| **1** | 4096 | 0.19 s / 0.65 s | **1.2** | **1.15** | **15** (ổn định mọi mức) | 1.32 s |
| **2** | 8192 | 0.49 s / 0.97 s | 0.2 | 0.24 | 16 → 25 | 9.68 s |
| **4** | 16384 | 1.16 s / 2.26 s | 0.2 | 0.19 | 47 → 89 | 18.04 s |

**Phân tích:**
- Ở **`-np 1`**, p95 TTFT tăng đều từ `0.89 s` (`0.2/s`) đến `1.68 s` (`1.2/s`, đạt **knee = 1.2 req/s**), rồi vượt SLO 2 s ở mức `1.5/s` (`2.11 s`) và `1.9/s` (`3.55 s`); ITL p50 giữ nguyên **15 ms** vì không phải chia băng thông decode giữa nhiều slot.
- Khi tăng lên **`-np 2`** và **`-np 4`**, tổng KV cache nhân đôi (`896 MiB`) và nhân bốn (`1.792 MiB`) cộng thêm trọng số (`1.03 GiB`) và bộ đệm tính toán vượt/sát ngưỡng 3,6 GiB VRAM trống của GTX 1650 (4 GB). Hệ quả là ngay cả 1 request chạy một mình cũng chậm từ `0.65 s` lên `0.97 s` (`-np 2`) và `2.26 s` (`-np 4`); ITL p50 xấu đi từ `15 ms` lên `16–25 ms` (`-np 2`) và `47–89 ms` (`-np 4`, tiệm cận ngưỡng SLO 100 ms). Đường `-np 4` dừng sớm sau 3 mức (`0.2, 0.35, 0.5/s`) vì ở `0.5/s` p95 TTFT đã vỡ lên `18.04 s` (> 8× SLO). Vì vậy trên GPU 4 GB VRAM, thêm slot không tăng thông lượng mà làm giảm mạnh cả knee lẫn độ trễ từng token.

![Knee](../results/sweep.svg)

## Giới hạn

- **Cỡ model nhỏ hơn đề:** Máy chỉ có 8 GB RAM và 4 GB VRAM (GTX 1650) nên sử dụng `Qwen3-1.7B` (`--tier 8gb`) thay vì `Qwen3-8B` của đề; với `8B` thời gian xử lý mỗi request dài hơn nhiều và knee sẽ thấp hơn đáng kể.
- **Base logits KLD ở Bước 3:** Dùng chính `Qwen3-1.7B-Q8_0.gguf` làm base logits (8 chunk × 512 token) thay cho bản BF16 16-bit do không có file `.kld` 16-bit cho `1.7B`; do đó KLD của `Q8_0` bằng 0 theo định nghĩa và KLD của `Q4_K_M` là độ lệch so với `Q8_0` chứ không phải BF16.
- **Cỡ mẫu đánh giá nhỏ:** Tập KLD chỉ 8 chunk × 512 token trên văn bản LogiX synthetic; bộ đánh giá tiếng Việt chỉ gồm 30 câu (chênh lệch ±1 câu tương đương ±3,3 điểm %, chưa đủ tách biệt sai số nhỏ); chưa đo Cửa 2 (needle-in-a-haystack ở context dài).
- **Cỡ mẫu sweep & phần cứng:** Mỗi mức rate trong Bước 4 chỉ chạy 20 request (p95 là giá trị lớn thứ 19 nên dễ có nhiễu thống kê), độ dài output cố định 32 token với prefix dùng chung; `-np 4` dừng sau 3 mức rate do đã vỡ SLO nghiêm trọng (`18.04 s` ở `0.5 req/s`). Ngoài ra quá trình đo chạy trên laptop Windows có các tiến trình nền và giới hạn tản nhiệt.
