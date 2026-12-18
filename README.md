# readam-lab

Mô phỏng đồ chơi của **ReAdam: Reformulating Adam for Low-bit
Quantization** ([arXiv:2612.29311](https://arxiv.org/abs/2612.29311),
nộp 17/12/2026): thay vì lượng tử hoá moment thô `(M, V)` của Adam —
không bị chặn, nhiều outlier — ReAdam đổi tọa độ state thành
`(S, U)` với `S = sqrt(Vhat)` là thang gradient và
`U = Mhat / S` là update hiệu dụng (bị chặn, bất biến theo thang
gradient). `U` được lượng tử hoá 4-bit trên các mức cố định trong
`[-1, 1]` (nửa mức biên độ log-spaced trong `[eps, 0.1]`, nửa linear
trong `[0.1, 1]`) với stochastic rounding; `S^2` được nén bằng
Adafactor (EMA hàng/cột, tái tạo hạng-1). Bài báo báo ngang các
low-bit optimizer hiện có trên text/speech/vision và giảm thêm 5,3%
tương đối bộ nhớ state so với baseline 4-bit tốt nhất (số tác giả
công bố, chưa tái lập nguyên trạng — repo này kiểm chứng cơ chế bằng
bài toán bậc hai ma trận tổng hợp riêng).

*English summary: matrix quadratic with structured gradient-noise
scales (factored / iid / block / row / flat); exact (U, S) recurrence
vs Adam, U quantization (hybrid vs linear levels, stochastic vs
deterministic rounding, clip range, bits), Adafactor-factored scale,
raw blockwise-quantized (M, V) baselines (linear / log-V / dynamic
levels) and an LPMM-Adafactor-like hybrid; beta regimes, sparsity,
mid-training scale shifts, code entropy, and analytic state-byte
accounting.*

## Mô hình

- `f(W) = ½ mean((W−W*)²)`, `W` 32×32, gradient
  `G = (W−W*) + noise·σ⊙ξ`, `σ` là thang nhiễu từng tọa độ với cấu
  trúc chọn được: `factored` (hàng×cột, mặc định), `iid`, `block`
  8×8, `row`, `flat`; độ trải lognormal `spread=1` mặc định.
  Mọi phương pháp dùng chung luồng gradient theo seed, lr=0,03,
  600 bước, loss trung bình 50 bước cuối, 3 seed.
- ReAdam đúng thuật toán bài báo: update dùng `U_t` **trước** lượng
  tử hoá, bản lượng tử hoá mới là state mang sang bước sau; `S_{t-1}`
  tái tạo từ EMA hàng/cột của `G²`.
- Đối chứng: Adam fp32; `readam_fp` (tọa độ (U,S) không nén);
  ablation chỉ nén S / chỉ lượng tử hoá U; rounding deterministic;
  mức linear; `raw_*` lượng tử hoá blockwise (M, V) 64 phần tử/block
  (linear absmax / V log / mức hybrid kiểu dynamic quantization);
  `lpmm_af` = M blockwise + V factored kiểu LPMM-Adafactor.

## Phát hiện chính (benchmark 14 bảng, ~117 giây)

- **Tương đương chính xác, và trần lý thuyết của U rất lỏng**:
  `readam_fp` khớp Adam tới mọi chữ số in ra ở mọi cặp β thử.
  `|U|max ≈ 1,00–1,02` trong khi cận Cauchy ở β=(0,9; 0,999) là
  7,27 — clip `[-1, 1]` gần như không bao giờ cắn trong chế độ
  chuẩn (tỉ lệ `|U|>1` ở nửa sau ≈ 0). Nhưng khi `β1² ≥ β2`
  (0,99; 0,9) cận mất hẳn, `|U|max=2,65` và ReAdam 4-bit sụp
  0,346 vs Adam 0,0113 — clip biến thành trần update cứng.
- **Toàn bộ cái giá nằm ở lượng tử hoá U, nén S gần như miễn phí**:
  chỉ nén S (U exact) loss 0,00800 ≈ Adam 0,00798 dù sai số log của
  S tái tạo là 0,221; chỉ lượng tử hoá U (S exact) 0,01209 ≈ ReAdam
  đầy đủ 0,01222. Sai số thang tự triệt tiêu một phần qua tỉ số
  `Z = G/S`, còn sai số U đi thẳng vào update mang theo.
- **Cấu trúc thang quyết định ai thắng**: σ factored/row/flat thì
  ReAdam thắng hoặc ngang ở ít bit hơn hẳn; σ `iid`/`block` (S tái
  tạo sai số log 1,33/0,85) thì `raw_logv` thắng ReAdam
  (0,0164 vs 0,0190 ở iid) — nhưng raw dùng 9 bit/param state so
  với ~4,1 của ReAdam ở ma trận lớn. `lpmm_af` sụp nặng nhất ở iid
  (0,0357): M lượng tử hoá blockwise chia cho S factored sai cho
  update phình `|U|max ≈ 7–23`.
- **Moment thô chết vì sàn của V, không phải vì độ phân giải**:
  `raw_linear` và `raw_dyn` phân kỳ ở mọi bit ≤ 4 (loss 10²–10⁶)
  vì tọa độ V nhỏ bị lượng tử hoá về ~0 rồi `M/sqrt(V)` nổ.
  `raw_logv` (sàn log `1e-4·absmax`) sống được và là baseline raw
  tốt nhất (4-bit deterministic 0,0109, vẫn thua ReAdam
  deterministic 0,0100 dù gấp đôi bit state).
- **Stochastic rounding chỉ cần ở bit rất thấp**: ở 2-bit
  deterministic sụp 26,2 vs stochastic 0,058 (stagnation: tỉ lệ đổi
  code 0,155 vs 0,322, khớp cảnh báo bài báo); ở 3-bit stochastic
  còn thắng nhẹ; ở 4–5 bit deterministic **thắng** stochastic
  (0,0100 vs 0,0122 ở 4-bit) vì update dùng U trước lượng tử hoá
  nên nhiễu rounding chỉ cộng phương sai vào state mang theo.
- **Clip hẹp hơn [-1,1] tốt hơn ở cùng lr — nhưng là shrinkage**:
  clip 0,5 cho 0,0087 vs clip 1,0 cho 0,0122 (4-bit), clip 2/4 tệ
  dần 0,017/0,031. Kiểm chứng theo lr: clip 0,5 thắng clip 1,0 ở
  mọi lr thử, nhưng Adam chỉnh lr xuống 0,02 đạt 0,0063 — clip hẹp
  chủ yếu là giảm lr hiệu dụng + giảm phương sai lượng tử hoá,
  không phải bữa trưa miễn phí.
- **β1 nhỏ tha thứ lượng tử hoá U**: ReAdam 4-bit so Adam —
  β1=0,8: 0,0088 vs 0,0080; β1=0,9: 0,0122 vs 0,0080;
  β1=0,95: 0,0210 vs 0,0078. Hệ số mang lỗi `(1−a_t)` càng gần 1
  thì lỗi code càng sống lâu. β2 (0,9–0,999) gần như không đổi
  khoảng cách.
- **Clip là bảo hiểm khi thang nhảy / gradient thưa**: thang nhiễu
  ×100 giữa chừng, ReAdam 0,265 **thắng** Adam 0,328 (clip chặn
  update phình, `f>1` 0,032 vs 0,047) còn raw_logv 0,501;
  gradient giữ 2% tọa độ, ReAdam 0,0857 thắng Adam 0,0908.
  Ngược lại eps quá lớn so thang gradient (gscale 1e-6, eps 1e-4)
  làm cả hai sụp ~0,3 — bất biến thang chỉ đúng khi eps ≪ S.
- **Mức hybrid không thắng mức linear ở 4-bit trong đồ chơi này**
  (0,0122 vs 0,0113; hybrid chỉ thắng ở 2–3 bit): nửa số mức dành
  cho `[eps, 0.1]` là lãng phí khi U tập trung quanh 0,1–1.
  Entropy code U ở 4-bit là 2,92 bit, mức đông nhất chiếm 21% —
  mã hoá biến thiên dài (Huffman) về lý thuyết cắt thêm ~27% nữa,
  đúng hướng hạn chế bài báo tự nêu.
- **Kế toán bit**: state bit/param ở 1024×1024 — Adam fp32 64,
  raw 4+4 blockwise 9,00, lpmm_af 4,56, ReAdam 4,06 (tiết kiệm
  ~11% so lpmm_af trong mô hình này; bài báo 5,3% trên model thật
  gồm cả tensor 1-D). Ở 32×32 chi phí factored đội ReAdam lên
  6,00 — lợi thế chỉ có ở ma trận đủ lớn. Block nhỏ cứu raw
  (block 8: 0,0093) nhưng đội scale overhead lên 16 bit/param.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 20 test
python3 benchmarks/bench_readam.py         # 14 bảng, ~2 phút
```

## Giới hạn

Bài toán bậc hai đường chéo + nhiễu Gaussian; không có weight decay,
lr schedule, hay tương tác giữa các layer. Baseline raw là bản
blockwise tự dựng (không phải DTQ/LPMM nguyên bản); số liệu chỉ so
sánh cơ chế trong cùng đồ chơi, không khẳng định về model thật.
Hướng tiếp: MLP hai lớp, mức U thích ứng theo phân phối đo được,
Huffman/entropy coding cho code U, phân bổ bit theo layer.
