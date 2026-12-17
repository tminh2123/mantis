# PRISM v12.9 · Phân tích nhược điểm kiến trúc & nút thắt thực nghiệm

Ghi chú tổng hợp các hạn chế hiện tại của kiến trúc baseline tốt nhất **PRISM v12.9 (`v12_9_full_s2`)**, đối chiếu trực tiếp giữa mã nguồn (`models/v12_9_unet.py`, `models/encoders.py`, `models/v12_1_unet.py`) và số liệu phân rã lỗi trên Val/Test (`output/results/mosmed_prism_v12_11_s2.md`, `output/results/qata_prism_v12_11_s2.md`).

## Bối cảnh mốc hiện tại (`v12_9_full_s2`, seed 2, 224×224, no TTA)

| Tập dữ liệu (Test) | PRISM v12.9 (`gDice` / `gIoU` / `mDice` / `HD95`) | DD-CMD paper (`gDice` / `gIoU` / `HD95`) | Khoảng cách chính |
|---|---|---|---|
| **QaTa-COV19 v2** (`2,113`) | `91.71%` / `84.69%` / `85.21%` / `13.45 px` (`0` rỗng) | `91.46%` / `84.26%` / `12.76 px` | Vượt `+0.25 pp gDice`; còn dư địa giảm FP lan/tách rời để hạ HD95 |
| **MosMedData+** (`273`) | `80.43%` / `67.26%` / `73.55%` / `17.13 px` (`1` rỗng) | `81.95%` / `69.42%` / `13.94 px` | Thua `-1.52 pp gDice` và `+3.19 px HD95` |

---

## 6 nhược điểm chính của PRISM v12.9

### 1. Mất chi tiết tổn thương nhỏ quá sớm ở Encoder (`stride-4` stem + `shallow112/224` quá nông)
- **Mã nguồn**: `ConvNeXtVisionEncoder` (`models/encoders.py`) dùng patchify stem **4×4 stride 4**, nên đặc trưng sâu đầu tiên `f0` đã tụt ngay xuống **`56×56`**.
- Hai nhánh bù độ phân giải cao `shallow112` (`112×112`, 48 ch) và `shallow224` (`224×224`, 24 ch) chỉ có **1 lớp `Conv 3×3 + BN + GELU` duy nhất** (receptive field = `3×3` pixel thô), chạy tách rời backbone và chỉ được ghép muộn ở cuối decoder (`dec_d2`, `dec_d1`).
- **Hệ quả đo được (MosMed Val)**:
  - Bỏ sót **`120/149`** thành phần GT kích thước `1–10 px` (recall **`19.46%`**).
  - Bỏ sót **`49/213`** thành phần GT kích thước `11–50 px` (recall **`77.00%`**).
  - Tổng cộng mất hoàn toàn **`180`** thành phần GT và có **`6/273`** ảnh Val dự đoán rỗng (`1/273` ảnh Test rỗng).
- *(Hướng kiểm tra hiện tại: **v13.0** đưa nhánh `112×112` thành luồng song song trao đổi ngược về `28×28` và `56×56`.)*

### 2. Tầng độ phân giải cao (`56²`, `112²`, `224²`) hoàn toàn không có điều hướng text
- **Mã nguồn**: `BiFusionBlock` (`models/v12_9_unet.py`) chỉ chạy tại **`14×14`** (1 ô = `16×16 px`) và **`28×28`** (1 ô = `8×8 px`). Một tổn thương CT `20 px` trên MosMed chiếm nhỏ hơn `1` ô lưới `28×28`.
- Từ `dec_d4 (56×56)` trở lên, decoder là U-Net thuần ảnh (`BilinearConvDecoderStage`). Các skip `f0`, `skip112`, `skip224` không được lọc theo ngữ nghĩa/text, dễ bơm các cấu trúc giải phẫu có cường độ tương tự tổn thương vào mask cuối.
- **Hệ quả đo được**:
  - **MosMed Val**: **`159`** ổ FP tách rời trên **`91/273`** ảnh (`5,827 px`). Nếu xóa lý tưởng toàn bộ FP tách rời, Val HD95 giảm mạnh từ **`17.40 px → 10.71 px`** (`-6.69 px`).
  - **QaTa Val**: **`189`** ổ FP tách rời trên **`146/1,429`** ảnh (`45,113 px`); xóa lý tưởng hạ HD95 từ `14.31 px → 12.21 px`.

### 3. Lệch cân bằng Precision/Recall & co biên trên tổn thương nhỏ
- **Thực nghiệm (MosMed Val)**: `gPrec = 83.43%` nhưng `gRec = 75.54%` (chênh gần `8 pp`), trong khi lỗi sát biên **`fn_0_2 = 29,188 px`** cao gấp đôi **`fp_0_2 = 14,462 px`**.
- **Nguyên nhân kép**:
  1. `BilinearConvDecoderStage` (`models/v12_1_unet.py`) dùng nội suy bilinear cứng + 2× `Conv 3×3` làm nhòe ranh giới mảnh ở `56→112→224`.
  2. Hàm mất mát `0.5 SoftDice + 0.5 BCE` chỉ đặt ở `224×224` trên tập foreground rất thưa (`~1.15–1.58%` ở MosMed) khiến ổ `10–50 px` đóng góp gradient quá nhỏ → model học xu hướng **bảo thủ / co mask** và bỏ qua ổ nhỏ.
- **Ghi nhận từ v12.10 & v12.11**: Các can thiệp cục bộ chỉ ở cuối decoder (`skip112` gate ở v12.10, guided upsample `56→112` ở v12.11) đều không tăng được `gDice` trên MosMed vì không cứu được `fn_0_2` và ổ GT bị mất sớm hơn.

### 4. Thiếu Positional Encoding tường minh trong `BiFusionBlock`
- **Mã nguồn**: Cả hai nhánh `img_to_txt (U)` và `text_to_img (L, G)` trong `BiFusionBlock` (`models/v12_9_unet.py`) đều flatten lưới 2D thành chuỗi `[B, N, C]` mà **không cộng 2D positional embedding**.
- Model hiện nhận biết vị trí không gian (trái/phải/trên/dưới) hoàn toàn gián tiếp qua hiệu ứng biên (zero-padding) của ConvNeXt. Cách này đủ tốt trên X-quang có ổ lớn (QaTa `G28 Both-OK = 99.83%`), nhưng dễ nhầm lẫn giữa các vùng đối xứng cùng kết cấu khi tổn thương nhỏ, mờ hoặc rải rác trên lát cắt CT (MosMed).

### 5. Không có Deep Supervision & thiếu ràng buộc bề mặt / FP xa
- Toàn bộ `bi_d16`, `bi_d8`, `dec_d16`, `dec_d8`, `dec_d4` chỉ nhận gradient gián tiếp từ 1 đầu `head` duy nhất tại `224×224`.
- Không có thành phần loss hoặc cơ chế xử lý trực tiếp các đốm FP tách rời nằm xa tổn thương thật — những đốm chỉ làm tăng rất ít pixel BCE nhưng khiến **HD95 tăng đột biến**.

### 6. Text Encoder đóng băng cứng (`FrozenBiomedBERT`) thiếu adapter theo miền ảnh
- **Mã nguồn**: `FrozenBiomedBERTEncoder` (`models/encoders.py`) đóng băng toàn bộ trọng số và chỉ lấy `hidden_states[-1]`; phần chuyển đổi sang không gian thị giác trong `BiFusion` khá mỏng (`Linear 768→64` ở nhánh `L` và projection trong `MHA` ở nhánh `U`).
- Khi caption ngắn/ít biến thiên hình thái hơn hoặc cần phân biệt tinh tế mật độ mô trên lát cắt CT (MosMed), tín hiệu hướng dẫn từ biểu diễn text tĩnh yếu hơn rõ rệt so với X-quang QaTa.

---

## Tóm tắt ưu tiên cải tiến

1. **Giữ & truyền ngược chi tiết độ phân giải cao** trước khi bị nén bởi stem stride-4 và tầng sâu (giải quyết recall ổ `1–50 px` và `fn_0_2`).
2. **Kiểm soát FP tách rời ở tầng cao** để thu hẹp khoảng cách `HD95` (`17.13` vs `13.94 px` trên MosMed, `13.45` vs `12.76 px` trên QaTa) mà không đánh đổi recall như gate cứng của v12.10.
3. **Cân bằng gradient cho tổn thương nhỏ & biên** (cải thiện khoảng lệch `gPrec 83.4%` vs `gRec 75.5%` trên MosMed và giảm số ảnh dự đoán rỗng).
