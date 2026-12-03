# Hướng Dẫn Vẽ Sơ Đồ Kiến Trúc Tương Tác (Paper-Style HTML + SVG)

Tài liệu này quy định chuẩn vẽ sơ đồ kiến trúc mô hình (Interactive HTML + SVG) cho các repo nghiên cứu trong `mantis` (ví dụ mẫu: `DD-CMD/dd-cmd-interactive.html`). Khi cần vẽ kiến trúc cho bất kỳ repo nào (`iris`, `MRSeg`, `TMF-Seg`, `c2seg`, `lvit`...), chỉ cần tham chiếu file này (`@DIAGRAM_README.md`).

---

## 1. Cấu trúc đầu ra & Tính năng bắt buộc

Xuất ra **1 file HTML tự chứa** (không phụ thuộc thư viện ngoài / CDN) đặt tại `<repo>/<repo>-interactive.html`, gồm:
1. **Multi-tab Architecture Views:**
   * **Tab 1 (`1. Overall Pipeline`):** Luồng tổng thể từ Input → Encoders → Decoder Stages → Refinement → Output Head.
   * **Tab 2, 3, ...:** Mỗi block phức tạp (Cross-Attention, Frequency Modulation, Memory Bank, Prompt Encoder, Diffusion Block...) phải có **tab chi tiết riêng**, và cho phép **Double-click** từ Tab 1 để nhảy thẳng vào tab đó.
2. **Inspector Panel bên phải:** Click vào bất kỳ khối nào sẽ hiển thị:
   * Vai trò của khối (ngắn gọn, dễ hiểu).
   * Tensor Shape (`Input → Output`).
   * Phép toán / công thức cốt lõi.
3. **Interactive Controls:**
   * **Step-by-Step Walkthrough** (`◀ Prev` / `Next ▶` / `Show All`) làm sáng từng giai đoạn forward pass.
   * **Zoom & Pan** (cuộn chuột + kéo nền + nút `Zoom +`, `Zoom −`, `Reset View`).
   * **Light / Dark Mode**, nút **Export SVG** (tải tab đang xem thành `.svg`) và nút **Export Draw.io** (tự động chuyển toàn bộ các tab SVG thành 1 file `.drawio` nhiều trang để mở/preview trực tiếp trên Google Drive khi cần).

---

## 2. Nguyên tắc vẽ "Atomic Blocks" (Paper-Style)

* **Không viết code lên sơ đồ:** Không dùng tên hàm/biến code (tránh `F.interpolate`, `self.norm_q`, `net/model.py#L40` trên hình).
2. **Mỗi khối là đơn vị nhỏ nhất (atomic operation) — không bỏ sót khối composite nào:**
  * **Mọi khối tổng hợp** xuất hiện trong Overall Pipeline (bao gồm Attention, Frequency Modulation, **Refinement Block**, Memory/Prompt Fusion...) đều phải có **tab chi tiết riêng** vẽ từng phép toán nhỏ nhất.
  * Tách riêng từng phép toán: `Reshape`, `Flatten`, `Bilinear Up 2×`, `Conv 3×3`, `DW Conv 3×3`, `PW Conv 1×1`, `BN + GELU`, `LayerNorm`, `PosEnc`, `Linear Proj`, `Linear Interp`, `Cross-Attn (4H)`, `Self-Attn`, `Mean Pool`, `Concat`, `2-Layer MLP`, `Sigmoid`, `Tanh`, `Split`, `2D DCT-II`, `Square (·)²`, `⊗` (element-wise multiply), `+` (residual add), `×(1+γ)`, `+β`.
  * Dùng khung nét đứt (dashed group box) nếu cần gom nhóm trực quan các khối atomic thuộc cùng một cụm (ví dụ *Local Conv Mixer*, *Adaptive Gate*), nhưng **bên trong vẫn là các khối rời nối mũi tên với nhau**.

---

## 3. Quy ước Tensor Shape

Luôn viết theo dạng dấu nhân **`×`**, **không** dùng ngoặc `(B, C, H, W)` hay dấu phẩy:

* **Feature map 2D:** `B×C×H×W` (ví dụ: `B×3×224×224`, `B×48×112×112`)
* **Feature map 3D (medical volume):** `B×C×D×H×W`
* **Chuỗi token:** `B×N×C` hoặc `B×L×768` *(ghi chú `N = H×W` hoặc `N = D×H×W`)*
* **Vector toàn cục:** `B×C`, `B×2C`
* **Gate / FiLM params:** `B×1×1`, `B×C×1×1`, `1×1×H×W`

---

## 4. Quy ước Màu sắc theo Vai trò (High-Contrast Scientific Paper Palette)

| Nhóm khối | Màu nền | Màu viền | Màu chữ | Ví dụ |
| :--- | :--- | :--- | :--- | :--- |
| **Input / Next Stage** | `#f3f4f6` | `#4b5563` | `#111827` / `#1f2937` | `Input Image`, `Clinical Text`, `Visual In`, `Text In`, `Tokens In` |
| **Output Head / Block Out** | `#0f172a` | `#1e293b` | `#ffffff` / `#cbd5e1` | `Conv 1×1 Head`, `Spatial Out`, `Modulated Out` |
| **Vision / Conv / Upsample** | `#e1ecf7` | `#24558a` | `#0d223b` / `#163252` | `Vision Backbone`, `DW Conv 3×3`, `Reshape`, `Upsample + Skip` |
| **Text / Language** | `#ede4f7` | `#523382` | `#241042` / `#351c59` | `Text Encoder`, `Linear Proj`, `Linear Interp`, `Mean Pool` (text) |
| **Attention / Frequency / FFN** | `#dff0e8` | `#1d6144` | `#092b1c` / `#12402b` | `Cross-Attn`, `2D DCT-II`, `LayerNorm`, `Linear`, `GELU` |
| **Gating / FiLM / Refine** | `#f9eed2` | `#966316` | `#3b2403` / `#543606` | `Concat`, `MLP`, `Sigmoid`, `⊗`, `+`, `×(1+γ)`, `+β`, `Hi-Res Refine` |

---

## 5. Checklist kiểm tra trước khi hoàn thành

1. Tất cả node có `onclick="selectNode('...')"` đều tồn tại trong `NODE_INFO` và `VIEW_STEPS`.
2. Không có chữ bị tràn hộp hoặc chồng lên đường mũi tên.
3. **Mũi tên đi đường vòng vuông góc (Orthogonal Routing):** Tuyệt đối không để đường nối đi xuyên qua bất kỳ box hoặc nhãn chữ nào; luôn đi vòng theo các hành lang trống giữa các hàng/cột khối.
4. Toàn bộ tensor shape trên SVG và trong Inspector đều dùng format `B×C×H×W` / `B×N×C`.

---

## 6. Prompt mẫu để gọi AI vẽ cho repo khác

> *"Đọc kiến trúc của repo `<tên_repo>` và vẽ sơ đồ tương tác HTML+SVG lưu tại `<tên_repo>/<tên_repo>-interactive.html` theo đúng chuẩn trong `@DIAGRAM_README.md`."*
