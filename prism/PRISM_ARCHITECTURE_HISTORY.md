# Lịch sử kiến trúc PRISM từ v1 đến v13.3

PRISM phân đoạn tổn thương phổi từ ảnh 2D và caption lâm sàng. Các phiên bản đã kiểm chứng bốn câu hỏi cốt lõi: (1) Caption có giúp định vị đúng ổ không? (2) Ảnh và text nên tương tác theo chiều nào và đặt ở tầng nào trong decoder? (3) Có giữ được tính tổng quát cho văn bản lâm sàng tự do (không dùng regex/parser theo template) không? (4) Thay đổi đó có cải thiện `gDice`, `mDice` và `HD95` trên dữ liệu chưa thấy không?

**Mốc hiện tại (cập nhật 16/12/2026).** Tổng hợp sau toàn bộ chuỗi **v12.9 → v13.3 (`seed=2`, không TTA, `logit > 0`, không regex parser)**:
- **QaTa-COV19 v2 Test (`2.113` ảnh):** Đã **vượt DD-CMD paper** (`91,46% gDice`, `84,26% gIoU`, `12,76 px HD95`) ở cả 3 trụ cột chính:
  - **PRISM v13.0-C (`pre`):** kỷ lục `gDice = 91,93%`, `gIoU = 85,06%`, `HD95 = 12,67 px` (`mDice = 85,56%`, `BF1 = 77,80%`, `1` rỗng).
  - **PRISM v13.3-D (`full`):** kỷ lục `mDice = 85,68%`, `mIoU = 77,56%`, `BF1@2px = 78,39%` (`gDice = 91,85%`, `gIoU = 84,94%`, `HD95 = 13,24 px`, `0` rỗng).
- **MosMedData+ Test (`273` ảnh):** Vẫn là nút thắt chính so với DD-CMD paper (`81,95% gDice`, `69,42% gIoU`, `13,94 px HD95`):
  - **Cân bằng nhất:** **PRISM v12.9 (`v12_9_full_s2`)** giữ kỷ lục `mDice = 73,55%`, `BF1 = 85,13%` (`gDice = 80,43%`, `gIoU = 67,26%`, `HD95 = 17,13 px`, `1` rỗng); **PRISM v13.0-C (`pre`)** đạt `gDice = 80,53%` (`0` rỗng, nhưng `HD95 = 18,26 px`).
  - **HD95 thấp nhất:** **PRISM v13.3-D (`full`)** đạt `15,94 px` (`2` rỗng) và **PRISM v13.1 (Stem 6×6)** đạt `16,14 px` (`1` rỗng, `-0,98 px` paired so với v12.9), song cả v13.1, v13.2 và v13.3 đều giảm `gDice` (`79,51%–80,06%`) so với `v12.9`. [Tổng hợp kết quả](README.md) · [Phân tích nhược điểm v12.9](V12_9_LIMITATIONS.md) · [Quy ước HD95](../AGENTS.md)

## Lộ trình tiến hóa & tư duy thiết kế (v1 → v13.3)

Quá trình phát triển PRISM trải qua **6 giai đoạn rõ rệt**, mỗi giai đoạn giải quyết trực tiếp nút thắt phát hiện từ giai đoạn trước:

1. **Giai đoạn 1 · Dual-Domain nặng & Chuẩn hóa huấn luyện (v1 → v3):** Khởi điểm với khung nặng (`53,24M` trainable) gồm cross-attention hai chiều + nhánh DCT 3 dải + FiLM + deep supervision + InfoNCE. Cải tiến EMA, augmentation và chọn checkpoint đưa QaTa Test lên `85,09% mDice` và MosMed Test lên `71,75% mDice`, nhưng `Correct Swap` trên cặp trái/phải chỉ đạt `16/592`.
2. **Giai đoạn 2 · Định vị ổ theo bên & Seed propagation (v4 → v6):** Bổ sung truy vấn từng bên và giám sát vùng đẩy `Correct Swap` lên `584/592` (`v4`) và `592/592` (`v6` dùng seed GT), nhưng kèm đánh đổi tụt `Full Test Dice` (`84,83%` ở v4, `80,25–80,94%` ở v6) và tăng độ phức tạp.
3. **Giai đoạn 3 · Router đa nhánh & Gate thích ứng (v7 → v11.1):** Thử rút gọn decoder bằng router 3 adapter (`35,0–35,4M` trainable), bản đồ vùng aux (`v8`), tinh chỉnh logit (`v9`), gate theo vị trí (`v10`), và sàng lọc 16 cấu hình (`v10.x`). Kết quả cho thấy **đưa text vào encoder/skip (`Bit8`) là thành phần sinh lợi nhất**, trong khi nền router luôn thua U-Net chuẩn ~2 pp dù gate `P8` đạt `99,83% Both-OK` (`v11.1`).
4. **Giai đoạn 4 · Đột phá tối giản U-Net (v12.1 → v12.4):** Bỏ toàn bộ DCT, router, deep supervision và InfoNCE; quay về U-Net bilinear sạch + duy nhất 2 khối `SkipTextCrossAttention` tại `14×14` và `28×28` (`36,15M`). Ngay lập tức **QaTa Test nhảy lên `91,47% gDice` (ngang DD-CMD)** và `MosMed Test` lên `79,84% gDice` — chứng minh tính tối giản vượt trội kiến trúc cồng kềnh v3–v11.
5. **Giai đoạn 5 · Định vị Text→Ảnh, Rẽ nhánh tổng quát & Đỉnh cao BiFusion (v12.5 → v12.9):**
   - `v12.5` & `v12.6` thêm nhánh Text→Ảnh (`G14→G28`) giúp hạ mạnh `HD95` (`15,24 → 13,28 px` QaTa, `20,21 → 18,61 px` MosMed), nhưng `v12.6` phụ thuộc regex parser theo template nên bị loại trừ để đảm bảo **tính tổng quát cho văn bản lâm sàng tự do** (`v12.8` cũng dừng vì lý do này).
   - **`v12.9`** hợp nhất hai chiều **Ảnh→Text (`U`)** và **Text→Ảnh thuần token (`L, G`)** ngay sau `dec_d16` và `dec_d8` với `Conv1×1` khởi tạo `[I, 0]` — đạt `99,83% Both-OK` mà **không cần parser**. Kết hợp recipe sạch (`v12_9_full_s2`, tắt paired & hflip swap) lập **kỷ lục toàn dòng PRISM** (`91,71% gDice` QaTa, `80,43% gDice` MosMed).
6. **Giai đoạn 6 · Tập trung xử lý biên, stem & cơ chế trộn nguồn (v12.10 → v13.3):** Phân rã lỗi `v12.9` chỉ ra 3 nút thắt trên MosMed (`180` thành phần GT bị bỏ sót, `fn_0_2 = 29.188 px` gấp đôi `fp_0_2`, và `159` ổ FP tách rời đẩy HD95 thêm `+6,7 px`). Sáu thử nghiệm nối tiếp khảo sát có hệ thống từ stem, tầng độ phân giải cao đến cơ chế trộn nguồn:
   - `v12.10`: gate nhân lọc `skip112` tại `dec_d2` → cắt FP tốt (hạ MosMed Test HD95 còn `16,26 px`) nhưng làm co biên và giảm recall.
   - `v12.11`: thay nội suy `56→112` bằng `GuidedBilinearUpsample2x` → biên độ điều chỉnh trọng số quá nhỏ (`mean |w−w0| ≈ 0,006–0,013`), bypass gần như không đổi.
   - `v13.0`: mở rộng `skip112` thành **luồng ảnh song song `H0→H1→H2`** trao đổi ngược `r28/r56` với `28×28` và `56×56` (`pre` vs `post` quanh `BiFusion28`) → lập kỷ lục QaTa Test `91,93% gDice / 12,67 px HD95` (`pre`), nhưng không giải được MosMed. [Sơ đồ v13.0](diagrams/v13.0.html)
   - `v13.1`: mở rộng ConvNeXt stem `4×4 → 6×6` stride 4 (`+5.760` params, zero-pad 1 px quanh viền để xóa đường cắt lưới patch) → hạ MosMed Test HD95 `-0,98 px` (`16,14 px`, giảm FP tách rời Val `159 → 108`), nhưng không tăng recall ổ nhỏ cắt ranh patch trên MosMed và giảm nhẹ MosMed Test `gDice` (`80,06%`). [Sơ đồ v13.1](diagrams/v13.1.html)
   - `v13.2`: thêm bộ lọc sai khác lân cận 8 hướng có điều khiển theo caption (`56²/112²`, `static` vs `caption`) trên nền `v13.1` → `static` cứu mạnh ổ nhỏ trên MosMed Val (`+29/−3` cụm GT, `+1,74 pp BF1`) nhưng không giữ được trên Test (`79,76% gDice`), còn nhánh `caption` thực tế bất biến với text ở cả 2 dataset (`|ΔgDice| ≤ 0,004 pp` khi tráo caption). [Sơ đồ v13.2](diagrams/v13.2.html)
   - `v13.3`: thêm `DualSourceGatedFusion` (5 tầng `14→224`) + đường text phân tầng (`FiLM 7²` + pixel-token attention `56²` + global gate `112²/224²`, đối chứng `fixed / visual / full`) trên nền `v13.1` → trên QaTa Test lập kỷ lục mới `mDice 85,68% / BF1 78,39%` (`D · full`, `0` rỗng); trên MosMed Val `D · full` vượt `v13.1` ở cả `gDice` (`+0,24 pp`) và `BF1` (`+0,79 pp`), nhưng trên MosMed Test bị lệch precision/recall (`gPrec +1,71 pp / gRec −2,62 pp`) khiến `gDice` tụt xuống `79,51%` (dù HD95 hữu hạn đạt `15,94 px`). [Sơ đồ v13.3](diagrams/v13.3.html)

## Cách đọc kết quả

Bảng dùng **Macro Dice toàn ảnh**, trung bình Dice từng ảnh, với caption gốc và TTA tắt. Global Dice gộp pixel toàn tập nên các mask lớn có trọng số cao hơn. QaTa có 1.429 ảnh Val và 2.113 ảnh Test, MosMed có 273 lát mỗi tập. Dấu “—” nghĩa là chưa có điểm tương ứng trong các báo cáo dùng để tổng hợp. V6 dùng seed từ nhãn thật và chỉ đo ở Val. Các ghi chú về trái/phải dùng bộ **592 ảnh QaTa hai ổ**, mỗi ảnh có hai truy vấn. Correct Swap đòi hỏi cả hai lượt đều ưu tiên đúng ổ.

| Phiên bản | Thay đổi chính | QaTa Val | QaTa Test | MosMed Val | MosMed Test |
|---|---|---:|---:|---:|---:|
| v1 | Decoder không gian và tần số có điều kiện theo text | 82,93% | 84,65% | — | — |
| v2 | Regularization, augmentation và lịch LR | 82,79% | 85,09% | — | — |
| v3 | EMA, augmentation đồng bộ ảnh–text và chọn checkpoint mới | 83,21% | 85,09% | 66,63% | 71,75% |
| v3 FT control | Train thêm từ checkpoint tốt nhất v3 | 82,92% | 84,82% | 66,67% | 71,05% |
| v4 | Học truy vấn trái/phải và gate vùng | 82,94% | 84,83% | — | — |
| v4 FT w05 / w07 | Khởi tạo từ v3, đổi trọng số full/side | 83,01% / 83,03% | 84,71% / 84,80% | — | — |
| v5 A / B / C | Thử ba đường skip residual | 82,83–82,88% | — | — | — |
| v6 O1 / O2 | Decoder từ seed GT, CNN hoặc lan truyền affinity | 80,94% / 80,25% | — | — | — |
| v7 | Decoder ảnh + router và ba adapter ở 1/4 | 79,80% | 81,92% | 65,39% | 70,07% |
| v8 | Dùng bản đồ aux đa tỉ lệ điều chỉnh skip ảnh | 83,24% | 84,79% | 66,95% | 71,56% |
| v9 | Thêm head hiệu chỉnh logit ở độ phân giải đầu ra | 83,07% | 84,88% | 67,41% | 71,46% |
| v10 | Gate ảnh–text theo vị trí trong cross-attention | 82,94% | 84,79% | 66,60% | 70,99% |

### Bảng tổng hợp mở rộng V10.x – V13.3 (Full Set, không TTA, `logit > 0`)

*(Từ v12 trở đi luôn báo song song **Macro Dice `mDice`**, **Global Dice `gDice`** và **Mean HD95** trên lưới `224×224` để đối chiếu công bằng với DD-CMD.)*

| Phiên bản | Thay đổi chính | QaTa Test `mDice / gDice` | QaTa Test `HD95` | MosMed Test `mDice / gDice` | MosMed Test `HD95` |
|---|---|---:|---:|---:|---:|
| **DD-CMD (paper ref)** | Baseline tham chiếu gốc | `— / 91,46%` | **12,76 px** | `— / 81,95%` | **13,94 px** |
| v10.x (`1111`, s922) | 16-cell ablation (Bit5/7/8/9); `Val 80,50% / 87,96%` | — | — | — | — |
| v11.0 (s922) | Router 3 nhánh + caption probes (`35,00M` trainable) | `82,62% / 90,33%` | — | — | — |
| v11.1 A / B / C (s922) | Paired supervision + gate vùng `P8` (`Val 80,02–80,98%`) | — | — | — | — |
| v12.1 (s922) | Tối giản U-Net + `SkipTextCrossAttention` tại 14×14 & 28×28 | `84,68% / 91,47%` | 15,05 px | `71,28% / 79,84%` | — |
| v12.2 (s922) | `SkipTextCrossAttention` tại cả 6 mức (`7→224`) | `84,84% / 91,54%` | — | — | — |
| v12.3 (s922) | Bidirectional cross-attn cập nhật token + gate | `81,51% / 89,61%` | — | — | — |
| v12.4 B / C / D / E (s922) | v12.1 + paired prompts + bản đồ mềm `P` đa tầng | `84,39–84,64% / 91,28–91,33%` | 15,21–16,22 px | — | — |
| v12.5 (s922) | `TextQueryRegion` (`G14→G28`) điều chế `skip56` (thuần token) | `84,66% / 91,41%` | 15,24 px | `72,84% / 79,76%` | 20,21 px |
| v12.6 (s922) | `Sentence G14 → Phrase G28` (dùng regex parser tách cụm) | `84,52% / 91,46%` | **13,28 px** | `72,11% / 80,23%` | 18,61 px |
| v12.7 (s922) | v12.5 + Local 8×8 DCT Edge Refiner trên `z0` | `84,84% / 91,47%` | 13,51 px | `72,61% / 80,14%` | 16,84 px |
| v12.8 | v12.6 + `Skip112Residual` CNN (3.600 params) | *(đã dừng do kế thừa regex parser v12.6)* | — | *(đã dừng)* | — |
| v12.9-B (s922, paired QaTa) | **BiFusion hai chiều** sau `dec_d16/d8` (thuần token, 0 parser) | `84,52% / 91,25%` | 13,45 px | `73,14% / 80,25%` | 17,44 px |
| v12.9-C (`X+U`, s922) | Đối chứng cùng vị trí v12.9-B, bỏ chiều Text→Ảnh (`L`) | `84,25% / 91,32%` | 13,72 px | `72,44% / 80,45%` | 18,05 px |
| **v12.9_full_s2 (A, s2)** | **v12.9-B + recipe sạch (tắt paired & hflip swap, seed 2)** | **`85,21% / 91,71%`** | 13,45 px | **`73,55% / 80,43%`** | 17,13 px |
| v12.10 (s2) | v12.9_full_s2 + gate nhân `S×(1+tanh(g))` ở `skip112` (+9.264 params) | `85,14% / 91,65%` | 13,68 px | `72,47% / 79,91%` | **16,26 px** |
| v12.11 (s2) | v12.9_full_s2 + `GuidedBilinearUpsample2x` 56→112 (+769 params) | `85,23% / 91,72%` | **13,24 px** | `72,44% / 80,22%` | 17,00 px |
| v13.0-C `pre` (s2) | Luồng ảnh song song `112²` (`H0→H1→H2`) + `r28` **trước** `BiFusion28` (+145,6K) | `85,56% /` **`91,93%`** | **12,67 px** | `73,28% /` **`80,53%`** | 18,26 px |
| v13.0-D `post` (s2) | Cùng cấu trúc & tham số với C, cộng `r28` **sau** `BiFusion28` (+145,6K) | `85,43% / 91,84%` | 13,11 px | `72,48% / 80,15%` | 17,65 px |
| v13.1 (s2) | ConvNeXt Stem `4×4 → 6×6` stride 4 (+5,8K params, zero-pad viền) | `85,36% / 91,73%` | 13,63 px | `73,39% / 80,06%` | 16,14 px |
| v13.2-B `static` (s2) | v13.1 + 8-neighbor detail filter ở `56²/112²`, hệ số tĩnh (+14,5K) | `85,50% / 91,81%` | 13,02 px | `73,49% / 79,76%` | 16,52 px |
| v13.2-C `caption` (s2) | v13.1 + 8-neighbor detail filter điều khiển bởi caption (+14,5K) | `85,41% / 91,83%` | 13,29 px | `72,95% / 79,93%` | 16,86 px |
| v13.3-B `fixed` (s2) | v13.1 + `DualSourceGatedFusion` 5 tầng (`g = 0,5` cố định, +47,6K) | `85,62% / 91,85%` | 13,43 px | `73,18% / 79,84%` | 17,25 px |
| v13.3-C `visual` (s2) | v13.1 + `DualSourceGatedFusion` 5 tầng (gate ảnh học theo vị trí, +50,2K) | `85,42% / 91,76%` | 13,13 px | `72,06% / 79,89%` | 16,43 px |
| v13.3-D `full` (s2) | v13.3-C + `FiLM 7²` + pixel-token gate `56²` + global gate `112²/224²` (+120,8K) | **`85,68%`** `/ 91,85%` | 13,24 px | `72,07% / 79,51%` | **15,94 px** |

## V1–V3 · Kiến trúc nền và cách huấn luyện

### V1 · Dual-domain PRISM

ConvNeXt-Tiny trích xuất feature ảnh đa tỉ lệ. BiomedBERT đóng băng mã hóa caption. Trong decoder, cross-attention hai chiều giúp vùng ảnh đọc token văn bản và cập nhật token văn bản theo ảnh trước khi chuyển sang tầng tiếp theo. Nhánh tần số dùng DCT 2D, chia phổ thành ba dải và dùng text để điều chỉnh phổ qua IDCT và điều chỉnh kênh qua FiLM. Text cũng điều chỉnh các skip connection. Loss gồm Dice/BCE, giám sát các đầu ra phụ và InfoNCE để căn chỉnh embedding ảnh–text toàn cục. Đây là bộ khung mà nhiều phiên bản sau dùng lại. [Kết quả v1](output/results/qata_prism_v1.md) · [Decoder](models/decoder.py)

### V2 · Điều chỉnh quá trình train

Thêm dropout và che ngẫu nhiên token, đều ở mức 0,15, cùng augmentation cường độ và lịch warmup–cosine. Bắt đầu báo cả Macro Dice và Global Dice. QaTa Test tăng từ 84,65% lên 85,09%, trong khi Val giảm nhẹ từ 82,93% xuống 82,79%. [Kết quả v2](output/results/qata_prism_v2.md)

### V3 · Baseline chính

Dùng EMA 0,995, đồng bộ từ chỉ trái/phải khi lật ảnh trong augmentation và chọn checkpoint theo trung bình của Macro Dice và Global Dice. V3 cũng hỗ trợ flip TTA có đổi caption. Bảng phía trên dùng TTA tắt. Trên QaTa Test, v2 và v3 đều làm tròn thành 85,09% Macro Dice. Trên MosMed, lịch 80 epoch cho 71,75% Test, lần thử lịch 200 epoch cho 71,04%. Các checkpoint v3 fine-tune là đối chứng để đánh giá hiệu ứng của việc train thêm ở v8–v10. [QaTa v3](output/results/qata_prism_v3.md) · [MosMed v3](output/results/mosmed_prism_v3.md) · [MosMed lịch 200 epoch](output/results/mosmed_prism_v3_e200.md)

## V4–V6 · Chọn ổ và dựng mask

### V4 · Giám sát riêng truy vấn trái/phải

Bổ sung cặp truy vấn và mask theo từng bên trên cùng ảnh. RegionSelectionHead sau decoder 1/8 dự đoán vùng thô để điều chỉnh skip ở 1/4, với loss vùng có trọng số 0,2. Correct Swap tăng từ **16/592 ở v3 lên 584/592**. Dice của ổ nhỏ được hỏi tăng **34,71% → 76,29%**, leakage sang ổ đối diện giảm **74,33% → 0%**. Full Test Dice của v4 đạt 84,83%. Hai bản fine-tune từ v3 dùng trọng số full/left/right lần lượt là 0,50/0,25/0,25 và 0,70/0,15/0,15. Kết quả đổi đúng bên lần lượt là 585/592 và 584/592. [V4](output/results/qata_prism_v4.md) · [FT w05](output/results/qata_prism_v4_ft_w05.md) · [FT w07](output/results/qata_prism_v4_ft_w07.md)

### V5 · Ba cách truyền skip

Fine-tune từ v4 với ba lựa chọn ở decoder 1/4. A giữ skip hiện tại. B cộng residual từ skip ảnh gốc. C cộng residual từ skip đã qua hướng dẫn. Cả ba giữ khả năng chọn bên cao, với Small Target Dice khoảng 76,12–76,38%. Full Val Dice nằm trong 82,83–82,88%, thấp hơn mốc 82,94% của v4. [Đối chứng v5](output/results/qata_prism_v5.md)

### V6 · Từ một điểm trong ổ đến toàn bộ mask

Thử decoder mới theo hai cách. O1 dùng CNN, O2 lan truyền từ seed theo độ tương đồng giữa các ô lân cận. M2 lấy seed trực tiếp từ GT để kiểm tra khả năng dựng mask khi vị trí đầu vào đã biết. O2 đạt **592/592 Correct Swap**, song Full Val Dice chỉ **80,25%**, O1 đạt **80,94%**. Nhánh này dừng trước M3, bước dự định học bộ định vị seed từ ảnh và text. [Báo cáo v6 M2](output/results/qata_prism_v6_m2.md)

## V7–V10 · Đưa tín hiệu ảnh–text vào decoder

### V7 · Router ở một tỉ lệ

Đổi sang decoder ảnh liên tục và đưa text vào tại 1/4. Router trộn ba adapter theo vị trí. Một adapter lấy bằng chứng từ ảnh, một adapter kết hợp ảnh–text, và một adapter lấy chi tiết từ skip độ phân giải cao. Trainable giảm **53,24M → 35,40M**. Latency trong benchmark batch 16 ở 224 × 224 giảm **52,36 → 34,90 ms**. Đổi lại, Full Test Dice giảm trên cả hai bộ. Riêng nhóm mask nhỏ QaTa Test giảm **67,06% → 58,51%**. Trong audit 592 cặp, v7 đạt 0/592 Correct Swap. [QaTa v7](output/results/qata_prism_v7.md) · [MosMed v7](output/results/mosmed_prism_v7.md) · [Audit trái/phải v7](../../../qata_validation_audit/v7_vs_v3/qata_side_ep14.csv)

### V8 · Đưa bản đồ vùng trở lại decoder

Lấy hai bản đồ foreground từ các đầu aux ở 1/8 và 1/4 của v3, resize và lấy trung bình thành G4 theo ý tưởng định vị đa tỉ lệ của LoG. G4 điều chỉnh một nhánh skip residual ở 1/4, với phép chiếu 1×1 khởi tạo bằng 0 và thêm 9.216 tham số. V8 học từ full mask qua loss sẵn có. So với v3 FT, v8 tăng khoảng **0,50 điểm** trên MosMed Test và thay đổi **−0,03 điểm** trên QaTa Test. Trên 592 ảnh, G4 đổi ưu tiên đúng ổ ở **35 ảnh**, mask cuối đổi đúng ở **16 ảnh**, và cả hai cùng đổi đúng ở **8 ảnh**. [QaTa v8](output/results/qata_prism_v8.md) · [MosMed v8](output/results/mosmed_prism_v8.md) · [CSV trái/phải](output/results/qata_prism_v8_side_pairs.csv)

### V9 · Sửa logit theo vị trí

Giữ decoder v3 và kết hợp feature refinement, skip ảnh độ phân giải cao và hai bản đồ aux trong một head **961 tham số**. Head sinh một giá trị cộng hoặc trừ vào logit mỗi pixel. Trên QaTa Test, bật và tắt head trên cùng checkpoint đều đạt 84,88% khi làm tròn. Trên MosMed Test, bật head làm Dice giảm **71,68% → 71,46%** và số thành phần GT bị bỏ hoàn toàn tăng **617 → 624**. Head xóa 1.265 pixel tô thừa đồng thời xóa 1.035 pixel tô đúng, và chỉ phục hồi một pixel dương. Trên QaTa, số cặp chọn đúng vẫn là **11/592** khi bật hoặc tắt head. [QaTa v9](output/results/qata_prism_v9.md) · [MosMed v9](output/results/mosmed_prism_v9.md)

### V10 · Độ mạnh của fusion thay đổi theo vùng

V3 dùng một hệ số text cho cả ảnh ở mỗi tầng. V10 thêm một điểm phù hợp theo vị trí từ tích từng kênh giữa feature ảnh và vector text mà vị trí đó vừa truy vấn. Điểm được trừ trung bình theo không gian rồi cộng vào logit của gate cũ. Ba vector học được thêm **1.344 tham số**, đưa tổng lên **53.242.729 trainable** và **162.724.969 tổng cộng**, trong đó BiomedBERT đóng băng có 109.482.240 tham số. QaTa Test đạt 84,79% với gate bật và 84,98% khi đặt ba vector về 0 trên cùng checkpoint. MosMed tương ứng 70,99% và 71,01%, gate ở MosMed Val gần như phẳng theo vị trí. QaTa Correct Swap đạt **8/592**. [Code gate](models/decoder.py) · [QaTa v10](output/results/qata_prism_v10.md) · [MosMed v10](output/results/mosmed_prism_v10.md)

## V10.x – V11 · Ablation Router & Paired Gate

### V10.x · Sàng lọc 16 cấu hình (4 bit trên QaTa Val, seed 922)

Thử đầy đủ `2^4 = 16` tổ hợp của 4 cờ: `Bit5` (`pos=f3`), `Bit7` (`lowpass`), `Bit8` (`enc_text` — đưa text vào encoder/skip), `Bit9` (`shallow_sup`). Cấu hình tốt nhất `1111` chỉ đạt Val `80,50% mDice / 87,96% gDice`. Phân tích hiệu ứng chính (8 cặp bật/tắt mỗi bit) cho thấy chỉ `Bit8 (enc_text)` mang lại tăng trưởng nhất quán (`+1,36 pp` trung bình, thắng `8/8` cặp), còn `Bit5/7/9` gần như bằng 0 (`+0,02` đến `+0,08 pp`). [Báo cáo v10.x](output/results/prism_v10x_ablation_report.md)

### V11.0 & V11.1 · Router 3 nhánh và Paired Gate `P8`

- **v11.0** (`35,00M` trainable): Test QaTa đạt `82,62% mDice / 90,33% gDice` (Val `80,82%`), nhưng trên 592 cặp trái/phải đạt `0,00% Mask Both-OK`. [Kết quả v11.0](output/results/qata_prism_v11_0_s922.md)
- **v11.1 (A/B/C)**: thêm paired queries và giám sát gate vùng `P8` trên Val QaTa (`80,02% → 80,98% mDice`). `P8 Both-OK` nhảy lên `99,66–99,83%`, `Mask Both-OK = 99,83%`, `Opp Leakage = 0,00%`, và phép thử tráo `P8` trên C khiến `Target Dice` rớt `80,53% → 0,00%` (xác nhận tính nhân quả của gate). Tuy nhiên nền decoder kiểu router vẫn thấp hơn U-Net chuẩn ~2 pp. [Ablation v11.1](output/results/qata_prism_v11_1_ablation.md)

## V12.1 – V12.4 · Tối giản U-Net & Skip Cross-Attention

### V12.1 · U-Net tối giản + Skip Cross-Attention (14×14 & 28×28)

Loại bỏ hoàn toàn nhánh DCT phức tạp, router và loss phụ của v3–v11; quay về **ConvNeXt-Tiny + Frozen BiomedBERT + 5 tầng Bilinear Conv Decoder (`36,15M` trainable)** với duy nhất 2 khối `SkipTextCrossAttention` (4 heads, residual) tại `14×14` và `28×28`. Chỉ với thiết kế cực gọn này, **QaTa Test** đạt ngay **`84,68% mDice / 91,47% gDice / 15,05 px HD95`** (ngang DD-CMD `91,46%`), còn **MosMed Test** đạt `71,28% mDice / 79,84% gDice`. [QaTa v12.1](output/results/qata_prism_v12_1_s922.md) · [MosMed v12.1](output/results/mosmed_prism_v12_1_s922.md)

### V12.2 · Skip Cross-Attention tại cả 6 mức (`7→224`)

Mở rộng cross-attention lên tất cả 6 tầng (`f3, d16, d8, d4, d2, d1`): **QaTa Test** tăng nhẹ lên `84,84% mDice / 91,54% gDice` (Val giữ nguyên `83,07%`). Phép thử bypass từng tầng trên Val cho thấy `d2 (112×112)` và `d1 (224×224)` gần như không có tác dụng (`Δ = 0,00 / +0,01 pp`), trong khi tín hiệu chủ yếu nằm ở `7×7`, `14×14`, `28×28`, `56×56`. [QaTa v12.2](output/results/qata_prism_v12_2_s922.md)

### V12.3 · Bidirectional Cross-Attention cập nhật token + Gate

Cập nhật lại token text từ ảnh rồi dùng gate điều biến: sụp mạnh trên QaTa Test (`81,51% mDice / 89,61% gDice`, `0/592` Both-OK, số ca tô lan nặng tăng `44 → 94`). [QaTa v12.3](output/results/qata_prism_v12_3_s922.md)

### V12.4 (B/C/D/E) · Paired Prompts & Bản đồ mềm `P` không giám sát

Thêm paired prompts vào `v12.1` (**B**) nâng `Both-OK` từ `34,29% → 98,65%` (`Opp Leak = 0,00%`), giữ Test `84,39% / 91,29%`. Thêm bản đồ vùng mềm `P` không có loss phụ (**C/D/E**) không cải thiện thêm (`P_BothOK ≤ 1,18%`). [Ablation v12.4](output/results/qata_prism_v12_4_s922.md)

## V12.5 – V12.8 · Định vị vùng G14→G28 & Tinh chỉnh biên

### V12.5 · `TextQueryRegion` (`G14 → G28`) điều chế `skip56`

Giữ nền v12.1 và thêm nhánh **Text→Ảnh** thuần token-level: `G14` (`14×14`) làm log-prior cho `G28` (`28×28`), rồi điều chế `skip56` bằng bounded gain `1 + 0,5·(g−1)/(g+1)`. Đạt **QaTa Test** `84,66% mDice / 91,41% gDice / 15,24 px HD95`, **MosMed Test** `72,84% mDice / 79,76% gDice / 20,21 px HD95`. [QaTa v12.5](output/results/qata_prism_v12_5_s922.md) · [MosMed v12.5](output/results/mosmed_prism_v12_5_s922.md)

### V12.6 · `Sentence G14 → Phrase G28` (Regex Span Parser)

Thay token-level ở `28×28` bằng bộ parser regex (`parse_location_spans`) tách caption theo dấu phẩy cuối + `" and "` thành từng cụm vị trí. Giúp tách biệt cụm tốt khi tráo `upper↔lower` (`2,28×` CoM isolation trên QaTa) và **giảm mạnh HD95** trên cả 2 tập (**QaTa** `15,24 → 13,28 px`, `gDice 91,46%`; **MosMed** `20,21 → 18,61 px`, `gDice 80,23%`). **Hạn chế nghiên cứu:** phụ thuộc cấu trúc template cứng của QaTa/MosMed, không tổng quát cho văn bản lâm sàng tự do (dẫn tới quy tắc mục 9 trong `AGENTS.md`). [QaTa v12.6](output/results/qata_prism_v12_6_s922.md) · [MosMed v12.6](output/results/mosmed_prism_v12_6_s922.md) · [Sơ đồ tương tác](diagrams/v12.6.html)

### V12.7 · Local 8×8 DCT Edge Refiner trên `z0`

Bổ sung nhánh residual DCT cửa sổ `8×8` (stride 4, zero-init) trên nền v12.5. **QaTa Test** đạt `84,84% mDice / 91,47% gDice / 13,51 px HD95`, **MosMed Test** `72,61% mDice / 80,14% gDice / 16,84 px HD95`. Tuy nhiên đối chứng `B vs B-bypass` và hoán vị cửa sổ `E_w` cho thấy nhánh DCT gần như không đóng góp trực tiếp vào biên (`ΔBF1 ≤ 0,01 pp` trên QaTa, giảm nhẹ `-0,21 pp` trên MosMed). [QaTa v12.7](output/results/qata_prism_v12_7_s922.md) · [MosMed v12.7](output/results/mosmed_prism_v12_7_s922.md) · [Metric Audit](output/results/prism_v12_5_to_v12_7_metric_audit.md)

### V12.8 · Skip112 Residual CNN (đã dừng)

Thử thêm `DWConv5×5 + BN + GELU + PWConv1×1` (3.600 params) vào `shallow112` trên nền v12.6, nhưng đã chủ động dừng để chuyển sang hướng tổng quát hoàn toàn không dùng regex parser (v12.9).

## V12.9 – V13.3 · BiFusion Hai Chiều Thuần Token-Level, Stem & Trộn Nguồn Đa Tầng

### V12.9 · BiFusion hai chiều sau `dec_d16` (14×14) & `dec_d8` (28×28)

Thiết kế hoàn toàn **tổng quát, không regex parser** (`36,73M` trainable): đặt 2 block `BiFusionBlock` ngay sau `dec_d16` và `dec_d8`, chạy đồng thời **Ảnh→Text (`U`)** và **Text→Ảnh (`L`, `G`)** (toàn câu ở `14×14`, từng token + log-prior `G14` ở `28×28`, chiếu về lưới qua trọng số bị chặn `2a/(1+a)`), rồi fuse `F = X + Conv1×1([U, L])` khởi tạo `[I, 0]` và truyền thẳng `F14` vào `dec_d8`.
- **Đối chứng B vs C (`X+U`, `seed=922`):** **B** vượt **C** về `mDice` và `HD95` trên cả 2 tập Test (**MosMed** `73,14%` vs `72,44%`, `HD95 17,44` vs `18,05 px`, `0` rỗng; **QaTa** `84,52%` vs `84,25%`, `HD95 13,45` vs `13,72 px`, `0` rỗng). Trên 592 cặp QaTa Val, **B** đạt **`G28 Both-OK = 591/592 (99,83%)`** dù không hề dùng parser; bypass `L28=0` làm QaTa Val tụt `-0,63 pp mDice` / `-1,04 pp BF1`. [QaTa v12.9 s922](output/results/qata_prism_v12_9_s922.md) · [MosMed v12.9 s922](output/results/mosmed_prism_v12_9_s922.md) · [Sơ đồ tương tác](diagrams/v12.9.html)
- **Recipe sạch `v12_9_full_s2` (`seed=2`, tắt `paired_queries` & tắt `allow_hflip` đổi từ trái/phải):** lập **kỷ lục mới toàn dòng PRISM** trên cả hai bộ — **QaTa Test `91,71% gDice / 84,69% gIoU / 85,21% mDice / 13,45 px HD95`** (`+0,25 pp gDice` so với DD-CMD) và **MosMed Test `80,43% gDice / 67,26% gIoU / 73,55% mDice / 17,13 px HD95`**.

### V12.10 · Gate chọn chi tiết `skip112` từ `D56` (`seed=2`)

Thêm gate `S_selected = S × (1 + tanh(Conv1×1([P(D56), S])))` (`+9.264` params) trước concat ở `dec_d2`. Gate hoạt động rất mạnh lúc infer (bypass làm QaTa Val vỡ `-15,27 pp gDice`), cắt mạnh FP ở cả 4 nhóm (giúp tăng Precision trên cả 2 tập và hạ MosMed Test HD95 `17,13 → 16,26 px`), nhưng lại làm **tăng FN biên (`fn_0_2`) và số ổ GT bị bỏ sót**, khiến `gDice` giảm trên cả 2 tập (**QaTa** `91,71% → 91,65%`; **MosMed** `80,43% → 79,91%`). [QaTa v12.10](output/results/qata_prism_v12_10_s2.md) · [MosMed v12.10](output/results/mosmed_prism_v12_10_s2.md)

### V12.11 · Upsampling 56→112 có hướng dẫn từ `skip112` (`seed=2`)

Giữ nguyên biên độ `skip112`, thay nội suy bilinear 56→112 bằng `GuidedBilinearUpsample2x` (`+769` params, `w = softmax(log w0 + γ·dot(q, k))`).
- **MosMedData+ Test:** đạt `80,22% gDice / 72,44% mDice / 82,89% BF1 / 17,00 px HD95` (`-0,21 pp gDice`, `-2,23 pp BF1` so với `v12_9_full_s2`; `γ = +0,447`, `mean |w−w0| = 0,0129`). Bypass và tráo guide cho chênh rất nhỏ (`+0,04–0,07 pp gDice`), recall giảm ở cả 3 nhóm diện tích thành phần GT (`1–10`, `11–50`, `>50 px`). [MosMed v12.11](output/results/mosmed_prism_v12_11_s2.md)
- **QaTa-COV19 v2 Test:** đạt `91,72% gDice / 85,23% mDice / 77,90% BF1 / 13,24 px HD95` (`+0,006 pp gDice`, `-0,21 px HD95` so với `v12_9_full_s2`, `1` rỗng; `γ = +0,350`, `mean |w−w0| = 0,0057`). Bypass và tráo guide gần như trùng nhau (`ΔgDice = +0,002–0,004 pp`), chưa có bằng chứng rõ rệt về đóng góp trực tiếp của cấu trúc ảnh ở upsampling 56→112. [QaTa v12.11](output/results/qata_prism_v12_11_s2.md)

### V13.0 · Luồng đặc trưng ảnh 112×112 song song (`H0 → H1 → H2`, `pre` vs `post`, `seed=2`)

Mở rộng trực tiếp nền `v12.9_full_s2` bằng trạng thái ảnh song song `H0 → H1 → H2` (`48` kênh ở `112×112`) trao đổi hai chiều với decoder ngữ nghĩa ở `28×28` (`r28`, `ΔH1`) và `56×56` (`r56`, `ΔH2`), cuối cùng đưa `H2` vào `dec_d2` thay cho `skip112` gốc (`+145.632` params, zero-init khớp chính xác logits `v12.9` ở eval FP32: `max|Δ| = 0,00`). Đối chứng chính đặt `r28` **trước** `BiFusion28` (**C: `pre`**) so với **sau** `BiFusion28` (**D: `post`**, cùng tên/shape tham số, strict-load chéo được); Vòng 2 (**B: `late`**, `+69.312` params) chỉ chạy nếu `C` hoặc `D` vượt `A` trên MosMed Val ở cả `gDice` và `BF1`. [Sơ đồ tương tác v13.0](diagrams/v13.0.html)
- **MosMedData+ Val & Test:** Trên Val, cả **C (`pre`: `78,95% gDice / 77,61% BF1 / 16,13 px HD95`)** và **D (`post`: `79,26% gDice / 77,66% BF1 / 16,31 px HD95`)** đều tăng nhẹ `BF1` (`+0,22–0,26 pp`) và giảm `HD95` Val (`-0,86` đến `-1,40 px`) nhưng **không vượt A (`79,29% gDice`)** và tăng số thành phần GT bị bỏ sót (`180 → 189` ở C, `180 → 185` ở D) → **không kích hoạt Vòng 2 (`late`)**. Can thiệp `r28=0` và `swap H0→r28` trên C cho `ΔgDice ≈ 0` (`-0,0055 / -0,0022 pp`), chứng tỏ `BiFusion28` gần như không khai thác tín hiệu `r28`. Trên Test, **C (`pre`)** đạt `80,53% gDice` (`+0,10 pp`, `0` ảnh rỗng) nhưng giảm `mDice` (`73,28%`), `BF1` (`84,26%`) và tăng `HD95` (`18,26 px`, `+1,14 px`); **D (`post`)** đạt `80,15% gDice / 72,48% mDice / 17,65 px HD95`. [MosMed v13.0 Val](output/results/mosmed_prism_v13_0_pre_post_s2_val.md) · [MosMed v13.0 Test](output/results/mosmed_prism_v13_0_pre_post_s2_test.md)
- **QaTa-COV19 v2 Val & Test:** Trên Val (`1.429` ảnh), **C (`pre`, best Ep 13)** đạt `89,77% gDice / 83,77% mDice / 73,07% BF1 / 13,75 px HD95` và **D (`post`, best Ep 19)** đạt `89,84% gDice / 83,72% mDice / 73,42% BF1 / 14,36 px HD95` (thấp hơn nhẹ A `89,92% gDice / 73,94% BF1` ở Ep 46, nhưng **giảm một nửa số ổ FP tách rời `189 → 94`** ở C và `189 → 123` ở D). Trên **Test (`2.113` ảnh)**, cả hai đều vượt mạnh A và **C (`pre`) lập kỷ lục mới toàn dòng PRISM trên QaTa**: **`91,93% gDice` (`+0,21 pp` vs A, `+0,47 pp` vs DD-CMD), `85,06% gIoU`, `85,56% mDice` (`+0,35 pp` vs A), `12,67 px HD95` (`-0,78 px` vs A, vượt cả DD-CMD `12,76 px`)**, `1` rỗng (`D`: `91,84% gDice / 85,43% mDice / 13,11 px HD95`, `0` rỗng). Can thiệp trên Val cho thấy `r28` ở C có đóng góp nhân quả dương nhỏ nhưng ổn định (`ΔgDice = +0,023–0,027 pp`, `ΔBF1 = +0,11 pp`, gấp ~3× so với D), độ nhạy caption của C (`+14,32 pp`) cao hơn A (`+13,98 pp`) và D (`+13,44 pp`). [QaTa v13.0 Val](output/results/qata_prism_v13_0_pre_post_s2_val.md) · [QaTa v13.0 Test](output/results/qata_prism_v13_0_pre_post_s2_test.md)

### V13.1 · Mở rộng ConvNeXt Stem `4×4 → 6×6` Stride 4 (`seed=2`)

Giữ nguyên toàn bộ backbone, BiFusion `14×14/28×28` và decoder của `v12.9_full_s2`, chỉ thay conv đầu tiên `4×4 (stride 4, pad 0)` thành `6×6 (stride 4, pad 1)` khởi tạo copy trọng số pretrained vào tâm `4×4` và đặt `0` ở 20 trọng số viền (`+5.760` params, tổng `36,74M` trainable, khớp đúng logits `v12.9` tại init). Mục tiêu kiểm chứng xem chồng lấn 1 px quanh ranh patch có cứu được các ổ tổn thương nhỏ cắt qua lưới `4×4` hay không. [Sơ đồ v13.1](diagrams/v13.1.html)
- **MosMedData+ Val & Test:** Trên Val (`273` ảnh, best Ep 23), `gDice = 79,36% (+0,07 pp vs v12.9)` | `mDice = 65,83% (−0,48 pp)` | `BF1 = 76,50% (−0,89 pp)` | `HD95 = 16,01 px (−1,11 px paired, 10 rỗng)`; FP tách rời giảm mạnh `159 → 108` nhưng recall ổ nhỏ cắt ranh patch `11–50 px` lại giảm `76,89% → 72,64%` (`||W_border||₂/||W_full||₂ = 0,0118`; tắt viền làm giảm `−0,14 pp gDice / −0,34 pp BF1`). Trên **Test (`273` ảnh)**, `v13.1` đạt `80,06% gDice (−0,37 pp) | 66,75% gIoU | 73,39% mDice (−0,16 pp) | 84,30% BF1 (−0,83 pp) | 16,14 px HD95 (−0,98 px paired, 1 rỗng)` — giảm mạnh HD95 nhưng giảm `gDice` và `BF1`. [MosMed v13.1](output/results/mosmed_prism_v13_1_s2.md)
- **QaTa-COV19 v2 Val & Test:** Trên Val (`1.429` ảnh, best Ep 39), gần như ngang `v12.9` (`89,90% gDice / 83,61% mDice / 73,79% BF1 / 14,67 px HD95`; tắt viền giảm `−0,16 pp gDice / −0,29 pp BF1 / +0,26 px HD95`). Trên **Test (`2.113` ảnh)**, nhích nhẹ `gDice = 91,73% (+0,02 pp) | gIoU = 84,73% | mDice = 85,36% (+0,16 pp) | mIoU = 77,11% | BF1 = 77,95% (+0,06 pp) | HD95 = 13,63 px (+0,18 px)` (`0` rỗng). [QaTa v13.1](output/results/qata_prism_v13_1_s2.md)

### V13.2 · Bộ lọc sai khác lân cận 8 hướng tại `56²` & `112²` (`static` vs `caption`, `seed=2`)

Xây trên nền `v13.1` (`+14.480` params, `36,75M` trainable): tách chi tiết cục bộ `D = (S − avg8(S))` qua phép chiếu `Conv1×1` bottleneck 16 kênh ở cả `skip56` và `skip112`, cộng residual `S_out = S + Conv1×1_out(a ⊙ D)` với hệ số `a ∈ (−1, 1)` chọn từ 2 chế độ: **B (`static`)** dùng tham số học cố định theo kênh, **C (`caption`)** dùng `CaptionDetailController` (`t = LayerNorm(mean content tokens)` → MLP 16 chiều). [Sơ đồ v13.2](diagrams/v13.2.html)
- **MosMedData+ Val & Test:** Trên Val, **`B · static` (Ep 27)** cải thiện rõ rệt so với `v13.1` (`79,88% gDice (+0,52 pp) | 66,71% mDice (+0,88 pp) | 78,24% BF1 (+1,74 pp)`, cứu `+29/−3` cụm GT, `11–50 px` tăng `72,30% → 79,81%`, giảm ảnh rỗng `10 → 3`), trong khi **`C · caption` (Ep 34)** chỉ đạt `79,15% gDice / 77,98% BF1`. Tuy nhiên sang **Test**, cả hai đều không vượt `v13.1` (`80,06%`) về `gDice`: `B · static` đạt `79,76% gDice / 73,49% mDice / 84,56% BF1 / 16,52 px HD95 (0 rỗng)`, `C · caption` đạt `79,93% gDice / 72,95% mDice / 84,44% BF1 / 16,86 px HD95 (1 rỗng)`. Can thiệp trên `C` chứng minh bộ lọc được dùng rất mạnh (`a56=a112=0` làm tụt `−0,90 pp gDice / −4,06 pp BF1`), nhưng **nhánh caption nông hầu như bất biến với text** (`swap_t` trên 131 ảnh đổi token chỉ làm lệch `−0,0041 pp gDice`). [MosMed v13.2](output/results/mosmed_prism_v13_2_s2.md)
- **QaTa-COV19 v2 Val & Test:** Trên Val, `B · static` (Ep 15) và `C · caption` (Ep 19) giảm nhẹ `gDice` (`89,85% / 89,79%` vs `89,90%`) nhưng tăng `mDice` (`83,89% / 83,70%` vs `83,61%`), giảm mạnh FP tách rời (`189 → 91 / 123`) và hạ `HD95` (`−0,55 / −0,58 px`). Trên **Test (`2.113` ảnh)**, cả hai đều vượt `v13.1`: **`B · static`** đạt `91,81% gDice (+0,08 pp) | 85,50% mDice (+0,13 pp) | 77,88% BF1 | 13,02 px HD95 (−0,62 px)`, **`C · caption`** đạt `91,83% gDice (+0,10 pp) | 85,41% mDice | 78,20% BF1 (+0,25 pp) | 13,29 px HD95 (−0,34 px)` (`0` rỗng). Tương tự MosMed, `swap_t` trên `1.166` ảnh QaTa đổi token chỉ lệch `+0,0002 pp gDice`. [QaTa v13.2](output/results/qata_prism_v13_2_s2.md)

### V13.3 · Trộn nguồn hai chiều có cổng 5 tầng & Text phân tầng (`fixed / visual / full`, `seed=2`)

Xây trên nền `v13.1`: thêm khối `DualSourceGatedFusion` tại tất cả 5 mức decoder (`14² → 224²`) cho phép 2 chiếu độc lập `u = GELU(W_u U)` và `s = GELU(W_s S)` (16 kênh) cạnh tranh qua `R = (1 − g)⊙u + g⊙s` với `g = σ(b + h)` rồi cộng vào nhánh chuẩn `Z = Z₀ + W_o R` (`W_o` zero-init). Ba biến thể đối chứng: **B · `fixed`** (`g = 0,5`, `+47,6K` params), **C · `visual`** (gate ảnh theo pixel từ `[u, s, |u−s|, u⊙s]`, `+50,2K`), **D · `full`** (thêm `BottleneckTextFiLM 7²`, `PixelTokenTextGate56` ở `56²`, và global text gate `h` ở `112²/224²`, `+120,8K`). [Sơ đồ v13.3](diagrams/v13.3.html)
- **MosMedData+ Val & Test:** Trên **Val (`273` ảnh)**, **`D · full` (Ep 24)** vượt `A · v13.1` ở **cả `gDice` (`79,60%`, `+0,24 pp`) lẫn `BF1` (`77,29%`, `+0,79 pp`) và `HD95` (`15,83 px`, `−0,30 px`)**, qua đó chính thức kích hoạt Round 2 (`B · fixed`: `78,79% gDice / 76,39% BF1`; `C · visual`: `79,26% gDice / 76,36% BF1`). Tuy nhiên sang **Test (`273` ảnh)**, cả 3 biến thể đều gặp hiện tượng đánh đổi **tăng Precision (`+1,14` đến `+1,71 pp`) nhưng tụt Recall (`−1,39` đến `−2,62 pp`)**: `B · fixed` `79,84% gDice / 73,18% mDice / 84,66% BF1 / 17,25 px HD95 (1 rỗng)`, `C · visual` `79,89% gDice / 72,06% mDice / 83,84% BF1 / 16,43 px HD95 (2 rỗng)`, `D · full` `79,51% gDice / 72,07% mDice / 83,31% BF1 / 15,94 px HD95 (−0,25 px paired, 2 rỗng)`. Phép can thiệp trên `D` cho thấy `FiLM7` có đóng góp dương thực sự (`bypass_film7` giảm `−0,10 pp gDice / −0,30 pp BF1`), còn `h@d2/d1` ở tầng cao vẫn đang gây co recall (`h=0@d1` tăng `+0,31 pp gDice / +0,46 pp BF1`). [MosMed v13.3](output/results/mosmed_prism_v13_3_s2.md)
- **QaTa-COV19 v2 Val & Test:** Trên Val (`1.429` ảnh), cả 3 biến thể đều giảm mạnh FP tách rời (`189 → 110–137`), hạ `HD95` (`14,67 → 14,20 px` ở `D · full`, `0` rỗng) và giữ `gDice` sát `A` (`89,72–89,88%`). Trên **Test (`2.113` ảnh)**, **`D · full` (Ep 20) lập kỷ lục mới toàn dòng PRISM về `mDice`, `mIoU` và `BF1@2px`**: **`85,68% mDice (+0,32 pp vs A, +0,47 pp vs v12.9) | 77,56% mIoU | 78,39% BF1 (+0,45 pp vs A) | 91,85% gDice (+0,12 pp) | 84,94% gIoU | 13,24 px HD95 (−0,39 px)` (`0` rỗng)**; `B · fixed` đạt `91,85% gDice / 85,62% mDice / 78,20% BF1 / 13,43 px HD95`, `C · visual` đạt `91,76% gDice / 85,42% mDice / 77,90% BF1 / 13,13 px HD95 (1 rỗng)`. Phép can thiệp trên QaTa Val xác nhận cả gate (`g=0,5@ALL` làm giảm `−1,63 pp gDice / −4,52 pp BF1 / +8,71 px HD95`) lẫn nhánh text mới (`bypass_film7` giảm `−0,09 pp gDice / +0,61 px HD95`, `off_all_new_text` giảm `−0,16 pp gDice / −0,33 pp BF1 / +0,87 px HD95`) đều đóng góp nhân quả dương trên QaTa. [QaTa v13.3](output/results/qata_prism_v13_3_s2.md)

## Các phép thử bổ trợ

- **Thay điểm attention trực tiếp trên checkpoint v3.** Trừ mức chú ý trung bình theo không gian khỏi điểm từng token. Chọn mức thử nghiệm trên Val, sau đó khóa công thức cho Test. QaTa Test giảm 85,09% → 84,90%, MosMed Test đổi 71,74% → 71,78% trong cùng lần đánh giá. Phép này giữ trọng số v3 cố định. [Protocol và số liệu](../../../qata_validation_audit/v3_alignment/protocol.txt) · [Test](../../../qata_validation_audit/v3_alignment/test_summary.csv)
- **Mask ứng viên rồi chọn theo text.** Pilot trên 171 ảnh QaTa cải thiện bài toán hỏi theo bên. Với full caption, ngay cả dùng GT để chọn ứng viên tốt nhất cũng chỉ đạt 79,63%, trong khi v3 trên chính tập con đó đạt 85,25%. Chất lượng bộ ứng viên là giới hạn quan sát được trong pilot này. [Pilot ứng viên](../../../qata_validation_audit/candidate_pilot/summary.json)
- **Kiểm tra 242 ca Dice thấp của v8.** Có 214 ca cũng thấp ở v3 FT. QaTa nổi bật với mask tô lan quanh ổ đã tìm thấy, MosMed nổi bật với ổ nhỏ bị bỏ hẳn. Chín ca QaTa có phía caption lệch nửa ảnh chứa nhãn theo tọa độ hiển thị, và Dice tăng khi đổi từ chỉ bên. Những ca này cần đối chiếu hướng ảnh trước khi quy lỗi cho caption hoặc mask. [Audit và overlay](../../../qata_validation_audit/v8_low_dice/README.md)

## Kết luận đọc nhanh

- **Tiến triển tổng thể (v1 → v13.3):** Rút gọn bộ khung nặng v3–v10 về U-Net sạch kết hợp **BiFusion hai chiều thuần token-level ở `14×14` và `28×28` (`v12.9`)** đã tạo bước nhảy cốt lõi (`53,24M → 36,73M`, bỏ hoàn toàn regex parser). Chuỗi nâng cấp **v13.0 → v13.3** tiếp tục đẩy mạnh **QaTa-COV19 Test** lên các kỷ lục mới vượt rõ rệt DD-CMD paper (`91,46% gDice / 84,26% gIoU / 12,76 px HD95`): **`v13.0-C`** đạt **`91,93% gDice / 85,06% gIoU / 12,67 px HD95`** và **`v13.3-D`** đạt **`85,68% mDice / 77,56% mIoU / 78,39% BF1`** (`0` rỗng).
- **Bài học về tổng quát hóa & cơ chế text:** Regex parser (`v12.6`) bị loại bỏ vĩnh viễn; `BiFusion28` thuần token-level (`v12.9`) đạt `99,83% Both-OK` mà không cần parser. Chuỗi `v13.2`–`v13.3` chứng minh thêm hai phát hiện quan trọng: (1) điều khiển caption nông ở tầng chi tiết (`v13.2_caption`) học gần như bất biến với text (`|ΔgDice| ≤ 0,004 pp` khi tráo caption trên cả 2 tập); (2) **`BottleneckTextFiLM` tại `7×7`** trong `v13.3-D` đóng góp nhân quả dương nhất quán trên cả QaTa và MosMed, trong khi global text gate ở `112²/224²` lại gây co recall trên MosMed.
- **Nút thắt còn lại trên MosMedData+ (`273` ảnh, tổn thương nhỏ ~1,2–1,6% diện tích):** Cả 7 thử nghiệm sửa kiến trúc decoder/stem quanh `v12.9` (`v12.7` DCT, `v12.10` gate `skip112`, `v12.11` guided upsample, `v13.0` luồng `112²`, `v13.1` stem `6×6`, `v13.2` bộ lọc 8-lân cận, `v13.3` gated fusion 5 tầng) đều **hạ được HD95** (xuống tới `15,94–16,14 px`) hoặc cải thiện trên Val, nhưng **không vượt được mốc Test `gDice 80,43% / mDice 73,55%` của `v12.9` (chỉ `v13.0-C` nhích `80,53%` nhưng HD95 tăng lên `18,26 px`)** và vẫn cách DD-CMD paper (`81,95% gDice / 13,94 px HD95`) ~`1,4–1,5 pp`. Điều này chỉ ra nút thắt MosMed không còn nằm ở thêm khối nhẹ vào decoder/stem `224×224`, mà gắn trực tiếp với **độ phân giải biểu diễn ban đầu (`stride-4` stem vs nhánh full-res/stride-2 sâu hơn), hàm mất mát bất biến khoảng cách (`0,5 Dice + 0,5 BCE` bỏ nhẹ ổ nhỏ `1–50 px`), và biến thiên giữa Val/Test nhỏ (`273` lát)**. [Phân tích nhược điểm v12.9](V12_9_LIMITATIONS.md)
- **Diễn giải ablation:** Đặt gate/nhánh về 0 hoặc tráo guide/caption trên cùng checkpoint là tiêu chuẩn bắt buộc để tách hiệu ứng nhân quả thực sự lúc suy luận khỏi nhiễu tối ưu khi train lại.
