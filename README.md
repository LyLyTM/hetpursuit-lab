# hetpursuit-lab — Truy đuổi dị biệt sau phân cụm trong panel

Phòng thí nghiệm chính xác cho *Post-Clustering Heterogeneity Pursuit
in Panel Data: A Projection Approach* (Mikihito Nishi,
arXiv:2612.28562, nộp 17/12/2026): panel có slope dị biệt, một số đơn
vị chung slope nền (baseline) còn lại lệch khỏi chúng — cấu trúc nhóm
yếu (weak group structure). Bài báo chứng minh điều kiện để K-means
quần thể khôi phục các slope nền (đơn vị lệch được gán vào baseline
gần nhất, centroid là trung bình có trọng số), rồi xấp xỉ slope cá
nhân bằng chiếu lên bao lồi của các baseline: estimator trung bình có
trọng số (weighted-average) qua trọng số lồi ước lượng bằng bình
phương tối thiểu có ràng buộc, cộng một bước cập nhật đỉnh. Mô phỏng
của bài báo: estimator đề xuất bias tuyệt đối lớn hơn nhưng RMSE nhỏ
hơn OLS cá nhân và K-means khi lệch khỏi cấu trúc nhóm đủ nhiều, ổn
định theo mức lệch; chọn số nhóm bằng tiêu chí thông tin, chọn giữa
weighted-average và OLS bằng cross-validation.

**English summary.** Exact-rational laboratory for post-clustering
heterogeneity pursuit (arXiv:2612.28562): population K-means by full
partition enumeration (Lemma 1 ties, Lemma 3 closest-baseline
characterization, cluster capture by far deviants), convex-hull
projection by exact face enumeration (all optimal weights, sparse
representations when p<K−1, the Section 4.3 cancellation example),
exact oracle bias/MSE by position in the hull, feasible estimators
(OLS / K-means / weighted-average / one-step and iterated updates)
by complete noise-draw enumeration at N=6, exact and Monte Carlo
distributions of the information-criterion K̂, fuzzy c-means
contrast, and a Section 8-scale Monte Carlo analogue (K=3/4,
N=30K, T=20/40, α sweep) plus split-sample CV choice. Standard
library only.

## Phạm vi & phương pháp

- Đã đọc abstract + toàn văn HTML Mục 1–5 và 7–8 (mô hình (1), mục
  tiêu K-means quần thể (2), cấu trúc nhóm chính xác/yếu Định nghĩa
  1–2, Lemma 1–3, biểu diễn chiếu (12)–(14), duy nhất trọng số Mục
  4.2, ví dụ Mục 4.3, ước lượng (21)–(23), cập nhật một bước
  (25)–(26) + Remark 3, fuzzy c-means Remark 2, đồng nhất chiếu
  (28)–(29), tiêu chí thông tin (48)–(51), CV Algorithm 1, thiết kế
  mô phỏng Mục 8). Chưa đọc lý thuyết tiệm cận Mục 6, ứng dụng thực
  nghiệm Mục 9 ngoài phần thiết lập, chứng minh phụ lục A. Không số
  liệu nào của bài báo được tái lập; mọi số dưới đây là của analogue
  tự dựng này.
- **K-means quần thể chính xác**: liệt kê mọi phân hoạch N đơn vị vào
  đúng K nhóm (restricted-growth strings, số lượng = số Stirling),
  centroid có trọng số metric (11), trả về *mọi* cực tiểu toàn cục —
  kiểm chứng hòa Lemma 1 và đặc trưng baseline-gần-nhất Lemma 3 ở
  dạng tuyệt đối, kể cả phản ví dụ đơn vị lệch xa cướp cụm.
- **Chiếu bao lồi chính xác**: QP ràng buộc đẳng thức giải bằng liệt
  kê mặt (mọi support, hệ KKT hữu tỉ), trả về mọi trọng số tối ưu —
  lộ tính không duy nhất khi p<K−1; liệt kê mọi biểu diễn thưa trong
  Δ₀ (19). Đường nhanh barycentric cho tam giác K=3/p=2 được đối
  chiếu với liệt kê mặt trong test.
- **Moments oracle chính xác**: OLS cá nhân β̃ = β + nhiễu hỗ trợ hữu
  hạn hữu tỉ; bias/MSE tuyệt đối của OLS so chiếu oracle (27) theo
  vị trí trong/ngoài bao lồi.
- **Estimator khả thi liệt kê toàn bộ draw** (N=6, nhiễu 4 điểm,
  4096 draw): OLS, K-means θ̂[kᵢ], weighted-average (22)/(29), cập
  nhật một bước (26) và lặp tiếp (Remark 3), oracle. WA/WA1 chính
  xác từng draw (Fraction); WA2 trở đi tiếp tục float vì mẫu số hữu
  tỉ bùng nổ lũy thừa kép (~40 chữ số sau một lần cập nhật); bộ tích
  lũy moments là float trên liệt kê đầy đủ.
- **Tiêu chí thông tin (49)–(51)**: phân phối chính xác của K̂ ở N=6
  (xác suất Fraction) + MC quy mô Mục 8; fuzzy c-means m=2 dạng đóng
  (Remark 2); MC Mục 8 analogue: đỉnh K=3/4 như bài báo, N=30K,
  T=20/40, M=⌊c_α N^α⌋ đơn vị lệch trọng số Dirichlet(1), nhiễu OLS
  cá nhân xấp xỉ N(0, I/T), K-means Lloyd nhiều khởi đầu trên ước
  lượng cá nhân (bài báo sinh (x,y) thô và tối thiểu (21) — đây là
  analogue thiết kế, không phải tái lập). CV tách mẫu analogue của
  Algorithm 1.

## Phát hiện chính

- **ĐẲNG THỨC**: bias trung bình của estimator K-means bằng bias OLS
  *tuyệt đối* trong mọi draw (trung bình centroid có trọng số kích
  thước nhóm = trung bình β̃) — "bias" của K-means trong mô phỏng bài
  báo là bias từng đơn vị/nhóm, triệt tiêu khi trung bình toàn panel;
  chiếu oracle không giãn (nonexpansive) từng draw khi β trong bao
  lồi; một bước luân phiên không bao giờ tăng Σ‖β̃ᵢ−Θwᵢ‖²; ví dụ Mục
  4.3 tái lập nguyên văn (trọng số (2/3,1/3,0), loại gần nhất là
  θ₃ với trọng số 0, khoảng cách² 1/4/1/4, triệt tiêu +2/3/−2/3).
- **LEMMA 1 SẮC**: đơn vị lệch cách đều hai baseline, N₁=N₂ cho đúng
  2 cực tiểu toàn cục (obj=87/16); N₁≠N₂ cực tiểu duy nhất và đơn vị
  lệch gia nhập nhóm *nhỏ hơn* (centroid dịch nhiều hơn thì mục tiêu
  thấp hơn) — hòa không phải trường hợp suy biến hiếm mà là ngưỡng
  chuyển đổi có cấu trúc.
- **K-MEANS QUẦN THỂ**: đơn vị lệch tại trọng tâm bao lồi không bao
  giờ cướp cụm (M=0→4 trên nền 3/3/3, luôn vào nhóm baseline gần
  nhất θ₃ đúng Lemma 3) nhưng bias² centroid hấp thụ tăng
  0→0,118→0,302→0,472→0,617 — pseudo-true vertex trôi xa dần trong
  khi phân hoạch vẫn "đúng". Một đơn vị lệch đủ xa thì cướp hẳn một
  cụm (kích thước [1,3,6], hai baseline gộp lại): dọc tia (3+d,d)
  phân hoạch theo baseline gần nhất giữ tới d=3 (kể cả khi baseline
  gần nhất chuyển θ₃→θ₁ ở d=2,5), gãy ở d=4 — điều kiện (d)/(g) của
  Lemma 2–3 là thật, không phải kỹ thuật chứng minh.
- **CHIẾU ORACLE THEO VỊ TRÍ**: lợi ích chiếu tập trung ở biên bao
  lồi. Tại đỉnh tỉ số MSE chiếu/OLS = 0,309 *hằng* theo thang nhiễu
  (hình nón tự đồng dạng) kèm |bias| = 0,82·a; giữa cạnh 0,750;
  tại trọng tâm tỉ số = 1,000 và bias = 0 khi nhiễu còn nằm trong
  bao lồi (chiếu là đồng nhất) — chỉ khi a đủ lớn để draw vượt biên
  mới có lợi (a=2: 0,559). Ngoài bao lồi tỉ số chỉ phụ thuộc d/a
  (đồng nhất thang): δ²=0,1 và a=0,25 đã thua 1,98×, δ²=1,6 thua
  26× ở a=0,25 — chiếu oracle tệ hơn OLS ngay khi sai số chiếu vượt
  thang nhiễu, đúng chỗ CV của bài báo phải quyết.
- **KHÔNG DUY NHẤT TRỌNG SỐ (K=4, p=2)**: mọi điểm trong kiểm tra có
  đúng 2 biểu diễn thưa và 2 trọng số tối ưu; khoảng trọng số khả
  thi rộng (tại (3/2,−1/2): w₄∈[0,0,556], w₂∈[0,0,455]) trong khi
  slope chiếu duy nhất tuyệt đối — diễn giải "phơi nhiễm loại" ở
  K=4/p=2 là không xác định ngay cả khi ước lượng slope hoàn hảo,
  khớp cảnh báo Mục 4.2/Remark 1 nhưng định lượng được độ rộng.
- **KHẢ THI N=6 LIỆT KÊ TOÀN BỘ**: một đơn vị lệch trọng tâm, a=1/2:
  MSE OLS 0,250 / K-means 0,285 / WA 0,254 / WA1 0,204 / oracle
  0,123; bias₁ WA −0,094 → WA1 −0,014 (cắt 85%, cùng chiều mức
  60–70% bài báo báo ở quy mô lớn). Lặp tiếp quá một bước: bias→~0
  nhưng MSE tăng đơn điệu 0,204→0,223 (WA5) — Remark 3 đúng và
  điểm tối ưu là đúng một bước. Nhưng chiều đảo ngược theo cấu
  trúc: nhóm chính xác thuần thì cập nhật *hại* (K-means 0,125 <
  WA 0,176 < WA1 0,194 < WA5 0,224 → OLS 0,250, lặp hội tụ về OLS
  cá nhân), còn đơn vị lệch ngoài bao lồi (5,2) thì lặp *giúp* đơn
  điệu (WA 0,570 → WA5 0,238 < OLS) trong khi oracle chiếu lên bao
  lồi thật thảm họa 1,169 — đỉnh ước lượng tự thích ứng ra ngoài
  bao lồi thật cứu estimator khả thi khỏi sai đặc tả mà oracle
  không cứu được.
- **TIÊU CHÍ THÔNG TIN**: ở N=6 IC (51) với c≤2 chọn K̂=4 gần như
  chắc chắn (phạt λ=c·Q̂₄/√T quá nhỏ vì Q̂₄ sụp do khớp nhiễu);
  cần c≈10 mới P(K̂=3)=0,81 và c=20 bắt đầu chọn thiếu. Ở quy mô
  Mục 8 (N=90): c=0,5 luôn chọn thừa; c=2 đúng nhất khi α nhỏ/vừa
  (P(K̂=3)=0,87/0,62 tại α=0,1/0,5) nhưng α=0,8 vẫn chọn thừa
  71% — đúng thiết kế cố ý của bài báo (chọn thêm nhóm khi lệch
  nhiều), và c=4 khôi phục K̂=3 ở mọi α (0,87–0,99) với giá chọn
  thiếu khi α nhỏ ở K=4. Hằng số c không phải chi tiết: nó quyết
  định IC đang ước lượng K thật hay K xấp xỉ.
- **FUZZY C-MEANS ≠ WA**: tại trọng tâm WA=(1/3,1/3,1/3) nhưng
  fuzzy m=2 cho (0,175,0,154,0,671) ở c₀=0 và vẫn (0,270,0,250,
  0,480) ở c₀=5 — fuzzy kéo trọng số về đỉnh gần nhất bất kể hình
  học bao lồi; tại đỉnh WA chính xác tuyệt đối còn fuzzy c₀=1 chỉ
  đặt 0,889. Hai mục tiêu chỉ trùng tại các đỉnh đơn vị (Remark 2)
  và lệch nhau nhiều nhất đúng ở các đơn vị trộn mà bài báo quan
  tâm.
- **METRIC LÀM LẬT BASELINE GẦN NHẤT**: β=(1,1/2) gần θ₃ nhất dưới
  M=I (4,25 so 7,25) nhưng hòa θ₁/θ₂ dưới M=diag(1,0,1) (1,625) —
  phân hoạch quần thể Lemma 3 phụ thuộc E[xᵢxᵢ′] từng đơn vị, không
  chỉ hình học slope; chiếu của (5,1) dịch (2,900,0,300)→(2,730,
  0,811) khi M=diag(1,4).
- **MC QUY MÔ MỤC 8 KHỚP ĐỊNH TÍNH BÀI BÁO**: K=3/T=20, α=0,1→0,8:
  RMSE K-means 0,176→0,588 (tốt nhất khi gần nhóm chính xác, sụp
  khi lệch nhiều), OLS hằng 0,315, WA bias₁ −0,026→−0,085, WA1 cắt
  bias còn −0,014→−0,023 và RMSE nhỏ nhất từ α≥0,5 (0,226–0,233,
  ~28% dưới OLS); nhưng α=0,1 cập nhật hại nhẹ (WA1 0,243 > WA
  0,240) và K=4 WA1 cũng thua WA ở α=0,1 (0,257 so 0,248) — một
  bước cập nhật chỉ đáng khi lệch đủ nhiều. CV tách mẫu chọn WA
  100% khi δ_out≤1 và 66% tại δ_out=2, RMSE đã chọn 0,423 gần
  oracle-choice 0,419 — CV quyết đúng chỗ chiếu bắt đầu thua.

## Chạy

```bash
python3 -m unittest discover -s tests      # 29 test, ~3 giây
python3 benchmarks/bench_hetpursuit.py     # 15 bảng, ~100 giây
```

Thư viện chuẩn thuần, Python ≥ 3.10.

## Hướng tiếp (v0.2)

Đọc Mục 6 đối chiếu tốc độ nhất quán trọng số/đỉnh và điều kiện
"đỉnh ước lượng đủ chính xác" của Proposition cải thiện OLS bằng
quét sai số đỉnh cưỡng bức; K chọn bằng IC rồi WA với K̂ ngẫu nhiên
liệt kê toàn bộ ở N=6 (phân phối chung K̂ × MSE); trọng số thưa
Δ₀ ước lượng khi p<K−1 so chiếu đầy đủ về MSE slope và độ rộng
khoảng trọng số; metric Mᵢ dị biệt trong estimator khả thi (chiếu
có trọng số (13) thay I); nhiễu tương quan chuỗi/cắt ngang yếu
(Điều kiện (46)) bằng draw khối; WA với đỉnh từ K-means mẫu thô
(21) trên (x,y) sinh thật thay analogue β̃ ở quy mô nhỏ liệt kê
được.
