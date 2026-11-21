# Isolation Forest: tóm lược bài báo (tiếng Việt)

Fei Tony Liu, Kai Ming Ting (Đại học Monash, Úc); Zhi-Hua Zhou (Đại học Nam Kinh, Trung Quốc). Hội nghị ICDM 2008.

Tài liệu này tóm lược bằng tiếng Việt nội dung bài báo gốc (`paper/IsolationForest.pdf`), giữ nguyên thứ tự các mục, hình, bảng và thuật toán. Công thức, thuật toán và số liệu được giữ đầy đủ; thuật ngữ tiếng Anh được ghi trong ngoặc ở lần xuất hiện đầu tiên.

## Tóm tắt (Abstract)

- Các phương pháp trước đây dựng "hồ sơ" (profile) của dữ liệu bình thường rồi xem điểm không khớp với hồ sơ là bất thường. Bài báo đề xuất hướng ngược lại: cô lập (isolate) trực tiếp các điểm bất thường.
- Nhờ cơ chế cô lập, iForest dùng được mẫu con (sub-sampling) có kích thước rất nhỏ, nên có độ phức tạp thời gian tuyến tính, hằng số nhỏ và tốn ít bộ nhớ.
- Kết quả thực nghiệm: iForest tốt hơn ORCA, LOF và Random Forests về AUC và thời gian, nhất là trên dữ liệu lớn. Phương pháp cũng hoạt động tốt với dữ liệu nhiều chiều có nhiều thuộc tính không liên quan, và khi tập huấn luyện không chứa điểm bất thường.

## 1 Giới thiệu (Introduction)

- Bất thường (anomaly) là dữ liệu có đặc điểm khác với dữ liệu bình thường. Các ví dụ được nêu trong bài: gian lận thẻ tín dụng, đốm lạ trong ảnh thiên văn, lưu lượng mạng bất thường do truy cập trái phép.
- Các phương pháp trước đây (thống kê [11], phân loại [1], phân cụm [5]) dựng hồ sơ cho điểm bình thường và có hai nhược điểm. Thứ nhất, mô hình được tối ưu để mô tả điểm bình thường chứ không được tối ưu cho việc phát hiện bất thường, dẫn đến báo nhầm hoặc bỏ sót nhiều. Thứ hai, chi phí tính toán cao nên chỉ phù hợp với dữ liệu nhỏ và ít chiều.
- Ý tưởng đề xuất: bất thường có hai tính chất "ít và khác" (few and different), nên dễ bị cô lập. Trên một cây phân chia dữ liệu, bất thường bị tách ra ở gần gốc, còn điểm bình thường bị tách ra ở các tầng sâu. Cây này được gọi là cây cô lập (Isolation Tree, iTree).
- Rừng cô lập (Isolation Forest, iForest) gồm nhiều iTree. Điểm có độ dài đường đi trung bình ngắn được xem là bất thường. Phương pháp chỉ có hai tham số: số cây và kích thước mẫu con. Hiệu năng hội tụ với số cây ít và mẫu nhỏ.
- Bốn điểm khác biệt so với các phương pháp dựa trên mô hình, khoảng cách [6] và mật độ [4]:
  1. Dựng được mô hình một phần (partial model): phần cây chỉ dùng để tách các điểm bình thường không cần được dựng. Mẫu nhỏ còn giúp giảm hiện tượng swamping và masking (mục 3).
  2. Không sử dụng thước đo khoảng cách hay mật độ.
  3. Độ phức tạp thời gian tuyến tính, hằng số nhỏ, ít bộ nhớ. Phương pháp tốt nhất trước đó [13] chỉ đạt thời gian gần tuyến tính và tốn nhiều bộ nhớ.
  4. Mở rộng được cho dữ liệu rất lớn và nhiều chiều.
- Bố cục bài báo: mục 2 trình bày iTree và điểm bất thường; mục 3 trình bày swamping và masking; mục 4 trình bày thuật toán; mục 5 trình bày thực nghiệm; mục 6 thảo luận; mục 7 kết luận.

## 2 Cô lập và cây cô lập (Isolation and Isolation Trees)

- Cô lập là tách một điểm khỏi các điểm còn lại. Khi phân chia ngẫu nhiên và đệ quy cho đến khi mọi điểm được tách riêng, bất thường có đường đi ngắn hơn vì (a) số lượng ít nên cần ít lần phân chia, (b) giá trị khác biệt nên dễ bị tách ra ngay ở các lần phân chia đầu.
- Hình 1 (dữ liệu phân phối Gauss gồm 135 điểm): mỗi lần phân chia chọn ngẫu nhiên một thuộc tính, rồi chọn ngẫu nhiên giá trị chia nằm giữa giá trị nhỏ nhất và lớn nhất của thuộc tính đó. (a) Điểm bình thường x_i cần 12 lần phân chia. (b) Điểm bất thường x_o cần 4 lần. (c) Khi lấy trung bình trên nhiều cây, với 1000 cây, độ dài đường đi của x_o hội tụ về 4.02 và của x_i hội tụ về 12.82.

Định nghĩa iTree. Mỗi nút T là nút ngoài (lá, không có con) hoặc nút trong có một phép kiểm tra và đúng hai nút con (T_l, T_r). Phép kiểm tra gồm thuộc tính q và giá trị chia p: điểm thỏa q < p đi vào T_l, các điểm còn lại đi vào T_r.

- Dựng iTree từ mẫu X = {x_1, ..., x_n} (d chiều): phân chia đệ quy với q và p ngẫu nhiên cho đến khi (i) đạt giới hạn chiều cao, (ii) |X| = 1, hoặc (iii) mọi điểm trong X có giá trị giống nhau.
- iTree là cây nhị phân đầy đủ (mỗi nút có 0 hoặc 2 nút con). Nếu các điểm khác nhau và cây phát triển hoàn toàn thì cây có n lá, n − 1 nút trong, tổng cộng 2n − 1 nút, nên bộ nhớ tăng tuyến tính theo n.
- Bài toán phát hiện bất thường được phát biểu dưới dạng xếp hạng các điểm theo độ dài đường đi hoặc điểm bất thường; các điểm bất thường đứng đầu danh sách.

Định nghĩa độ dài đường đi h(x): số cạnh mà x đi qua từ nút gốc cho đến khi dừng tại một nút ngoài.

- Vấn đề chuẩn hóa: chiều cao lớn nhất của iTree tăng theo bậc n, còn chiều cao trung bình tăng theo bậc log n [7]. Chuẩn hóa h(x) bằng một trong hai đại lượng này đều không phù hợp, vì kết quả hoặc không bị chặn, hoặc không so sánh trực tiếp được.
- iTree có cấu trúc tương đương cây nhị phân tìm kiếm (Binary Search Tree, BST), nên tác giả sử dụng kết quả phân tích đã có của BST.

Bảng 1. Tương đương giữa iTree và BST

| iTree | BST |
|---|---|
| Cây nhị phân đầy đủ | Cây nhị phân đầy đủ |
| Dừng tại nút ngoài | Tìm kiếm không thành công |
| Không áp dụng | Tìm kiếm thành công |

Độ dài trung bình của một lần tìm kiếm không thành công trong BST với n điểm ([9], mục 10.3.3):

```
c(n) = 2H(n − 1) − (2(n − 1) / n)        (1)
H(i) ≈ ln(i) + 0.5772156649              (hằng số Euler)
```

c(n) được dùng để chuẩn hóa h(x). Điểm bất thường của x:

```
s(x, n) = 2^( −E(h(x)) / c(n) )          (2)
```

trong đó E(h(x)) là trung bình của h(x) trên các cây.

- Khi E(h(x)) → c(n) thì s → 0.5; khi E(h(x)) → 0 thì s → 1; khi E(h(x)) → n − 1 thì s → 0. s đơn điệu theo h(x), và 0 < s ≤ 1.
- Diễn giải: điểm có s rất gần 1 chắc chắn là bất thường; điểm có s nhỏ hơn đáng kể so với 0.5 có thể xem là bình thường; nếu mọi điểm đều có s ≈ 0.5 thì mẫu không có bất thường rõ rệt.
- Hình 2: đường cong biểu diễn s theo E(h(x)), đi qua các điểm (0, 1) và (c(n), 0.5) với mọi n.
- Hình 3: bản đồ đường đồng mức của s cho dữ liệu Gauss gồm 64 điểm (tạo bằng cách cho một lưới điểm đi qua các cây), có các đường s = 0.5, 0.6, 0.7; ba điểm có s ≥ 0.6 là các bất thường tiềm năng.

## 3 Đặc điểm của cây cô lập (Characteristic of Isolation Trees)

- Mỗi cây đóng vai trò như một "chuyên gia" nhắm vào những bất thường khác nhau. Vì không cần tách hết các điểm bình thường, iForest dùng mô hình một phần và mẫu nhỏ.
- Khác với các phương pháp trước, phương pháp cô lập hoạt động tốt nhất khi mẫu nhỏ: với mẫu lớn, các điểm bình thường chen vào làm cản trở việc tách bất thường. Mẫu con được lấy ngẫu nhiên, không hoàn lại.
- Swamping (nhấn chìm): nhận nhầm điểm bình thường thành bất thường. Khi điểm bình thường nằm sát bất thường, số lần phân chia cần để tách bất thường tăng lên.
- Masking (che lấp): bất thường có số lượng lớn đến mức che giấu lẫn nhau. Cụm bất thường lớn và dày đặc cũng làm tăng số lần phân chia.
- Cả hai hiện tượng đều xuất phát từ lượng dữ liệu quá lớn. Lấy mẫu con làm giảm cả hai vì (1) kích thước dữ liệu được kiểm soát và (2) mỗi cây làm việc với một nhóm bất thường khác nhau, có khi không chứa bất thường nào.
- Hình 4: (a) dữ liệu Mulcross gồm 4096 điểm, hai cụm bất thường (tam giác) dày đặc hơn các điểm bình thường (tròn) và có điểm bình thường xen quanh; (b) mẫu con 128 điểm, các điểm xen quanh không còn, cụm bất thường nhỏ lại. AUC tăng từ 0.67 (toàn bộ dữ liệu) lên 0.91 (mẫu 128 điểm).

## 4 Phát hiện bất thường bằng iForest (Anomaly Detection using iForest)

Phương pháp gồm hai giai đoạn: giai đoạn huấn luyện dựng các cây từ các mẫu con; giai đoạn đánh giá cho các điểm cần kiểm tra đi qua các cây để tính điểm bất thường.

### 4.1 Giai đoạn huấn luyện (Training Stage)

- Giới hạn chiều cao l = ceiling(log₂ ψ), xấp xỉ chiều cao trung bình của cây [7]. Cây chỉ cần phát triển đến chiều cao này vì phương pháp chỉ quan tâm đến các điểm có đường đi ngắn hơn trung bình.

Thuật toán 1: iForest(X, t, ψ)

```
Vào: X dữ liệu, t số cây, ψ kích thước mẫu con
Ra:  t cây iTree
1  Forest ← rỗng
2  l ← ceiling(log2 ψ)
3  lặp t lần:
4      X' ← lấy ngẫu nhiên ψ điểm từ X
5      thêm iTree(X', 0, l) vào Forest
6  trả về Forest
```

Thuật toán 2: iTree(X, e, l)

```
Vào: X dữ liệu, e chiều cao hiện tại, l giới hạn chiều cao
Ra:  một iTree
1  nếu e ≥ l hoặc |X| ≤ 1:
2      trả về nút ngoài, ghi Size = |X|
3  ngược lại:
4      chọn ngẫu nhiên thuộc tính q trong các thuộc tính của X
5      chọn ngẫu nhiên p giữa min và max của q trong X
6      X_l ← các điểm có q < p
7      X_r ← các điểm có q ≥ p
8      trả về nút trong gồm: Left = iTree(X_l, e+1, l), Right = iTree(X_r, e+1, l),
                             SplitAtt = q, SplitValue = p
```

- Chọn ψ: khi ψ đạt đến một mức đủ lớn, tăng thêm chỉ làm tốn thời gian và bộ nhớ mà không cải thiện kết quả. ψ = 2⁸ = 256 thường đủ và là giá trị mặc định (phân tích ở mục 5.2).
- Chọn t: độ dài đường đi thường hội tụ trước 100 cây; giá trị mặc định là t = 100.
- Độ phức tạp của giai đoạn huấn luyện: O(tψ log ψ).

### 4.2 Giai đoạn đánh giá (Evaluating Stage)

- h(x) trên mỗi cây được tính bằng hàm PathLength: đếm số cạnh từ nút gốc đến nút dừng. Nếu điểm dừng tại một lá còn nhiều hơn một điểm (Size > 1), giá trị c(Size) được cộng thêm để bù cho phần cây chưa được dựng do giới hạn chiều cao.
- Sau khi có h(x) trên mọi cây, s(x, ψ) được tính theo công thức (2). Độ phức tạp O(nt log ψ), với n là số điểm cần đánh giá.
- Để lấy m bất thường hàng đầu, các điểm được sắp xếp giảm dần theo s và chọn m điểm đầu tiên.

Thuật toán 3: PathLength(x, T, e)

```
Vào: x một điểm, T một iTree, e độ dài hiện tại (bằng 0 ở lần gọi đầu)
Ra:  độ dài đường đi của x
1  nếu T là nút ngoài: trả về e + c(T.size)
2  a ← T.splitAtt
3  nếu x_a < T.splitValue: trả về PathLength(x, T.left, e + 1)
4  ngược lại:              trả về PathLength(x, T.right, e + 1)
```

## 5 Đánh giá thực nghiệm (Empirical Evaluation)

Bài báo thực hiện bốn thí nghiệm:

1. So sánh với ORCA [3], LOF và Random Forests (RF) [12]. Trong văn bản gốc, LOF được trích dẫn với số [6], trong khi danh mục tài liệu tham khảo xếp LOF ở mục [4].
2. Khảo sát ảnh hưởng của kích thước mẫu con trên hai bộ dữ liệu lớn nhất.
3. Dữ liệu nhiều chiều: chọn thuộc tính bằng một kiểm định đơn biến trên mỗi mẫu con trước khi dựng cây.
4. Huấn luyện chỉ với điểm bình thường.

Độ đo: AUC và thời gian CPU thực tế. Các thí nghiệm chạy đơn luồng ở tốc độ 2.3GHz trên cụm máy Linux của VPAC.

Cấu hình các phương pháp so sánh:

- ORCA: dựa trên k láng giềng gần nhất (k-nn); dùng ngẫu nhiên hóa và luật cắt tỉa để giảm độ phức tạp O(n²) xuống gần tuyến tính; k = 5. N là số bất thường được báo cáo. N nhỏ giúp ORCA chạy nhanh hơn, nhưng AUC đòi hỏi điểm số cho mọi điểm; với giá trị mặc định N = 30, mọi bộ dữ liệu trên 1000 điểm cho AUC xấp xỉ 0.5, nên tác giả chọn N = n/8. Thời gian của ORCA không tính bước tiền xử lý "dprep".
- LOF: k = 10.
- RF: t = 100, các tham số khác để mặc định. Vì RF là phương pháp có giám sát, tác giả làm theo [12]: sinh dữ liệu tổng hợp bằng cách lấy mẫu đều giữa giá trị nhỏ nhất và lớn nhất của mọi thuộc tính để làm lớp thứ hai; sau khi dựng cây, tính độ gần (proximity) giữa các điểm; điểm có độ gần thấp với mọi điểm khác được xem là bất thường.

Dữ liệu: 11 bộ dữ liệu thực và 1 bộ dữ liệu tổng hợp, đều có lớp bất thường đã biết và đã được dùng trong các nghiên cứu về phát hiện bất thường. Http và Smtp là hai tập con lớn nhất của KDD CUP 99 (theo [14]); Annthyroid, Arrhythmia, Breastw, ForestCover, Ionosphere, Pima, Satellite và Shuttle lấy từ UCI [2]; Mammography do Aleksandar Lazarevic cung cấp; Mulcross được sinh bằng bộ sinh [10] với tỉ lệ bất thường 10%, hệ số khoảng cách 2 và 2 cụm bất thường. Chỉ các thuộc tính liên tục được giữ lại; thuộc tính định danh và nhị phân bị loại bỏ. Nhãn chỉ được dùng để tính AUC, không dùng khi huấn luyện.

Bảng 2. Các bộ dữ liệu (n là số điểm, d là số chiều, trong ngoặc là tỉ lệ bất thường)

| | n | d | Lớp bất thường |
|---|---:|---:|---|
| Http (KDDCUP99) | 567497 | 3 | tấn công (0.4%) |
| ForestCover | 286048 | 10 | lớp 4 (0.9%) so với lớp 2 |
| Mulcross | 262144 | 4 | 2 cụm (10%) |
| Smtp (KDDCUP99) | 95156 | 3 | tấn công (0.03%) |
| Shuttle | 49097 | 9 | các lớp 2, 3, 5, 6, 7 (7%) |
| Mammography | 11183 | 6 | lớp 1 (2%) |
| Annthyroid | 6832 | 6 | các lớp 1, 2 (7%) |
| Satellite | 6435 | 36 | 3 lớp nhỏ nhất (32%) |
| Pima | 768 | 8 | dương tính (35%) |
| Breastw | 683 | 9 | ác tính (35%) |
| Arrhythmia | 452 | 274 | các lớp 03, 04, 05, 07, 08, 09, 14, 15 (15%) |
| Ionosphere | 351 | 32 | bad (36%) |

### 5.1 So sánh với ORCA, LOF và Random Forests

- iForest chính xác hơn và nhanh hơn ORCA trên mọi bộ dữ liệu có hơn 1000 điểm. Chênh lệch thời gian rất lớn trên dữ liệu lớn vì iForest không tính khoảng cách giữa từng cặp điểm, dù ORCA chỉ báo cáo n/8 điểm còn iForest xếp hạng toàn bộ n điểm.
- Theo tác giả, iForest có AUC tốt hơn LOF trên 7/8 bộ và tốt hơn RF trên cả 4 bộ đã thử, đồng thời nhanh hơn LOF và RF trên mọi bộ. Tuy nhiên, số liệu trong Bảng 3 cho thấy iForest và RF có AUC bằng nhau trên Ionosphere (0.85), và trên Arrhythmia RF chạy nhanh hơn iForest (2.32 giây so với 2.98 giây).
- Hình 5 (Arrhythmia, Satellite): AUC hội tụ khi t còn nhỏ, nên có thể giảm t để rút ngắn thời gian chạy.
- Http và Mulcross có các cụm bất thường lớn, mật độ bằng hoặc cao hơn các điểm bình thường (masking), nên ORCA cho kết quả kém. Tăng k lên 150 không cải thiện kết quả. Tác giả kết luận các phương pháp k-nn chỉ phát hiện được các cụm bất thường có mật độ thấp và ít hơn k điểm, trong khi tăng k làm thời gian chạy quá lớn đối với dữ liệu lớn.

Bảng 3. AUC và thời gian (giây). Giá trị in đậm là tốt nhất. NA là không có kết quả.

| | AUC iForest | AUC ORCA | AUC LOF | AUC RF | iForest huấn luyện | iForest đánh giá | iForest tổng | ORCA | LOF | RF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Http (KDDCUP99) | **1.00** | 0.36 | NA | NA | 0.25 | 15.33 | **15.58** | 9487.47 | NA | NA |
| ForestCover | **0.88** | 0.83 | NA | NA | 0.76 | 15.57 | **16.33** | 6995.17 | NA | NA |
| Mulcross | **0.97** | 0.33 | NA | NA | 0.26 | 12.26 | **12.52** | 2512.20 | NA | NA |
| Smtp (KDDCUP99) | **0.88** | 0.80 | NA | NA | 0.14 | 2.58 | **2.72** | 267.45 | NA | NA |
| Shuttle | **1.00** | 0.60 | 0.55 | NA | 0.30 | 2.83 | **3.13** | 156.66 | 7489.74 | NA |
| Mammography | **0.86** | 0.77 | 0.67 | NA | 0.16 | 0.50 | **0.66** | 4.49 | 14647.00 | NA |
| Annthyroid | **0.82** | 0.68 | 0.72 | NA | 0.15 | 0.36 | **0.51** | 2.32 | 72.02 | NA |
| Satellite | **0.71** | 0.65 | 0.52 | NA | 0.46 | 1.17 | **1.63** | 8.51 | 217.39 | NA |
| Pima | 0.67 | **0.71** | 0.49 | 0.65 | 0.17 | 0.11 | 0.28 | **0.06** | 1.14 | 4.98 |
| Breastw | **0.99** | 0.98 | 0.37 | 0.97 | 0.17 | 0.11 | 0.28 | **0.04** | 1.77 | 3.10 |
| Arrhythmia | **0.80** | 0.78 | 0.73 | 0.60 | 2.12 | 0.86 | 2.98 | **0.49** | 6.35 | 2.32 |
| Ionosphere | 0.85 | **0.92** | 0.89 | 0.85 | 0.33 | 0.15 | 0.48 | **0.04** | 0.64 | 0.83 |

Lý do thiếu kết quả (chú thích Bảng 3): LOF có chi phí tính toán quá lớn trên các bộ dữ liệu rất lớn; RF cần bộ nhớ cỡ (2n)² cho ma trận độ gần.

### 5.2 Phân tích hiệu quả (Efficiency Analysis)

- Trên Http và ForestCover, ψ được thay đổi với các giá trị 2, 4, 8, ..., 32768.
- Hình 6: AUC hội tụ rất nhanh, gần tối ưu tại ψ = 128 (Http) và ψ = 512 (ForestCover), chỉ bằng 0.00045 và 0.0018 lượng dữ liệu gốc. Sau đó AUC chỉ dao động trong khoảng ±0.0014 và ±0.023. Thời gian tăng rất ít khi ψ tăng từ 4 đến 8192.
- Kết luận của mục: ψ nhỏ đã cho AUC cao và thời gian thấp.

### 5.3 Dữ liệu nhiều chiều (High Dimensional Data)

- Trong không gian nhiều chiều, khoảng cách mất khả năng phân biệt đối với các phương pháp dựa trên khoảng cách; iForest cũng chịu ảnh hưởng của hiện tượng này (curse of dimensionality).
- Thí nghiệm: thêm 506 thuộc tính nhiễu phân phối đều trên [0, 1] vào Mammography và Annthyroid, thành 512 thuộc tính. Trước khi dựng mỗi cây, các thuộc tính được xếp hạng trên mẫu con theo Kurtosis (độ nhọn, nhạy với sự có mặt của bất thường), và cây được dựng trên không gian con gồm các thuộc tính có thứ hạng cao nhất. Có thể dùng tiêu chí khác như kiểm định Grubb; mục tiêu của thí nghiệm là cho thấy iForest kết hợp được với một bộ chọn thuộc tính.
- Hình 7: thời gian luôn dưới 30 giây; AUC đạt cao nhất khi kích thước không gian con bằng số thuộc tính gốc, xấp xỉ AUC của ORCA trên dữ liệu gốc; iForest trên dữ liệu gốc vẫn cao hơn một chút. ORCA trên dữ liệu 512 chiều chỉ đạt AUC xấp xỉ 0.5 và mất hơn 100 giây.

### 5.4 Huấn luyện chỉ với điểm bình thường (Training using normal instances only)

- Http và ForestCover được chia ngẫu nhiên thành phần huấn luyện và phần đánh giá; quá trình được lặp 10 lần và lấy AUC trung bình.
- Http: AUC giảm từ 0.9997 (huấn luyện có bất thường) xuống 0.9919 (không có bất thường). ForestCover: AUC giảm từ 0.8817 xuống 0.8802.
- Khi tăng ψ từ 256 lên 8192 (Http) và 512 (ForestCover) với tập huấn luyện không có bất thường, AUC đạt lại 0.9997 và 0.884.

## 6 Thảo luận (Discussion)

- Kích thước mẫu nhỏ cho phép vận hành hệ thống phát hiện bất thường trực tuyến với ít bộ nhớ: với ψ = 256, mỗi cây có tối đa 511 nút, nên mô hình cần ít hơn 511·t·b byte (b là kích thước một nút).
- Độ phức tạp huấn luyện O(tψ log ψ), đánh giá O(nt log ψ). Trên Http (ψ = 256, t = 100, đánh giá 283,748 điểm), tổng thời gian là 7.6 giây; khi tăng ψ lên 64 lần (16384), thời gian là 11.9 giây (gấp 1.6 lần).
- Tốc độ cao và yêu cầu bộ nhớ thấp là kết quả của mô hình một phần và mẫu nhỏ.

## 7 Kết luận (Conclusions)

- iForest cô lập bất thường thay vì dựng hồ sơ cho điểm bình thường; nhờ tính chất "ít và khác", bất thường bị tách ra ở gần gốc cây.
- Nhờ mô hình một phần và mẫu nhỏ, phương pháp có độ phức tạp thời gian tuyến tính, hằng số nhỏ, ít bộ nhớ, phù hợp với dữ liệu lớn.
- iForest tốt hơn ORCA, LOF và RF về AUC và thời gian, nhất là trên dữ liệu lớn, và hội tụ với số cây nhỏ.
- Với dữ liệu nhiều chiều có nhiều thuộc tính không liên quan, iForest đạt kết quả tốt trong thời gian ngắn khi kết hợp với một bộ chọn thuộc tính; phương pháp cũng hoạt động tốt khi tập huấn luyện không chứa bất thường.

## Lời cảm ơn (Acknowledgements)

Các tác giả cảm ơn VPAC về hạ tầng tính toán; Z.-H. Zhou được tài trợ bởi NSFC và JiangsuSF.

## Tài liệu tham khảo (References)

[1] Abe, Zadrozny, Langford. Outlier detection by active learning. KDD 2006.
[2] Asuncion, Newman. UCI machine learning repository, 2007.
[3] Bay, Schwabacher. Mining distance-based outliers in near linear time with randomization and a simple pruning rule. KDD 2003.
[4] Breunig, Kriegel, Ng, Sander. LOF: identifying density-based local outliers. ACM SIGMOD Record, 2000.
[5] He, Xu, Deng. Discovering cluster-based local outliers. Pattern Recognition Letters, 2003.
[6] Knorr, Ng. Algorithms for mining distance-based outliers in large datasets. VLDB 1998.
[7] Knuth. The Art of Computer Programming, Vol. 3: Sorting and Searching, 2nd ed., 1998.
[8] Murphy. On Tests for Outlying Observations. PhD thesis, Princeton, 1951.
[9] Preiss. Data Structures and Algorithms with Object-Oriented Design Patterns in Java. Wiley, 1999.
[10] Rocke, Woodruff. Identification of outliers in multivariate data. JASA, 1996.
[11] Rousseeuw, Van Driessen. A fast algorithm for the minimum covariance determinant estimator. Technometrics, 1999.
[12] Shi, Horvath. Unsupervised learning with random forest predictors. JCGS, 2006.
[13] Wu, Jermaine. Outlier detection by sampling with accuracy guarantees. KDD 2006.
[14] Yamanishi, Takeuchi, Williams, Milne. On-line unsupervised outlier detection using finite mixtures with discounting learning algorithms. KDD 2000.
