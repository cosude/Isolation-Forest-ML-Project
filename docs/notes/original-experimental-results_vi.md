# Thực nghiệm của bài báo

Liu, Ting và Zhou (2008) đánh giá iForest qua bốn thí nghiệm ở mục 5 của bài báo. Các phần dưới đây trình bày mục tiêu của từng thí nghiệm, dữ liệu, độ đo, phương pháp so sánh, quy trình đánh giá và kết quả chính mà tác giả báo cáo.

## Mục tiêu các thí nghiệm

| Mục trong bài báo | Mục tiêu | Dữ liệu sử dụng |
|---|---|---|
| 5.1 | So sánh độ chính xác và thời gian chạy của iForest với ORCA, LOF và Random Forests (RF) | Cả 12 bộ |
| 5.2 | Khảo sát ảnh hưởng của kích thước mẫu con ψ đến AUC và thời gian chạy | Http, ForestCover |
| 5.3 | Đánh giá iForest trên dữ liệu có nhiều thuộc tính nhiễu | Mammography, Annthyroid (thêm 506 thuộc tính nhiễu) |
| 5.4 | Đánh giá iForest khi tập huấn luyện chỉ chứa điểm bình thường | Http, ForestCover |

Thí nghiệm 5.1 là phép so sánh chính của bài báo; ba thí nghiệm còn lại lần lượt kiểm tra từng tính chất riêng của iForest.

## Bộ dữ liệu

Bài báo dùng 11 bộ dữ liệu thực và 1 bộ dữ liệu tổng hợp. Mỗi bộ đều có nhãn cho biết điểm nào là bất thường, và đều đã được các nghiên cứu trước dùng để đánh giá phương pháp phát hiện bất thường.

- Http và Smtp là hai tập con lớn nhất của dữ liệu phát hiện xâm nhập mạng KDD Cup 1999, được lấy theo cách của Yamanishi và cộng sự (2000).
- Annthyroid, Arrhythmia, Breastw (Wisconsin Breast Cancer), ForestCover (Forest Cover Type), Ionosphere, Pima, Satellite và Shuttle được lấy từ kho dữ liệu UCI (Asuncion và Newman, 2007).
- Mammography do Aleksandar Lazarevic cung cấp.
- Mulcross được sinh bằng bộ sinh dữ liệu của Rocke và Woodruff (1996), tạo ra một phân phối chuẩn nhiều chiều kèm một số cụm bất thường. Tác giả đặt tỉ lệ bất thường 10%, hệ số khoảng cách 2 (khoảng cách giữa tâm cụm bình thường và tâm các cụm bất thường) và 2 cụm bất thường.

Phần lớn các bộ dữ liệu thực vốn là dữ liệu phân loại. Tác giả chọn một hoặc vài lớp hiếm làm lớp bất thường, các lớp còn lại được xem là bình thường. Bảng 1 liệt kê các bộ dữ liệu theo kích thước giảm dần, với n là số điểm và d là số thuộc tính.

Bảng 1. Các bộ dữ liệu (theo Bảng 2 của bài báo)

| Bộ dữ liệu | n | d | Nhóm được coi là bất thường (tỉ lệ) |
|---|---:|---:|---|
| Http (KDD Cup 99) | 567,497 | 3 | Kết nối tấn công (0.4%) |
| ForestCover | 286,048 | 10 | Lớp 4 (0.9%), lớp 2 làm dữ liệu bình thường |
| Mulcross | 262,144 | 4 | 2 cụm bất thường (10%) |
| Smtp (KDD Cup 99) | 95,156 | 3 | Kết nối tấn công (0.03%) |
| Shuttle | 49,097 | 9 | Các lớp 2, 3, 5, 6, 7 (7%) |
| Mammography | 11,183 | 6 | Lớp 1 (2%) |
| Annthyroid | 6,832 | 6 | Lớp 1 và 2 (7%) |
| Satellite | 6,435 | 36 | 3 lớp nhỏ nhất (32%) |
| Pima | 768 | 8 | Nhóm dương tính (35%) |
| Breastw | 683 | 9 | Khối u ác tính (35%) |
| Arrhythmia | 452 | 274 | Các lớp 03, 04, 05, 07, 08, 09, 14, 15 (15%) |
| Ionosphere | 351 | 32 | Tín hiệu "bad" (36%) |

Tác giả chỉ giữ các thuộc tính có giá trị liên tục và loại bỏ mọi thuộc tính định danh (giá trị là nhãn) và nhị phân. Nhãn bất thường được xem là không có ở giai đoạn huấn luyện và chỉ được dùng khi đánh giá để tính AUC.

Tỉ lệ bất thường giữa các bộ dữ liệu chênh lệch lớn: Smtp chỉ có 0.03%, trong khi Pima, Breastw và Ionosphere có từ 35% đến 36%.

## Độ đo

Mọi thí nghiệm đều báo cáo hai độ đo.

AUC (Area Under the ROC Curve, diện tích dưới đường cong ROC). Mỗi phương pháp gán cho mỗi điểm một điểm số bất thường, sau đó các điểm được xếp hạng theo điểm số này. AUC bằng xác suất để một điểm bất thường chọn ngẫu nhiên được xếp trên một điểm bình thường chọn ngẫu nhiên. AUC = 1 nghĩa là mọi điểm bất thường đều được xếp trên mọi điểm bình thường, còn AUC = 0.5 tương đương với xếp hạng ngẫu nhiên. AUC đánh giá toàn bộ thứ hạng mà không cần chọn ngưỡng và không bị ảnh hưởng bởi sự mất cân bằng giữa hai lớp. Chẳng hạn, trên Smtp, một mô hình gán mọi điểm là bình thường vẫn đạt độ chính xác 99.97% nhưng không phát hiện được điểm bất thường nào.

Thời gian xử lý là thời gian CPU thực tế tính bằng giây, gồm cả thời gian huấn luyện và đánh giá. Với ORCA, tác giả không tính thời gian của bước tiền xử lý "dprep". Các thí nghiệm chạy đơn luồng trên một cụm máy Linux 2.3 GHz của VPAC (Victorian Partnership for Advanced Computing).

## Phương pháp so sánh và cấu hình

Bảng 2. Các phương pháp trong thí nghiệm 5.1

| Phương pháp | Ý tưởng | Cấu hình |
|---|---|---|
| iForest | Cô lập từng điểm bằng các phép phân chia ngẫu nhiên; điểm bị cô lập sau ít lần phân chia có khả năng cao là bất thường | t = 100 cây, ψ = 256 điểm mỗi cây, chiều cao tối đa ⌈log₂ψ⌉ = 8 |
| ORCA (Bay và Schwabacher, 2003) | Dựa trên khoảng cách tới k láng giềng gần nhất; kết hợp lấy mẫu ngẫu nhiên và luật cắt tỉa để giảm chi phí O(n²) xuống gần tuyến tính | k = 5, N = n/8 |
| LOF (Breunig và cộng sự, 2000) | So sánh mật độ quanh một điểm với mật độ quanh các láng giềng của nó | k = 10 |
| RF (Shi và Horvath, 2006) | Huấn luyện rừng cây phân biệt dữ liệu thật với dữ liệu tổng hợp, sau đó đo độ gần giữa các điểm (tần suất hai điểm rơi vào cùng một lá); điểm có độ gần thấp với mọi điểm khác được xem là bất thường | t = 100, các tham số khác để mặc định |

Tham số N của ORCA là số điểm bất thường được báo cáo. N càng nhỏ thì ORCA cắt tỉa càng nhiều và chạy càng nhanh, nhưng AUC đòi hỏi điểm số của mọi điểm nên N không thể quá nhỏ. Với thiết lập mặc định của ORCA (k = 5, N = 30), mọi bộ dữ liệu trên 1000 điểm đều cho AUC xấp xỉ 0.5; vì vậy tác giả chọn N = n/8.

RF là phương pháp học có giám sát. Để áp dụng cho bài toán không có nhãn, tác giả làm theo Shi và Horvath (2006): sinh một lớp dữ liệu tổng hợp bằng cách lấy mẫu đều trong khoảng từ giá trị nhỏ nhất đến giá trị lớn nhất của mỗi thuộc tính, sau đó huấn luyện rừng cây phân biệt hai lớp.

## Quy trình đánh giá

Thí nghiệm 5.1. Bốn phương pháp được chạy trên cả 12 bộ dữ liệu, ghi lại AUC và thời gian. LOF và RF không có kết quả trên các bộ dữ liệu lớn: LOF không hoàn thành trong thời gian hợp lý, còn RF cần bộ nhớ cỡ (2n)² cho ma trận độ gần. Tác giả chạy thêm ORCA với k = 150 trên Http và Mulcross, đồng thời khảo sát AUC của iForest theo số cây t trên Arrhythmia và Satellite (Hình 5 của bài báo).

Thí nghiệm 5.2. Trên Http và ForestCover, ψ được thay đổi theo các lũy thừa của 2 từ 2 đến 32768; với mỗi giá trị, tác giả ghi lại AUC và thời gian xử lý.

Thí nghiệm 5.3. Mammography và Annthyroid được thêm 506 thuộc tính nhiễu có phân phối đều trên [0, 1], thành 512 thuộc tính. Trước khi dựng mỗi cây, tác giả xếp hạng các thuộc tính trên mẫu con theo độ nhọn (kurtosis), một thống kê đo mức độ nhọn của phân phối một thuộc tính và nhạy với sự có mặt của điểm bất thường. Mỗi cây chỉ được dựng trên không gian con gồm các thuộc tính có thứ hạng cao nhất. Kích thước không gian con được thay đổi để khảo sát sự biến thiên của AUC và thời gian; ORCA được chạy trên cùng dữ liệu để so sánh.

Thí nghiệm 5.4. Http và ForestCover được chia ngẫu nhiên thành hai phần, một phần để huấn luyện và một phần để đánh giá, nên AUC được tính trên dữ liệu mà mô hình chưa dùng khi huấn luyện. Tác giả so sánh hai trường hợp: tập huấn luyện có cả điểm bất thường, và tập huấn luyện đã loại bỏ toàn bộ điểm bất thường. Quá trình được lặp 10 lần và AUC được lấy trung bình.

## Kết quả chính

### So sánh với ORCA, LOF và RF

Bảng 3. AUC của các phương pháp (theo Bảng 3 của bài báo; NA là không có kết quả)

| Bộ dữ liệu | iForest | ORCA | LOF | RF |
|---|---:|---:|---:|---:|
| Http | 1.00 | 0.36 | NA | NA |
| ForestCover | 0.88 | 0.83 | NA | NA |
| Mulcross | 0.97 | 0.33 | NA | NA |
| Smtp | 0.88 | 0.80 | NA | NA |
| Shuttle | 1.00 | 0.60 | 0.55 | NA |
| Mammography | 0.86 | 0.77 | 0.67 | NA |
| Annthyroid | 0.82 | 0.68 | 0.72 | NA |
| Satellite | 0.71 | 0.65 | 0.52 | NA |
| Pima | 0.67 | 0.71 | 0.49 | 0.65 |
| Breastw | 0.99 | 0.98 | 0.37 | 0.97 |
| Arrhythmia | 0.80 | 0.78 | 0.73 | 0.60 |
| Ionosphere | 0.85 | 0.92 | 0.89 | 0.85 |

Bảng 4. Thời gian xử lý tính bằng giây (theo Bảng 3 của bài báo). Cột cuối là tỉ số giữa thời gian của ORCA và thời gian tổng của iForest, do nhóm tính từ số liệu của bài báo.

| Bộ dữ liệu | iForest huấn luyện | iForest đánh giá | iForest tổng | ORCA | LOF | RF | ORCA / iForest |
|---|---:|---:|---:|---:|---:|---:|---:|
| Http | 0.25 | 15.33 | 15.58 | 9487.47 | NA | NA | 609 |
| ForestCover | 0.76 | 15.57 | 16.33 | 6995.17 | NA | NA | 428 |
| Mulcross | 0.26 | 12.26 | 12.52 | 2512.20 | NA | NA | 201 |
| Smtp | 0.14 | 2.58 | 2.72 | 267.45 | NA | NA | 98 |
| Shuttle | 0.30 | 2.83 | 3.13 | 156.66 | 7489.74 | NA | 50 |
| Mammography | 0.16 | 0.50 | 0.66 | 4.49 | 14647.00 | NA | 6.8 |
| Annthyroid | 0.15 | 0.36 | 0.51 | 2.32 | 72.02 | NA | 4.5 |
| Satellite | 0.46 | 1.17 | 1.63 | 8.51 | 217.39 | NA | 5.2 |
| Pima | 0.17 | 0.11 | 0.28 | 0.06 | 1.14 | 4.98 | 0.21 |
| Breastw | 0.17 | 0.11 | 0.28 | 0.04 | 1.77 | 3.10 | 0.14 |
| Arrhythmia | 2.12 | 0.86 | 2.98 | 0.49 | 6.35 | 2.32 | 0.16 |
| Ionosphere | 0.33 | 0.15 | 0.48 | 0.04 | 0.64 | 0.83 | 0.08 |

Về độ chính xác, iForest đạt AUC cao nhất trên 10 trong 12 bộ dữ liệu. ORCA chỉ cao hơn trên hai bộ nhỏ là Pima (0.71 so với 0.67) và Ionosphere (0.92 so với 0.85). Trên cả 8 bộ có hơn 1000 điểm, iForest vừa chính xác hơn vừa nhanh hơn ORCA. So với LOF, iForest cao hơn trên 7 trong 8 bộ mà LOF có kết quả; LOF chỉ cao hơn trên Ionosphere (0.89 so với 0.85). Bài báo khẳng định iForest tốt hơn RF trên cả bốn bộ mà RF có kết quả, tuy nhiên Bảng 3 cho thấy hai phương pháp có AUC bằng nhau trên Ionosphere (0.85).

Chênh lệch AUC lớn nhất xuất hiện ở Http (1.00 so với 0.36 của ORCA) và Mulcross (0.97 so với 0.33). Theo tác giả, ở hai bộ này các điểm bất thường tạo thành cụm lớn, có mật độ bằng hoặc cao hơn các điểm bình thường. Đây là hiện tượng che lấp (masking): số điểm bất thường lớn đến mức chúng che giấu lẫn nhau. Các phương pháp dựa trên k láng giềng như ORCA chỉ phát hiện được các cụm bất thường có mật độ thấp và ít hơn k điểm. Khi tăng k lên 150, kết quả gần như không đổi, còn tăng k hơn nữa thì thời gian chạy quá lớn đối với dữ liệu lớn.

Về thời gian, trên các bộ có hơn 1000 điểm, ORCA chậm hơn iForest từ khoảng 4.5 lần (Annthyroid) đến khoảng 609 lần (Http), và chênh lệch tăng theo kích thước dữ liệu, dù ORCA chỉ báo cáo n/8 điểm còn iForest tính điểm cho toàn bộ n điểm. Trên bốn bộ dưới 1000 điểm, ORCA chạy nhanh hơn iForest. LOF chậm hơn iForest trên cả 8 bộ mà LOF có kết quả, có trường hợp chậm hơn hơn hai mươi nghìn lần: trên Mammography, LOF mất 14647 giây trong khi iForest mất 0.66 giây. Bài báo khẳng định iForest nhanh hơn RF trên mọi bộ dữ liệu, tuy nhiên trên Arrhythmia RF mất 2.32 giây còn iForest mất 2.98 giây.

Phần lớn thời gian của iForest nằm ở bước đánh giá. Trên Http, việc dựng 100 cây chỉ mất 0.25 giây trong khi tính điểm cho dữ liệu mất 15.33 giây, vì mỗi cây chỉ được dựng từ ψ = 256 điểm, không phụ thuộc vào kích thước của dữ liệu gốc.

Hình 5 của bài báo cho thấy AUC của iForest trên Arrhythmia và Satellite ổn định ngay khi số cây t còn nhỏ. Do tăng t làm tăng thời gian chạy, tác giả nhận định có thể giảm t để rút ngắn thời gian nếu điều chỉnh theo từng bộ dữ liệu.

### Ảnh hưởng của kích thước mẫu con ψ

AUC tăng nhanh rồi ổn định ngay khi ψ còn nhỏ. AUC đã gần tối ưu tại ψ = 128 với Http và ψ = 512 với ForestCover, tức là chỉ khoảng 0.045% và 0.18% lượng dữ liệu gốc. Khi tiếp tục tăng ψ, AUC chỉ dao động trong khoảng ±0.0014 (Http) và ±0.023 (ForestCover). Thời gian xử lý tăng rất ít khi ψ tăng từ 4 đến 8192.

Ở mục 6, tác giả bổ sung một phép đo trên Http: với ψ = 256 và t = 100, việc đánh giá 283,748 điểm mất tổng cộng 7.6 giây. Khi tăng ψ lên 64 lần (ψ = 16384), thời gian chỉ tăng 1.6 lần, lên 11.9 giây.

### Dữ liệu nhiều chiều

Khi có thêm 506 thuộc tính nhiễu, iForest kết hợp với bước chọn thuộc tính theo độ nhọn luôn chạy dưới 30 giây với mọi kích thước không gian con. AUC đạt cao nhất khi kích thước không gian con bằng số thuộc tính gốc (6 thuộc tính ở cả hai bộ), và khi đó xấp xỉ AUC của ORCA chạy trên dữ liệu gốc không có nhiễu. iForest huấn luyện trên dữ liệu gốc vẫn cho AUC cao hơn một chút. Trong khi đó, ORCA chạy trên dữ liệu 512 thuộc tính chỉ đạt AUC xấp xỉ 0.5 và mất hơn 100 giây.

### Huấn luyện chỉ với điểm bình thường

Bảng 5. AUC trung bình qua 10 lần chia dữ liệu

| Bộ dữ liệu | Huấn luyện có điểm bất thường (ψ = 256) | Huấn luyện không có điểm bất thường (ψ = 256) | Không có điểm bất thường, tăng ψ |
|---|---:|---:|---:|
| Http | 0.9997 | 0.9919 | 0.9997 (ψ = 8192) |
| ForestCover | 0.8817 | 0.8802 | 0.884 (ψ = 512) |

Việc loại điểm bất thường khỏi tập huấn luyện chỉ làm AUC giảm nhẹ, và tăng ψ đưa AUC trở lại mức ban đầu.

## Các chi tiết thực nghiệm không được nêu rõ

Bài báo không nêu rõ một số chi tiết thực nghiệm sau. Đây là những yếu tố có thể khiến kết quả tái lập khác với kết quả gốc.

- Bài báo không cho biết kết quả của các thí nghiệm 5.1, 5.2 và 5.3 là của một lần chạy hay giá trị trung bình qua nhiều lần chạy, dù iForest có yếu tố ngẫu nhiên. Chỉ thí nghiệm 5.4 nêu rõ số lần lặp là 10.
- Ngoài thí nghiệm 5.4, bài báo không nêu mô hình được xây dựng và đánh giá trên cùng một tập hay trên hai tập riêng. Vì đây là bài toán không giám sát, có khả năng tác giả dùng cùng một tập.
- Ngoài việc loại bỏ thuộc tính định danh và nhị phân, bài báo không mô tả bước tiền xử lý nào khác, chẳng hạn chuẩn hóa. Phép co giãn tuyến tính trên một thuộc tính không làm thay đổi kết quả của iForest, vì giá trị chia luôn được chọn đều trong khoảng từ giá trị nhỏ nhất đến giá trị lớn nhất của thuộc tính đó. Tuy nhiên, phép biến đổi này làm thay đổi khoảng cách giữa các điểm nên ảnh hưởng trực tiếp đến ORCA và LOF.
- Bài báo không mô tả cách trích xuất đúng số điểm của từng bộ dữ liệu, ví dụ 567,497 kết nối của Http; các phiên bản dữ liệu công khai hiện nay có thể có số điểm khác.
- Kích thước tập dữ liệu tổng hợp dùng cho RF không được nêu.
- Thời gian được đo trên phần cứng năm 2008, vì vậy số giây tuyệt đối không so sánh trực tiếp được với phần cứng hiện nay; tỉ lệ thời gian giữa các phương pháp là đại lượng phù hợp hơn để so sánh.

## Tài liệu tham khảo

- Liu, F. T., Ting, K. M., Zhou, Z.-H. (2008). Isolation Forest. Proceedings of the 8th IEEE International Conference on Data Mining (ICDM), 413-422.
- Bay, S. D., Schwabacher, M. (2003). Mining distance-based outliers in near linear time with randomization and a simple pruning rule. Proceedings of the 9th ACM SIGKDD, 29-38.
- Breunig, M. M., Kriegel, H.-P., Ng, R. T., Sander, J. (2000). LOF: identifying density-based local outliers. ACM SIGMOD Record, 29(2), 93-104.
- Shi, T., Horvath, S. (2006). Unsupervised learning with random forest predictors. Journal of Computational and Graphical Statistics, 15(1), 118-138.
- Rocke, D. M., Woodruff, D. L. (1996). Identification of outliers in multivariate data. Journal of the American Statistical Association, 91(435), 1047-1061.
- Yamanishi, K., Takeuchi, J., Williams, G., Milne, P. (2000). On-line unsupervised outlier detection using finite mixtures with discounting learning algorithms. Proceedings of the 6th ACM SIGKDD, 320-324.
- Asuncion, A., Newman, D. (2007). UCI machine learning repository.
