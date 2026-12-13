# AI - REPORT - S02
# 🐜 TỐI ƯU HOÁ ĐÀN KIẾN (ACO) TÌM ĐƯỜNG THÔNG QUA VỆT PHEROMONE 


[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Scientific%20Computing-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557C)](https://matplotlib.org/)
[![Topic](https://img.shields.io/badge/AI%20Research-Swarm%20Intelligence%20(S02)-2ea44f)](#)

> **Kho lưu trữ mã nguồn thực nghiệm, báo cáo nghiên cứu và tài liệu giải thích chi tiết thuật toán Tối ưu hóa Đàn kiến (Ant Colony Optimization – ACO) giải bài toán Người bán hàng đối xứng (Symmetric TSP).**

---

## 🎓 Thông Tin Đề Tài

| Hạng mục | Chi tiết |
| :--- | :--- |
| **Trường / Khoa** | Đại học UEH – Trường Công nghệ và Thiết kế – Khoa CNTT Kinh doanh |
| **Học phần** | Trí tuệ nhân tạo (`26C1INF50904202`) – Lớp Chiều thứ 4 (`N1-406`) |
| **Giảng viên hướng dẫn** | ThS. Hồ Thị Thanh Tuyến |
| **Đề tài** | **S02 – Tối ưu hóa đàn kiến (ACO) tìm đường thông qua vệt pheromone** |
| **Nhóm thực hiện** | Nhóm 11: **Phùng Cẩm Tân** (`31241020320`), **Phạm Thiên Long** (`31241021371`), **Nguyễn Duy Thành Tài** (`31241020132`) |

---

## 🎯 Câu Hỏi Nghiên Cứu & Mục Tiêu

Nghiên cứu tập trung giải đáp câu hỏi cốt lõi:

> ***"Một hệ thống phi tập trung không có 'kiến lãnh đạo' có thể dần tìm ra những lộ trình ngắn bằng cách nào?"***

Thông qua lý thuyết, tính toán kiểm chứng bằng tay và thực nghiệm đối chứng trên Python, dự án làm rõ:
1. **Cơ chế tự tổ chức của ACO:** Giao tiếp gián tiếp qua vệt pheromone (*stigmergy*), độ hấp dẫn cục bộ (*heuristic*), phản hồi dương (*positive feedback*) và sự bay hơi pheromone (*evaporation*).
2. **Hai phương trình nền tảng của Ant System (biến thể Ant-Cycle)** và sự khác biệt về mặt khái niệm/cài đặt giữa **Ant System (AS)** với **Ant Colony System (ACS)**.
3. **Kiểm chứng tính tay 100% trên bài toán 5 thành phố qua 2 vòng lặp:** Chứng minh định lượng cách thông tin chất lượng toàn cục lật ngược lựa chọn tham lam cục bộ.
4. **Thực nghiệm đối chứng & phân tích hiện tượng đình trệ (*stagnation*):** So sánh ACO với **Vét cạn (Brute-Force)**, **Láng giềng gần nhất (Nearest Neighbor)** và **Chu trình ngẫu nhiên (Random Tour)** trên 5 bộ TSP nhỏ (5–8 thành phố) và bộ chuẩn quốc tế **TSPLIB `burma14`** (14 thành phố).

---

## 📐 Hai Phương Trình Nền Tảng (Ant-Cycle)

### 1. Quy tắc chuyển trạng thái (chọn thành phố kế tiếp)
Khi kiến $k$ đang ở thành phố $i$, xác suất chọn thành phố chưa thăm $j \in N_i^k$ là:

$$p_{ij}^k = \begin{cases} \dfrac{(\tau_{ij})^{\alpha} \cdot (\eta_{ij})^{\beta}}{\sum_{l \in N_i^k} (\tau_{il})^{\alpha} \cdot (\eta_{il})^{\beta}}, & \text{nếu } j \in N_i^k \\ 0, & \text{ngược lại} \end{cases}$$

Trong đó $\tau_{ij}$ là cường độ vệt pheromone trên cạnh $(i, j)$, $\eta_{ij} = 1/d_{ij}$ là độ hấp dẫn heuristic cục bộ, còn $\alpha, \beta \ge 0$ là trọng số điều chỉnh mức độ ưu tiên giữa pheromone và khoảng cách (cấu hình chuẩn: $\alpha = 1, \beta = 2$).

### 2. Quy tắc cập nhật pheromone (bay hơi + bồi đắp)
Sau khi cả $m$ kiến hoàn thành chu trình khép kín, pheromone trên mọi cạnh được cập nhật đồng bộ:

$$\tau_{ij} \leftarrow (1 - \rho)\tau_{ij} + \sum_{k=1}^{m} \Delta\tau_{ij}^k, \qquad \Delta\tau_{ij}^k = \begin{cases} \dfrac{Q}{L_k}, & \text{nếu kiến } k \text{ đi qua cạnh } (i, j) \\ 0, & \text{ngược lại} \end{cases}$$

Trong đó $\rho \in (0, 1)$ là tốc độ bay hơi (chuẩn AS: $\rho = 0{,}5$), $Q = 100$ là hằng số chuẩn hóa, và $L_k$ là tổng độ dài chu trình của kiến $k$.

---

## 📂 Cấu Trúc Kho Lưu Trữ

```text
.
├── aco_tsp_s02.py             # Mã nguồn Python đầy đủ (AS, ACS, đối chứng, tính tay & trực quan hóa)
├── giaithichthuattoan.md      # Tài liệu giải thích chi tiết thuật toán từng hàm, từng dòng code
├── README.md                  # Tài liệu giới thiệu & hướng dẫn tái lập thực nghiệm
├── N11_Baocao.pdf             # Báo cáo nghiên cứu hoàn chỉnh (PDF)
└── outputs_s02/               # (Tự động tạo khi chạy script) Chứa 6 bảng CSV & 5 biểu đồ PNG
```

> 📖 **Muốn hiểu sâu từng dòng code?** Xem ngay tài liệu giải thích cặn kẽ toàn bộ 17 hàm và 980 dòng mã nguồn tại [**`giaithichthuattoan.md`**](./giaithichthuattoan.md).

---

## 🚀 Hướng Dẫn Cài Đặt & Tái Lập Kết Quả

### 1. Yêu cầu môi trường
- **Python 3.9+**
- Thư viện bắt buộc: `numpy`, `matplotlib`
- Thư viện tùy chọn: `pandas` *(nếu không cài, script tự động chuyển sang thư viện chuẩn `csv` của Python)*

```bash
pip install numpy matplotlib
# (Tùy chọn) cài thêm pandas:
pip install pandas
```

### 2. Chạy tái lập toàn bộ thí nghiệm
Chạy lệnh sau tại thư mục gốc của dự án:

```bash
python aco_tsp_s02.py --output-dir outputs_s02
```

*(Hoặc chạy ngắn gọn `python aco_tsp_s02.py` — thư mục xuất mặc định là `outputs_s02`.)*

### 3. Danh sách sản phẩm tự động sinh ra trong `outputs_s02/`

| Tệp đầu ra | Loại | Nội dung & Ánh xạ vào Báo cáo |
| :--- | :---: | :--- |
| `table1_demo5_distance_matrix.csv` | CSV | Ma trận khoảng cách Euclid 5 thành phố (Bảng 3) |
| `table2_demo5_transition_probs.csv` | CSV | Xác suất chọn cạnh tại đỉnh B ở Vòng 1 & Đầu Vòng 2 (Bảng 4) |
| `table3_demo5_pheromone_iter0/1/2.csv` | CSV | Ma trận pheromone trước, sau Vòng 1 và sau Vòng 2 (Bảng 6) |
| `table4_method_comparison.csv` | CSV | Kết quả đối chứng trên 5 bộ TSP nhỏ × 5 seed (Bảng 7) |
| `table5_rho_sensitivity.csv` | CSV | Độ nhạy 5 mức tốc độ bay hơi $\rho$ trên `burma14` (Bảng 8) |
| `table6_burma14_comparison.csv` | CSV | So sánh mở rộng AS, ACS, NN và Random Tour trên `burma14` |
| `fig1_demo5_tour.png` | PNG | So sánh chu trình tối ưu (18,00) vs Láng giềng gần nhất (23,21) (Hình 3.1) |
| `fig2_demo5_pheromone_evolution.png` | PNG | Bản đồ nhiệt diễn biến pheromone qua 2 vòng lặp (Hình 3.2) |
| `fig3_convergence_curves.png` | PNG | Đường cong hội tụ *best-so-far* trên 5 bộ TSP nhỏ (Hình 4.1) |
| `fig4_rho_sensitivity_stagnation.png` | PNG | Hội tụ & độ đa dạng cạnh theo 5 mức $\rho$ trên `burma14` (Hình 4.2) |
| `fig5_burma14_tour.png` | PNG | Bản đồ trực quan chu trình tốt nhất trên `burma14` |

---

## 📊 Tóm Tắt Kết Quả Thực Nghiệm Nổi Bật

### 1. Kiểm chứng tính tay trên bài toán 5 thành phố (`A, B, C, D, E`)
- **Nghiệm tối ưu toàn cục (Vét cạn 12 chu trình):** `A → B → E → C → D → A` với tổng độ dài **$L^* = 18{,}0000$**.
- **Láng giềng gần nhất từ A:** `A → B → C → D → E → A` với độ dài **$23{,}2111$** *(bị bẫy tham lam chọn `B → C = 4,0` thay vì `B → E = 5,0`, dẫn đến vướng cạnh dài `E → A = 7,2111`)*.
- **Cú "lật kèo" nhờ pheromone tại B:**
  - Đầu Vòng 1 ($\tau_0 = 1{,}0$): $p(B \to C) = \mathbf{43{,}86\%} > p(B \to E) = \mathbf{28{,}07\%}$.
  - Đầu Vòng 3 (sau 2 vòng cập nhật): $\tau_{BE} = 16{,}2930$ vượt $\tau_{BC} = 9{,}9041$, đẩy xác suất chọn $p(B \to E)$ lên **$50{,}89\%$**, chính thức vượt cạnh tham lam $p(B \to C) = 48{,}33\%$.

### 2. Đối chứng trên 5 bộ TSP đối xứng nhỏ (5–8 thành phố, 5 seed cố định `10–50`)

| Bộ dữ liệu ($n$) | Tối ưu (Vét cạn) | ACO (Ant-Cycle) TB ± ĐLC | Láng giềng gần nhất (đỉnh 0) | Chu trình ngẫu nhiên TB ± ĐLC |
| :--- | :---: | :---: | :---: | :---: |
| `TSP_5_s101` (5) | `198,68` | `199,45 ± 0,94` *(best: 198,68)* | `211,22` | `198,68 ± 0,00` |
| `TSP_6_s102` (6) | `224,67` | **`224,67 ± 0,00`** | `229,81` | `224,67 ± 0,00` |
| `TSP_7_s103` (7) | `246,39` | **`246,39 ± 0,00`** | `274,18` | `250,40 ± 8,01` |
| `TSP_7_s104` (7) | `225,36` | **`225,36 ± 0,00`** | `225,36` | `229,08 ± 7,45` |
| `TSP_8_s105` (8) | `240,21` | **`240,21 ± 0,00`** | `240,21` | `265,30 ± 13,18` |

- **Nhận xét:** ACO tìm được nghiệm tối ưu ở **5/5 bộ** (và ổn định tuyệt đối `ĐLC = 0` ở 4/5 bộ), vượt trội Láng giềng gần nhất (chỉ tối ưu 2/5 bộ) và vượt rõ Chu trình ngẫu nhiên khi tăng lên 7–8 thành phố, nhưng đánh đổi bằng thời gian chạy cao hơn (`16,7–27,7 ms` so với `< 0,02 ms` của Láng giềng gần nhất).

### 3. Khảo sát tốc độ bay hơi $\rho$ & hiện tượng đình trệ trên `TSPLIB burma14` ($L^* = 3323$, 150 vòng, 5 seed)

| Tốc độ bay hơi $\rho$ | Độ dài tốt nhất | Độ dài TB ± ĐLC | Vòng hội tụ TB | Độ đa dạng cạnh cuối |
| :---: | :---: | :---: | :---: | :---: |
| **`0,05`** | **`3323,00`** *(tối ưu)* | **`3342,40 ± 16,06`** | `87,2` | **`3,557`** |
| `0,20` | `3336,00` | `3347,00 ± 12,81` | `95,2` | `3,257` |
| `0,50` | `3336,00` | `3347,00 ± 17,44` | **`29,4`** | `3,043` |
| `0,80` | `3336,00` | `3354,00 ± 18,60` | `62,6` | `2,914` |
| `0,95` | `3336,00` | `3369,60 ± 17,43` | `67,6` | `2,700` |

- Trên `burma14`, vì lượng bồi đắp mỗi kiến nhỏ ($\Delta\tau^k \approx 100/3323 \approx 0{,}03 \ll \tau_0 = 1{,}0$), bay hơi chậm ($\rho = 0{,}05$) duy trì khám phá rộng và đạt chất lượng tốt nhất; ngược lại bay hơi quá nhanh ($\rho = 0{,}95$) xóa nhanh nền mùi các cạnh chưa thăm, làm sụt độ đa dạng và mất trí nhớ dài hạn.

---

## 📚 Tài Liệu Tham Khảo Chính

1. **M. Dorigo & L. M. Gambardella (1997)**, *"Ant colony system: a cooperative learning approach to the traveling salesman problem"*, IEEE Trans. Evol. Comput., vol. 1, no. 1, pp. 53–66.
2. **M. Dorigo & L. M. Gambardella (1997)**, *"Ant colonies for the travelling salesman problem"*, BioSystems, vol. 43, no. 2, pp. 73–81.
3. **M. Dorigo, V. Maniezzo & A. Colorni (1996)**, *"Ant system: optimization by a colony of cooperating agents"*, IEEE Trans. Syst., Man, Cybern., B, vol. 26, no. 1, pp. 29–41.
4. **T. Stützle & H. H. Hoos (2000)**, *"MAX–MIN Ant System"*, Future Gener. Comput. Syst., vol. 16, no. 8, pp. 889–914.
5. **G. Reinelt (1991)**, *"TSPLIB—A Traveling Salesman Problem Library"*, ORSA J. Comput., vol. 3, no. 4, pp. 376–384.

---

## 🤖 Khai Báo Minh Bạch Sử Dụng Công Cụ AI

Theo đúng Phụ lục B của báo cáo, nhóm có sử dụng **Google Gemini** (hỗ trợ dịch thuật bài báo gốc, gợi ý cấu trúc mã nguồn Python, định dạng phương trình toán học và tìm tài liệu tham khảo) và **ChatGPT** (hỗ trợ rà soát định dạng, chính tả và đối chiếu số liệu). Nhóm sinh viên trực tiếp đọc các bài báo gốc, kiểm tra toàn bộ liên kết tham khảo, tự thực thi mã nguồn đối chiếu từng phép tính tay và chịu trách nhiệm hoàn toàn về nội dung khoa học của dự án.
