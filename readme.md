LFW Face Analysis using SVD & PCA
=================================

Dự án này tập trung vào việc ứng dụng hai kỹ thuật đại số tuyến tính quan trọng là **Singular Value Decomposition (SVD)** và **Principal Component Analysis (PCA)** để nén dữ liệu hình ảnh, trực quan hóa không gian đặc trưng và nhận diện khuôn mặt dựa trên bộ dữ liệu kinh điển **Labeled Faces in the Wild (LFW)**.

🚀 Tính năng chính
------------------

Chương trình cung cấp một giao diện dòng lệnh tương tác giúp thực hiện các tác vụ sau:

1.  **So sánh hiệu năng toán học:** Đối chiếu tốc độ và tính ổn định giữa phương pháp tính **Ma trận hiệp phương sai (Covariance Matrix)** truyền thống và thuật toán **SVD** hiện đại.

2.  **Phân tích phương sai (Scree Plot):** Xác định điểm "khuỷu tay" (elbow point) và tỷ lệ phương sai tích lũy để lựa chọn số lượng thành phần chính $K$ tối ưu.

3.  **Trực quan hóa 3D tương tác:** Sử dụng thư viện `Plotly` để quan sát sự phân cụm của các nhân vật. Đặc biệt, hệ thống chồng lấp dữ liệu **Train** và **Test** để chứng minh các điểm dữ liệu mới rơi vào vùng không gian đã học.

4.  **Nhận diện khuôn mặt bằng L2 Norm:** Dự đoán danh tính dựa trên khoảng cách Euclidean đến các **Centroids** (trọng tâm dữ liệu) trong không gian giảm chiều.

5.  **Tái tạo hình ảnh (Reconstruction):** Minh họa khả năng nén dữ liệu bằng cách dựng lại ảnh gốc từ $K$ thành phần chính, giúp hiểu rõ về sự đánh đổi giữa tỉ lệ nén và chất lượng ảnh.

🛠 Yêu cầu hệ thống
-------------------

Dự án yêu cầu Python 3.x và các thư viện bổ trợ sau:

-   `numpy` & `pandas`: Xử lý ma trận và cấu trúc dữ liệu.

-   `scikit-learn`: Tải dataset LFW và thực thi các thuật toán tiền xử lý, PCA.

-   `matplotlib`: Vẽ các biểu đồ tĩnh (Scree Plot, Image Comparison).

-   `plotly`: Trực quan hóa không gian 3D tương tác (xoay, zoom).

Cài đặt nhanh các thư viện:

Bash

```
pip install numpy pandas matplotlib plotly scikit-learn

```

📋 Hướng dẫn sử dụng
--------------------

1.  **Khởi chạy chương trình:**

    Bash

    ```
    python main.py

    ```

2.  **Cấu hình ban đầu:**

    -   Chương trình sẽ tự động tải dữ liệu LFW (khoảng 200MB trong lần chạy đầu tiên).

    -   Nhập số lượng thành phần chính **K** khi được yêu cầu (Gợi ý: $K=150$ để đạt hiệu suất tối ưu).

3.  **Thao tác Menu:**

    -   **Option 1:** Xem mức độ đóng góp thông tin của các PC.

    -   **Option 2:** Quan sát sự phân cụm và kiểm tra độ chính xác dự đoán (Accuracy).

    -   **Option 3:** Xem khả năng nén và tái tạo ảnh của thuật toán.

📂 Chi tiết cấu trúc mã nguồn
-----------------------------

-   `__init__`: Thực hiện **Mean Centering** và **Scaling** dữ liệu bằng `StandardScaler`. Đây là bước bắt buộc để PCA không bị lệch bởi cường độ sáng khác nhau của các pixel.

-   `compare_pca_methods`: Minh họa "Lời nguyền đa chiều". Chứng minh SVD giúp tránh việc tính toán ma trận vuông khổng lồ $1850 \times 1850$.

-   `visualize_and_predict`: Trình bày kết quả dưới dạng không gian 3D. Các điểm **Test FAIL** được đánh dấu bằng dấu `x` cùng màu với nhãn gốc, giúp phân tích các trường hợp nhầm lẫn ở vùng biên giữa các cụm.

-   `reconstruct_random_face`: Sử dụng phép biến đổi ngược (`inverse_transform`) để chứng minh PCA giữ lại các đặc trưng cấu trúc (mắt, mũi, miệng) và loại bỏ các tần số cao (nhiễu).

📊 Kết quả đạt được (Tham khảo)
-------------------------------

Với thiết lập $K=150$ và `min_faces_per_person=70`:

-   **Tổng phương sai tích lũy:** ~94.55% (giữ lại hầu hết thông tin quan trọng).

-   **Độ chính xác dự đoán:** ~85.71% (trên tập Test hoàn toàn mới).

-   **Kết luận:** SVD nhanh hơn phương pháp hiệp phương sai truyền thống từ 10-50 lần do tối ưu hóa về mặt lưu trữ ma trận.