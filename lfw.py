import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from sklearn.datasets import fetch_lfw_people
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import time

class LFW_PCA_Analysis:
    def __init__(self, min_faces=70, resize=0.4):
        print("--- Đang tải dữ liệu LFW... ---")
        
        # Load dataset LFW với điều kiện tối thiểu số ảnh mỗi người
        self.lfw = fetch_lfw_people(min_faces_per_person=min_faces, resize=resize)

        self.X = self.lfw.data
        self.y = self.lfw.target
        self.target_names = self.lfw.target_names
        self.images = self.lfw.images

        self.h, self.w = self.images.shape[1], self.images.shape[2]
        self.n_features = self.X.shape[1]
        
        # Mean Centering + Standardization trước khi áp dụng PCA
        self.scaler = StandardScaler()
        self.X_scaled = self.scaler.fit_transform(self.X)
        
        # Chia train/test để đánh giá mô hình
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X_scaled, self.y, test_size=0.25, random_state=42)
        
    def compare_k_values(self):
        while True:
            try:
                n_k = int(input("Nhập số lượng giá trị K muốn so sánh (N): "))
                if n_k > 0:
                    break
                print("Vui lòng nhập một số nguyên lớn hơn 0.")
            except ValueError:
                print("Dữ liệu không hợp lệ. Vui lòng nhập một số nguyên.")

        k_list = []
        print(f"Nhập lần lượt {n_k} giá trị K:")

        for i in range(n_k):
            while True:
                try:
                    k_val = int(input(f"  + Nhập giá trị K thứ {i+1}: "))
                    if k_val > 0:
                        k_list.append(k_val)
                        break
                    print("K phải là số nguyên dương.")
                except ValueError:
                    print("Dữ liệu không hợp lệ. Vui lòng nhập một số nguyên.")

        print("\n" + "=" * 80)

        print(f"{'K':<5} | {'Variance (%)':<15} | {'Size vs Orig (%)':<18} | {'Accuracy (Top 5)':<18} | {'MSE':<10}")
        print("-" * 80)
        
        # Chỉ lấy Top 5 class có nhiều ảnh nhất để visualization ổn định hơn
        top_5_indices = np.argsort(np.bincount(self.y))[-5:]

        train_mask = np.isin(self.y_train, top_5_indices)
        test_mask = np.isin(self.y_test, top_5_indices)
        
        X_train_sub = self.X_train[train_mask]
        y_train_sub = self.y_train[train_mask]

        X_test_sub = self.X_test[test_mask]
        y_test_sub = self.y_test[test_mask]

        for k in k_list:

            # PCA dùng SVD nội bộ để phân rã dữ liệu
            pca = PCA(n_components=k, whiten=True).fit(self.X_train)
            
            # % variance được giữ lại
            var_explained = np.sum(pca.explained_variance_ratio_) * 100
            
            # Tỷ lệ số chiều còn lại so với dữ liệu gốc
            compression_pct = (k / self.n_features) * 100
            
            # Projection sang không gian PCA
            X_train_pca_sub = pca.transform(X_train_sub)
            X_test_pca_sub = pca.transform(X_test_sub)

            # Tính centroid cho từng class
            centroids = {
                label: np.mean(X_train_pca_sub[y_train_sub == label], axis=0)
                for label in top_5_indices
            }
            
            # Predict bằng khoảng cách Euclidean (L2 Norm)
            y_pred = []

            for sample in X_test_pca_sub:
                distances = {
                    label: np.linalg.norm(sample - c)
                    for label, c in centroids.items()
                }

                y_pred.append(min(distances, key=distances.get))
            
            acc = (np.sum(np.array(y_pred) == y_test_sub) / len(y_test_sub)) * 100
            
            # Reconstruction Error (MSE)
            X_test_pca_full = pca.transform(self.X_test)
            X_reconstructed = pca.inverse_transform(X_test_pca_full)

            mse = np.mean((self.X_test - X_reconstructed) ** 2)
            
            print(f"{k:<5} | {var_explained:<14.2f}% | {compression_pct:<17.2f}% | {acc:<17.2f}% | {mse:<10.4f}")
            
        print("=" * 80 + "\n")

    def compare_pca_methods(self, K):
        print(f"\n--- So sánh 2 cách tính PCA với K={K} ---")
        
        # PCA thủ công bằng Covariance Matrix
        start = time.time()

        cov_matrix = np.cov(self.X_train.T)

        eigen_values, eigen_vectors = np.linalg.eigh(cov_matrix)

        idx = np.argsort(eigen_values)[::-1]

        eigen_vectors = eigen_vectors[:, idx]
        eigen_values = eigen_values[idx]

        W_cov = eigen_vectors[:, :K]

        time_cov = time.time() - start
        
        # PCA bằng SVD trong sklearn
        start = time.time()

        pca_svd = PCA(
            n_components=K,
            svd_solver='randomized',
            whiten=True
        )

        pca_svd.fit(self.X_train)

        time_svd = time.time() - start
        
        print(f"1. Covariance Method: {time_cov:.4f}s")
        print(f"2. SVD Method:        {time_svd:.4f}s")
        print(f"SVD nhanh hơn: {time_cov/time_svd:.2f} lần")

        return pca_svd

    def plot_scree(self, K):

        # Style tối ưu cho slide nền tối
        plt.style.use('dark_background')
        
        pca_full = PCA(n_components=K).fit(self.X_train)

        exp_var_ratio = pca_full.explained_variance_ratio_
        cum_var_ratio = np.cumsum(exp_var_ratio)
        
        plt.figure(figsize=(12, 7))
        
        # Individual Explained Variance
        plt.bar(
            range(1, K+1),
            exp_var_ratio,
            alpha=0.8,
            align='center',
            label='Individual variance',
            color='#0ee65e'
        )
        
        # Cumulative Explained Variance
        plt.step(
            range(1, K+1),
            cum_var_ratio,
            where='mid',
            label='Cumulative variance',
            color='white',
            linewidth=3
        )
        
        plt.title(f'Scree Plot - Top {K} Components', fontsize=22, pad=20)

        plt.ylabel('Explained variance ratio', fontsize=18, labelpad=15)
        plt.xlabel('Principal component index', fontsize=18, labelpad=15)
        
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        
        plt.legend(loc='best', fontsize=16)

        plt.grid(color='gray', linestyle='--', linewidth=0.5, alpha=0.3)

        plt.tight_layout()
        plt.show()
        
        plt.style.use('default')
        
        print(f"Tổng phương sai tích lũy của {K} thành phần: {cum_var_ratio[-1]*100:.2f}%")

    def visualize_and_predict(self, pca_model):

        # Chỉ trực quan Top 5 class phổ biến nhất
        top_5_indices = np.argsort(np.bincount(self.y))[-5:]

        X_train_pca = pca_model.transform(self.X_train)
        X_test_pca = pca_model.transform(self.X_test)
        
        train_mask = np.isin(self.y_train, top_5_indices)
        test_mask = np.isin(self.y_test, top_5_indices)
        
        X_train_sub = X_train_pca[train_mask]
        y_train_sub = self.y_train[train_mask]

        X_test_sub = X_test_pca[test_mask]
        y_test_sub = self.y_test[test_mask]

        # Nearest Centroid Classification
        centroids = {
            idx: np.mean(X_train_pca[self.y_train == idx], axis=0)
            for idx in top_5_indices
        }

        y_pred = np.array([
            min(
                {
                    label: np.linalg.norm(s - c)
                    for label, c in centroids.items()
                },
                key={
                    label: np.linalg.norm(s - c)
                    for label, c in centroids.items()
                }.get
            )
            for s in X_test_sub
        ])

        accuracy = (np.sum(y_pred == y_test_sub) / len(y_test_sub)) * 100

        # Visualization không gian PCA 3D
        plt.style.use('dark_background')

        fig = plt.figure(figsize=(14, 10))

        ax = fig.add_subplot(111, projection='3d')

        ax.set_facecolor('black')

        pastel_colors = ['#AEC6CF', '#FFB3B3', '#B39EB5', '#FFD1DC', '#77DD77']

        for i, idx in enumerate(top_5_indices):

            name = self.target_names[idx]
            color = pastel_colors[i]
            
            # Train samples
            ax.scatter(
                X_train_sub[y_train_sub == idx, 0],
                X_train_sub[y_train_sub == idx, 1],
                X_train_sub[y_train_sub == idx, 2],
                color=color,
                s=30,
                alpha=0.3,
                edgecolors='none',
                label=f'Train: {name}'
            )

            # Predict đúng
            m_corr = (y_test_sub == idx) & (y_pred == idx)

            if np.any(m_corr):
                ax.scatter(
                    X_test_sub[m_corr, 0],
                    X_test_sub[m_corr, 1],
                    X_test_sub[m_corr, 2],
                    color=color,
                    s=220,
                    marker='x',
                    alpha=1.0,
                    linewidths=3,
                    label=f'Test Đúng: {name}'
                )

            # Predict sai
            m_wrong = (y_test_sub == idx) & (y_pred != idx)

            if np.any(m_wrong):
                 ax.scatter(
                    X_test_sub[m_wrong, 0],
                    X_test_sub[m_wrong, 1],
                    X_test_sub[m_wrong, 2],
                    facecolors='none',
                    edgecolors='#FFFFFF',
                    s=250,
                    marker='o',
                    alpha=0.9,
                    linewidths=2,
                    label=f'Test Sai: {name}'
                )

        ax.set_xlabel('Thành phần chính 1 (PC1)', fontsize=14, color='white', labelpad=15)
        ax.set_ylabel('Thành phần chính 2 (PC2)', fontsize=14, color='white', labelpad=15)
        ax.set_zlabel('Thành phần chính 3 (PC3)', fontsize=14, color='white', labelpad=15)

        ax.xaxis.set_pane_color((0,0,0,0))
        ax.yaxis.set_pane_color((0,0,0,0))
        ax.zaxis.set_pane_color((0,0,0,0))

        plt.title(
            f'PCA 3D: Sự phân cụm đặc trưng khuôn mặt\nĐộ chính xác: {accuracy:.2f}%',
            fontsize=22,
            pad=20
        )

        handles, labels = ax.get_legend_handles_labels()

        test_handles = [h for h, l in zip(handles, labels) if 'Test' in l]
        test_labels = [l for l in labels if 'Test' in l]
        
        ax.legend(
            test_handles,
            test_labels,
            title='Kết quả Test',
            loc='upper left',
            bbox_to_anchor=(1.05, 1),
            fontsize=11
        )

        plt.tight_layout()
        plt.show()

        plt.style.use('default')

    def reconstruct_random_face(self, pca_model):

            print(f"\n--- Thực hiện tái tạo ảnh ngẫu nhiên với K={pca_model.n_components} ---")
            
            # Chọn ngẫu nhiên một ảnh từ tập test
            rand_idx = np.random.randint(0, len(self.X_test))

            original_flat = self.X_test[rand_idx]
            actual_label = self.y_test[rand_idx]

            # Reconstruction:
            # Projection -> Inverse Projection
            face_pca = pca_model.transform(original_flat.reshape(1, -1))

            face_reconstructed = pca_model.inverse_transform(face_pca)

            # Đưa dữ liệu về lại không gian pixel ban đầu
            img_original = self.scaler.inverse_transform(
                original_flat.reshape(1, -1)
            ).reshape(self.h, self.w)

            img_reconstructed = self.scaler.inverse_transform(
                face_reconstructed
            ).reshape(self.h, self.w)

            plt.figure(figsize=(8, 4))
            
            plt.subplot(1, 2, 1)

            plt.imshow(img_original, cmap='gray')

            plt.title(f"Original\n({self.target_names[actual_label]})")

            plt.axis('off')

            plt.subplot(1, 2, 2)

            plt.imshow(img_reconstructed, cmap='gray')

            plt.title(
                f"Reconstructed (K={pca_model.n_components})\n"
                f"Dim reduced by {100 - (pca_model.n_components/self.X.shape[1]*100):.1f}%"
            )

            plt.axis('off')

            plt.tight_layout()
            plt.show()

# --- Main Program ---
if __name__ == "__main__":

    analysis = LFW_PCA_Analysis(min_faces=70, resize=0.4)

    K_input = int(input("Nhập số lượng thành phần chính K: "))

    pca_model = analysis.compare_pca_methods(K_input)

    while True:

        print("\n===== MENU SELECTION =====")
        print("1. Vẽ Scree Plot & Tính % phương sai")
        print("2. Trực quan 3D & Predict (Top 5)")
        print("3. Tái tạo ảnh ngẫu nhiên (Reconstruction)")
        print("4. So sánh thông số của n(K)")
        print("5. Nhập lại K")
        print("0. Thoát")

        choice = input("Chọn option: ")

        if choice == '1':
            analysis.plot_scree(K_input)

        elif choice == '2':
            analysis.visualize_and_predict(pca_model)

        elif choice == '3':
            analysis.reconstruct_random_face(pca_model)

        elif choice == '4':
            analysis.compare_k_values()

        elif choice == '5':
            K_input = int(input("Nhập số lượng thành phần chính K: "))

            pca_model = analysis.compare_pca_methods(K_input)

        elif choice == '0':
            break

        else:
            print("Lựa chọn không hợp lệ!")
