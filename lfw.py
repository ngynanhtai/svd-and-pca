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
        self.lfw = fetch_lfw_people(min_faces_per_person=min_faces, resize=resize)
        self.X = self.lfw.data
        self.y = self.lfw.target
        self.target_names = self.lfw.target_names
        self.images = self.lfw.images
        self.h, self.w = self.images.shape[1], self.images.shape[2]
        
        # Chuẩn hóa dữ liệu (Mean Centering)
        self.scaler = StandardScaler()
        self.X_scaled = self.scaler.fit_transform(self.X)
        
        # Chia tập train/test
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X_scaled, self.y, test_size=0.25, random_state=42)

    def compare_pca_methods(self, K):
        print(f"\n--- So sánh 2 cách tính PCA với K={K} ---")
        
        # Cách 1: Covariance Matrix (Tính thủ công)
        start = time.time()
        cov_matrix = np.cov(self.X_train.T)
        eigen_values, eigen_vectors = np.linalg.eigh(cov_matrix)
        # Sắp xếp trị riêng giảm dần
        idx = np.argsort(eigen_values)[::-1]
        eigen_vectors = eigen_vectors[:, idx]
        eigen_values = eigen_values[idx]
        W_cov = eigen_vectors[:, :K]
        time_cov = time.time() - start
        
        # Cách 2: SVD (Dùng sklearn solver)
        start = time.time()
        pca_svd = PCA(n_components=K, svd_solver='randomized', whiten=True)
        pca_svd.fit(self.X_train)
        time_svd = time.time() - start
        
        print(f"1. Covariance Method: {time_cov:.4f}s")
        print(f"2. SVD Method:        {time_svd:.4f}s")
        print(f"SVD nhanh hơn: {time_cov/time_svd:.2f} lần")
        return pca_svd

    def plot_scree(self, K):
        pca_full = PCA(n_components=K).fit(self.X_train)
        exp_var_ratio = pca_full.explained_variance_ratio_
        cum_var_ratio = np.cumsum(exp_var_ratio)
        
        plt.figure(figsize=(10, 5))
        plt.bar(range(1, K+1), exp_var_ratio, alpha=0.5, align='center', label='Individual variance')
        plt.step(range(1, K+1), cum_var_ratio, where='mid', label='Cumulative variance')
        plt.ylabel('Explained variance ratio')
        plt.xlabel('Principal component index')
        plt.title(f'Scree Plot - Top {K} Components')
        plt.legend(loc='best')
        plt.grid()
        plt.show()
        print(f"Tổng phương sai tích lũy của {K} thành phần: {cum_var_ratio[-1]*100:.2f}%")

    def visualize_and_predict(self, pca_model):
        # 1. Lọc dữ liệu 5 người nổi tiếng nhất
        top_5_indices = np.argsort(np.bincount(self.y))[-5:]
        X_train_pca = pca_model.transform(self.X_train)
        X_test_pca = pca_model.transform(self.X_test)
        
        # Lọc subset Train/Test
        train_mask = np.isin(self.y_train, top_5_indices)
        test_mask = np.isin(self.y_test, top_5_indices)
        
        X_train_sub = X_train_pca[train_mask]
        y_train_sub = self.y_train[train_mask]
        X_test_sub = X_test_pca[test_mask]
        y_test_sub = self.y_test[test_mask]

        # Tính Centroids và Dự đoán
        centroids = {idx: np.mean(X_train_pca[self.y_train == idx], axis=0) for idx in top_5_indices}
        y_pred = []
        for sample in X_test_sub:
            distances = {label: np.linalg.norm(sample - c) for label, c in centroids.items()}
            y_pred.append(min(distances, key=distances.get))
        y_pred = np.array(y_pred)

        fig = go.Figure()
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

        for i, idx in enumerate(top_5_indices):
            name = self.target_names[idx]
            
            # --- VẼ TẬP TRAIN (Chấm nhỏ, mờ) ---
            train_p = X_train_sub[y_train_sub == idx]
            fig.add_trace(go.Scatter3d(
                x=train_p[:, 0], y=train_p[:, 1], z=train_p[:, 2],
                mode='markers',
                marker=dict(size=3, color=colors[i], opacity=0.3),
                name=f"{name} (Train)"
            ))

            # --- VẼ TẬP TEST ĐÚNG ---
            test_p = X_test_sub[y_test_sub == idx]
            preds_p = y_pred[y_test_sub == idx]
            correct = (preds_p == idx)
            
            fig.add_trace(go.Scatter3d(
                x=test_p[correct, 0], y=test_p[correct, 1], z=test_p[correct, 2],
                mode='markers',
                marker=dict(size=6, color=colors[i], symbol='circle', line=dict(color='black', width=1)),
                name=f"{name} (Test OK)"
            ))

            # --- VẼ TẬP TEST SAI ---
            wrong = ~correct
            if np.any(wrong):
                fig.add_trace(go.Scatter3d(
                    x=test_p[wrong, 0], y=test_p[wrong, 1], z=test_p[wrong, 2],
                    mode='markers',
                    marker=dict(size=8, color=colors[i], symbol='x', line=dict(width=2)),
                    name=f"{name} (Test FAIL)"
                ))

        accuracy = (np.sum(y_pred == y_test_sub) / len(y_test_sub)) * 100
        fig.update_layout(
            title=f"PCA Interactive 3D: Train vs Test (Accuracy: {accuracy:.2f}%)",
            scene=dict(xaxis_title='PC1', yaxis_title='PC2', zaxis_title='PC3'),
            margin=dict(l=0, r=0, b=0, t=40)
        )
        fig.show()

    def reconstruct_random_face(self, pca_model):
            print(f"\n--- Thực hiện tái tạo ảnh ngẫu nhiên với K={pca_model.n_components} ---")
            
            # 1. Chọn một chỉ số ngẫu nhiên từ tập Test
            rand_idx = np.random.randint(0, len(self.X_test))
            original_flat = self.X_test[rand_idx]
            actual_label = self.y_test[rand_idx]

            # 2. Quá trình tái tạo (Reconstruction): 
            # Project (Chiếu vào PCA) -> Inverse Project (Chiếu ngược lại không gian gốc)
            face_pca = pca_model.transform(original_flat.reshape(1, -1))
            face_reconstructed = pca_model.inverse_transform(face_pca)

            # 3. Đưa dữ liệu về định dạng ảnh (reshape và đảo ngược chuẩn hóa scaler)
            # Lưu ý: Inverse transform của scaler để ảnh về đúng thang đo pixel ban đầu
            img_original = self.scaler.inverse_transform(original_flat.reshape(1, -1)).reshape(self.h, self.w)
            img_reconstructed = self.scaler.inverse_transform(face_reconstructed).reshape(self.h, self.w)

            # 4. Hiển thị so sánh
            plt.figure(figsize=(8, 4))
            
            plt.subplot(1, 2, 1)
            plt.imshow(img_original, cmap='gray')
            plt.title(f"Original\n({self.target_names[actual_label]})")
            plt.axis('off')

            plt.subplot(1, 2, 2)
            plt.imshow(img_reconstructed, cmap='gray')
            plt.title(f"Reconstructed (K={pca_model.n_components})\nDim reduced by {100 - (pca_model.n_components/self.X.shape[1]*100):.1f}%")
            plt.axis('off')

            plt.tight_layout()
            plt.show()

# --- Chương trình chính ---
if __name__ == "__main__":
    analysis = LFW_PCA_Analysis(min_faces=70, resize=0.4)
    K_input = int(input("Nhập số lượng thành phần chính K: "))
    pca_model = analysis.compare_pca_methods(K_input)

    while True:
        print("\n===== MENU SELECTION =====")
        print("1. Vẽ Scree Plot & Tính % phương sai")
        print("2. Trực quan 3D & Predict (Top 5)")
        print("3. Tái tạo ảnh ngẫu nhiên (Reconstruction)")
        print("0. Thoát")
        choice = input("Chọn option: ")

        if choice == '1':
            analysis.plot_scree(K_input)
        elif choice == '2':
            analysis.visualize_and_predict(pca_model)
        elif choice == '3':
            analysis.reconstruct_random_face(pca_model)
        elif choice == '0':
            break
        else:
            print("Lựa chọn không hợp lệ!")