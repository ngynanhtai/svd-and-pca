LFW Face Analysis using SVD & PCA
=================================

This project applies two fundamental Linear Algebra techniques---**Singular Value Decomposition (SVD)** and **Principal Component Analysis (PCA)**---to image data. The goal is to perform dimensionality reduction, visualize the feature space, and execute face recognition using the classic **Labeled Faces in the Wild (LFW)** dataset from **Kaggle**.

🚀 Key Features
---------------

The program provides an interactive command-line interface to perform the following tasks:

1.  **Mathematical Performance Comparison:** Contrast the speed and numerical stability of the traditional **Covariance Matrix** method versus the modern **SVD** algorithm.

2.  **Variance Analysis (Scree Plot):** Identify the "elbow point" and the cumulative variance ratio to determine the optimal number of principal components ($K$).

3.  **Interactive 3D Visualization:** Observe person-based clustering in PCA space. The system overlays **Train** and **Test** data to illustrate how unseen samples are projected into the learned feature space.

4.  **K-Value Benchmark Comparison:** Compare multiple PCA configurations by entering several $K$ values simultaneously. The system evaluates cumulative variance, compression ratio, reconstruction error (MSE), and prediction accuracy to analyze the trade-off between dimensionality reduction and information preservation.

5.  **Dynamic PCA Reinitialization:** Reconfigure the number of principal components ($K$) at runtime and regenerate the PCA model without restarting the entire application.

6.  **Face Recognition via L2 Norm:** Predict identities using the Euclidean distance between projected samples and class **Centroids** in the reduced PCA feature space.

7.  **Image Reconstruction:** Demonstrate dimensionality reduction and compression by reconstructing original face images from $K$ principal components, highlighting the balance between compression ratio and visual quality.

🛠 Prerequisites
----------------

The project requires Python 3.x and the following libraries:

-   `numpy` & `pandas`: Matrix operations and data manipulation.

-   `scikit-learn`: Dataset loading, preprocessing, PCA, and train/test splitting.

-   `matplotlib`: Static visualization for Scree Plot and image reconstruction.

-   `plotly`: Interactive 3D PCA visualization and clustering analysis.

Install the required dependencies using:

Bash

```bash
pip install numpy pandas matplotlib plotly scikit-learn
```

📋 Usage Instructions
---------------------

1.  **Run the program:**

    Bash

    ```bash
    python main.py
    ```

2.  **Initial Configuration:**

    -   During the first execution, the program automatically downloads the LFW dataset (~200MB).

    -   Enter the desired number of principal components **K** when prompted.

    -   Recommended setting: $K=150$ for high reconstruction quality and stable recognition performance.

3.  **Menu Operations:**

    -   **Option 1:** Generate a Scree Plot and analyze Explained Variance Ratios.

    -   **Option 2:** Visualize PCA clustering in 3D space and evaluate prediction accuracy.

    -   **Option 3:** Perform random face reconstruction to observe PCA compression effects.

    -   **Option 4:** Compare multiple $K$ values simultaneously using variance, compression ratio, reconstruction error, and classification accuracy metrics.

    -   **Option 5:** Enter a new value of $K$ and regenerate the PCA model dynamically.

    -   **Option 0:** Exit the program.

📂 Code Structure Details
-------------------------

-   `__init__`:
    Handles dataset loading, Mean Centering, and feature scaling using `StandardScaler`. This preprocessing step is critical because PCA is highly sensitive to feature variance and illumination differences between images.

-   `compare_pca_methods`:
    Compares classical Eigen-Decomposition using the covariance matrix against SVD-based PCA. The method demonstrates why modern PCA implementations rely on SVD for better numerical stability and lower computational overhead.

-   `plot_scree`:
    Generates the Scree Plot and Cumulative Explained Variance graph to help determine the optimal number of principal components.

-   `compare_k_values`:
    Benchmarks several PCA configurations simultaneously. This module evaluates how different values of $K$ affect variance retention, compression percentage, reconstruction quality, and nearest-centroid classification accuracy.

-   `visualize_and_predict`:
    Projects the dataset into a 3D PCA feature space and performs prediction using Euclidean distance to class centroids. Misclassified samples are highlighted to visualize cluster overlap and boundary ambiguity.

-   `reconstruct_random_face`:
    Uses PCA inverse transformation to reconstruct compressed images and demonstrate that PCA preserves dominant facial structures while removing noise and high-frequency components.

📊 Experimental Results (Reference)
-----------------------------------

Using $K=150$ and `min_faces_per_person=70`:

-   **Total Cumulative Variance:** ~94.55%

-   **Prediction Accuracy:** ~85.71% on unseen test samples.

-   **Compression Efficiency:** More than 90% dimensionality reduction while preserving major facial structures.

-   **Performance:** SVD-based PCA is typically 10--50x faster than covariance-based Eigen-Decomposition due to optimized memory handling and direct matrix factorization.

🧠 Key Concepts Demonstrated
----------------------------

-   Mean Centering and Standardization before PCA.

-   Covariance Matrix vs Singular Value Decomposition.

-   Principal Components and Explained Variance.

-   Scree Plot and Elbow Method.

-   Dimensionality Reduction and Image Compression.

-   Nearest Centroid Classification using L2 Norm.

-   PCA-based Visualization in 3D Feature Space.

-   Trade-off between Compression Ratio and Reconstruction Quality.

📚 References
--------------

1.  Labelled Faces in the Wild (LFW) Dataset  
    https://www.kaggle.com/datasets/jessicali9530/lfw-dataset

2.  Gene Expression Cancer RNA-Seq Dataset  
    https://www.kaggle.com/datasets/waalbannyantudre/gene-expression-cancer-rna-seq-donated-on-682016
