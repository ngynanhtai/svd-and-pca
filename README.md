LFW Face Analysis using SVD & PCA
=================================

This project applies two fundamental Linear Algebra techniques---**Singular Value Decomposition (SVD)** and **Principal Component Analysis (PCA)**---to image data. The goal is to perform dimensionality reduction, visualize the feature space, and execute face recognition using the classic **Labeled Faces in the Wild (LFW)** dataset from **Kaggle**.

🚀 Key Features
---------------

The program provides an interactive command-line interface to perform the following tasks:

1.  **Mathematical Performance Comparison:** Contrast the speed and numerical stability of the traditional **Covariance Matrix** method versus the modern **SVD** algorithm.

2.  **Variance Analysis (Scree Plot):** Identify the "elbow point" and the cumulative variance ratio to determine the optimal number of principal components ($K$).

3.  **Interactive 3D Visualization:** Utilize the `Plotly` library to observe person-based clustering. The system overlays **Train** and **Test** data to demonstrate how new data points map into the learned feature space.

4.  **Face Recognition via L2 Norm:** Predict identities based on the Euclidean distance to class **Centroids** in the reduced dimensionality space.

5.  **Image Reconstruction:** Demonstrate the power of data compression by reconstructing original images from $K$ principal components, highlighting the trade-off between compression ratio and visual quality.

🛠 Prerequisites
----------------

The project requires Python 3.x and the following libraries:

-   `numpy` & `pandas`: For matrix manipulation and data structures.

-   `scikit-learn`: To fetch the LFW dataset and execute preprocessing and PCA algorithms.

-   `matplotlib`: For static plotting (Scree Plot, Image Comparison).

-   `plotly`: For interactive 3D space visualization (rotation, zoom).

Install the requirements via pip:

Bash

```
pip install numpy pandas matplotlib plotly scikit-learn

```

📋 Usage Instructions
---------------------

1.  **Run the program:**

    Bash

    ```
    python main.py

    ```

2.  **Initial Configuration:**

    -   The program will automatically download the LFW dataset (~200MB) during the first run.

    -   Enter the number of principal components **K** when prompted (Suggested: $K=150$ for optimal performance).

3.  **Menu Operations:**

    -   **Option 1:** Analyze the information contribution of individual PCs.

    -   **Option 2:** Observe clustering and verify prediction **Accuracy**.

    -   **Option 3:** Inspect the algorithm's compression and reconstruction capabilities.
    -   
    -   **Option 4:** Compare K values.
    -   
    -   **Option 5:** Update K and regenerate PCA.

📂 Code Structure Details
-------------------------

-   `__init__`: Handles **Mean Centering** and **Scaling** using `StandardScaler`. This is a critical step to ensure PCA is not biased by varying pixel intensities or lighting conditions.

-   `compare_pca_methods`: Illustrates the "Curse of Dimensionality." It demonstrates how SVD avoids the overhead of calculating a massive $1850 \times 1850$ square matrix.

-   `visualize_and_predict`: Presents results in a 3D interactive space. **Test FAIL** points are marked with an `x` in the original label's color, allowing for easy analysis of misclassifications occurring at the boundaries between clusters.

-   `reconstruct_random_face`: Uses the `inverse_transform` method to show that PCA retains structural features (eyes, nose, mouth) while discarding high-frequency components (noise).

📊 Experimental Results (Reference)
-----------------------------------

Using $K=150$ and `min_faces_per_person=70`:

-   **Total Cumulative Variance:** ~94.55% (retaining most critical information).

-   **Prediction Accuracy:** ~85.71% (on a completely unseen Test set).

-   **Performance:** SVD is typically 10--50x faster than the traditional covariance method due to optimized memory handling and algorithmic efficiency.
