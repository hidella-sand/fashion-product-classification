# Fashion Product Classification

This project uses machine learning and deep learning to classify fashion products from images. It was developed for the **AI Use Cases** module at **SRH University**.

## 1. Getting Started

You can run this project on a normal computer using VS Code. A GPU is optional, but it can speed up neural network training.

### Prerequisites

Install Python 3.12, Git, VS Code and [uv](https://docs.astral.sh/uv/getting-started/installation/). Install the Python and Jupyter extensions in VS Code as well.

### Clone the repository

Open a terminal and run:

```bash
git clone https://github.com/hidella-sand/fashion-product-classification.git
cd fashion-product-classification
code .
```

### Create a virtual environment

Open the VS Code terminal (PowerShell on Windows):

```powershell
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1
```

### Install the libraries

Choose **one** of the following PyTorch installation options.

**Option A — CPU (no NVIDIA GPU required)**

```powershell
uv pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
```

**Option B — NVIDIA GPU (compatible CUDA 12.8 driver required)**

```powershell
uv pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

For both options, install the remaining libraries:

```powershell
uv pip install numpy==2.5.4 pandas==3.1.2 scikit-learn==1.9.1 scipy==1.18.1 joblib==1.6.0 threadpoolctl==3.8.0
uv pip install matplotlib==3.11.2 seaborn==0.13.2 ipykernel==7.4.0 jupyter==1.1.1 tqdm==4.70.1
```

The `requirements.txt` file records the original Windows GPU environment. Use the commands above for CPU or GPU setup rather than installing that entire file directly. Matching the scikit-learn and related library versions is important when loading saved classical ML models.

To check whether PyTorch is working:

```powershell
python -c "import torch; print(torch.__version__); print('GPU available:', torch.cuda.is_available())"
```

`False` is normal if you installed the CPU version.

### Run the notebooks

Open a notebook in VS Code, click **Select Kernel**, and choose the Python environment inside `.venv`. Keep the working directory at the repository root.

To reproduce the complete project, run the notebooks in this order using **Run All**:

| Order | Notebook | Purpose |
| --- | --- | --- |
| 1 | [01 — EDA and Baselines](01_EDA_and_Baselines_Manikanta.ipynb) | Explore the data, create the shared split and train classical models. |
| 2 | [02 — Neural Network](02_Neural_Network_Sandeep.ipynb) | Verify the training pipeline, train six MLPs and save the best model. |
| 3 | [03 — Evaluation and Deployment](03_Evaluation_and_Deployment_Kevin.ipynb) | Test the saved models, analyze errors and discuss deployment. |

The dataset is downloaded automatically. Models, results and figures are saved in their respective folders. Notebook 02 automatically uses CUDA if available; Notebook 03 uses the CPU for evaluation.

**Only want to evaluate the trained models?** The repository already includes the saved models and results, so you can run Notebook 03 directly without retraining. You can also view the existing notebook outputs on GitHub without running anything.

Re-running training may overwrite saved results. Exact scores and timings can vary slightly across hardware and software environments.

## 2. About the Project

Imagine an online fashion retailer receiving thousands of new product images. Instead of manually assigning every product to a category, a trained model could help automate the process.

Our goal is to classify images into ten fashion categories and investigate whether a neural network offers enough improvement over traditional machine learning to justify its use.

## 3. Dataset

We use the [Fashion-MNIST dataset](https://github.com/zalandoresearch/fashion-mnist), which contains 70,000 grayscale images of fashion products. Each image is 28 × 28 pixels and has one of ten labels: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag and Ankle boot.

| Data split | Images |
| --- | ---: |
| Training | 48,000 |
| Validation | 12,000 |
| Test | 10,000 |

The original training set was split into training and validation sets using a fixed random seed (42). Every model uses the same split. Pixel values are scaled from 0–255 to 0–1, and images are flattened into 784 features. The official test set is kept separate until final evaluation.

![Fashion-MNIST sample images](figures/01_sample_images.png)

## 4. Project Workflow and Team Members

| Team member | Responsibilities |
| --- | --- |
| Manikanta | Data exploration, preprocessing, Dummy Classifier, Logistic Regression (SGD) and Random Forest. |
| Sandeep | Neural network sanity checks, six MLP experiments, training and final model selection. |
| Kevin | Final test evaluation, model comparison, error analysis and deployment risk assessment. |

Before training the neural networks, we checked the data split, initial loss, gradient flow, weight updates and whether the model could memorize a small batch of 16 images. All six sanity checks passed. The initial loss was 2.3138 (expected approximately 2.3026), and the tiny-batch experiment reached 100% accuracy.

We then tested different network depths and widths, dropout, horizontal flip augmentation and learning-rate scheduling. The best validation accuracy came from **MLP-03**, with the architecture `784 → 256 → 128 → 10`, ReLU activations, Adam and cross-entropy loss. It reached 89.64% validation accuracy. The selected model did not use dropout, augmentation or a learning-rate scheduler.

## 5. Final Results

All final models were evaluated on the same 10,000 test images.

| Model | Test accuracy | Macro F1-score |
| --- | ---: | ---: |
| Dummy Classifier | 10.00% | 1.82% |
| Logistic Regression (SGD) | 82.86% | 82.46% |
| Random Forest | 87.46% | 87.32% |
| **MLP-03** | **88.42%** | **88.41%** |

![Final model comparison](figures/03_final_model_comparison.png)

The neural network correctly classified 8,842 images. It achieved 0.96 percentage points higher accuracy than Random Forest, while its saved model file was smaller (0.90 MiB compared with 13.96 MiB). It also had faster measured CPU inference than Random Forest. Training times were measured on different hardware and should not be directly compared.

Shirts were the most difficult category to classify. The model also frequently confused pullovers with coats and T-shirts with shirts, likely because these items have similar shapes in low-resolution grayscale images.

## 6. Deployment and Conclusion

Our results show that deep learning can be a useful choice for this task, although its accuracy advantage over Random Forest is modest. More complex techniques did not always improve results in our experiments.

For a real online retailer, uncertain predictions could be sent to a human reviewer. In our test-set illustration, a 0.90 confidence threshold accepted 73.46% of images automatically, with 97.30% accuracy among those accepted images. This is not a validated production threshold.

Real product photos can differ from Fashion-MNIST in colour, background, lighting and style. Before deployment, the model would need testing on real retailer images, confidence calibration, monitoring and a retraining strategy. No live production deployment was carried out.

## 7. Repository Structure

```text
fashion-product-classification/
├── 01_EDA_and_Baselines_Manikanta.ipynb
├── 02_Neural_Network_Sandeep.ipynb
├── 03_Evaluation_and_Deployment_Kevin.ipynb
├── artifacts/       # Trained models and shared data split
├── figures/         # Charts and image visualizations
├── results/         # Evaluation and experiment results
├── data/            # Dataset (downloaded locally, not tracked by Git)
├── requirements.txt # Original environment dependencies
├── .gitignore
└── README.md
```

The detailed experimental results are available in the [results](results/) folder, and the graphs are available in the [figures](figures/) folder.
