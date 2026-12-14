# Predicting Combined Cycle Power Plant Energy Output Using an Artificial Neural Network

## Project Overview

This project uses an **Artificial Neural Network (ANN)** built with **PyTorch** to predict the net electrical energy output of a Combined Cycle Power Plant (CCPP).

The model learns the relationship between four operating and ambient variables — ambient temperature, exhaust vacuum, ambient pressure, and relative humidity — and the plant's net hourly electrical energy output.

This is a **supervised regression** project using real-world power plant data.

## Dataset

The project uses the **Combined Cycle Power Plant** dataset from the **UCI Machine Learning Repository**.

- **Original source:** [UCI Machine Learning Repository – Combined Cycle Power Plant](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant)
- **Dataset DOI:** [https://doi.org/10.24432/C5002N](https://doi.org/10.24432/C5002N)
- **Creators:** Pınar Tüfekci and Heysem Kaya
- **Observations:** 9,568
- **Input features:** 4
- **Target:** 1 continuous variable
- **Collection period:** 2006–2011
- **License:** CC BY 4.0 (UCI dataset listing)

The dataset contains hourly-average measurements collected while the plant was operating at full load.

### Features

| Column | Description | Unit | Role |
|---|---|---|---|
| `AT` | Ambient temperature | °C | Input |
| `V` | Exhaust vacuum | cm Hg | Input |
| `AP` | Ambient pressure | millibar (mbar) | Input |
| `RH` | Relative humidity | % | Input |
| `PE` | Net hourly electrical energy output | MW | Target |

The supplied `powerplant_data.csv` file contains 9,568 rows and these five columns.

## Methodology

The notebook (`ANN_regression.ipynb`) follows this workflow:

1. Load the CSV dataset using pandas.
2. Separate the four input features from the target variable (`PE`).
3. Split the data into training and test sets using an 80:20 split (`random_state=42`).
4. Standardize the input features with `StandardScaler`. The scaler is fitted on the training data and then applied to the test data.
5. Convert the scaled features and target values into PyTorch tensors.
6. Create PyTorch `TensorDataset` and `DataLoader` objects with a batch size of 32.
7. Train a feed-forward ANN for 100 epochs.
8. Use ReLU activation in the hidden layers, the Adam optimizer, and Mean Squared Error (MSE) as the loss function.
9. Save the model checkpoint with the lowest monitored validation loss.
10. Evaluate predictions and calculate MSE and R².

### ANN Architecture

The network defined in the notebook has the following structure:

```text
Input layer:  4 features
Hidden layer: 6 neurons + ReLU
Hidden layer: 6 neurons + ReLU
Output layer: 1 neuron (predicted PE)
```

## Results

The notebook reports the following results for the run saved in the uploaded notebook:

| Metric | Reported value |
|---|---:|
| Training MSE | 20.3750 |
| Test MSE | 18.7135 |
| Test R² score | 0.9346 |

The reported R² indicates that the model explains approximately **93.46% of the variance** in the test target values for this run.

> **Evaluation note:** The notebook evaluates the test DataLoader after every epoch and uses its loss to select the best model checkpoint. Therefore, the test set also influences model selection. The reported test metrics should be treated as indicative rather than as a fully independent final evaluation. For a more rigorous assessment, create a separate validation split for checkpoint selection and reserve the test set for one final evaluation.

## Repository Structure

```text
.
├── ANN_regression.ipynb   # Data preparation, ANN training, and evaluation
├── powerplant_data.csv    # Combined Cycle Power Plant dataset
└── README.md              # Project documentation
```

## Getting Started

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <your-repository-folder>
```

### 2. Install dependencies

```bash
pip install numpy pandas scikit-learn matplotlib torch jupyter
```

### 3. Run the notebook

Start Jupyter:

```bash
jupyter notebook
```

Open `ANN_regression.ipynb` and run the cells in order. Keep `powerplant_data.csv` in the same directory as the notebook.

## Tools and Technologies

- Python
- PyTorch
- pandas
- NumPy
- scikit-learn
- Matplotlib
- Jupyter Notebook

## Data Citation

Please acknowledge the original dataset creators when reusing the data:

Tüfekci, P. & Kaya, H. (2014). *Combined Cycle Power Plant* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5002N

The dataset is distributed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license as listed by UCI. Please retain appropriate attribution and review the dataset page for its terms.

## Scope and Disclaimer

This is an educational machine-learning project demonstrating ANN-based regression on a public power plant dataset. It is not a plant control system and should not be used for operational, safety-critical, or dispatch decisions.
