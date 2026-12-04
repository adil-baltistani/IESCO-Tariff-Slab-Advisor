# IESCO Electricity Tariff-Slab Spike Predictor & Usage Advisor

**Author:** Muhammad Adil (Roll No: 2258074)  
**Course:** CSAI-304 Artificial Intelligence — National University of Modern Languages (NUML), Islamabad  
**Instructor:** Faiqa Rashid

## Project Structure

```text
IESCO_Project/
├── iesco_usage.csv      # 456-row synthetic household electricity dataset (450 clean rows)
├── bill_data.py         # Data loading, Pandas cleaning, encoding, and StandardScaler
├── slab_advisor.py      # IESCO tariff calculator, KNN, Decision Tree, K-Means, and What-If Simulator
├── main.py              # CLI interface & 5-fold cross-validation runner
├── README.md
└── report/
    └── lab_report.pdf
```

## How to Run

1. Inspect the dataset with Pandas:
   ```bash
   python3 -c 'import pandas as pd; df = pd.read_csv("iesco_usage.csv"); print(df.head(10)); print(df.shape); print(df.isnull().sum())'
   ```
2. Run the non-interactive demo and evaluation:
   ```bash
   python3 main.py --demo
   ```
3. Run the interactive CLI advisor:
   ```bash
   python3 main.py
   ```
