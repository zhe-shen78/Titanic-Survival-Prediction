# Titanic Survival Prediction 🚢

## 📊 Project Description
A comprehensive data analysis and machine learning project based on the classic Kaggle **Titanic** dataset. The goal is to predict passenger survival based on features like age, sex, class, etc.

## 🚀 Features
- **Data Cleaning**: Handled missing values for Age (using Title/Pclass grouping) and Embarked.
- **Feature Engineering**:
  - Extracted **Titles** (Mr, Mrs, Miss, Master, etc.) from names.
  - Created **FamilySize** and **IsAlone** features.
  - Generated **TicketGroupSize** to find shared tickets.
- **Model**: Utilized **Random Forest Classifier** with **Cross-Validation** (StratifiedKFold).
- **Synthetic Data Mode**: Includes a `make_synthetic()` function to test the pipeline without external CSV files.

## 💻 How to Run
1. Ensure you have the dependencies installed:
   ```bash
   pip install pandas numpy scikit-learn
   ```
2. Run the script (uses synthetic data by default for testing):
   ```bash
   python titanic.py --check
   ```
3. Or run with actual Kaggle data:
   ```bash
   python titanic.py --train data/train.csv --test data/test.csv
   ```

## 📈 Results
- **Cross-Validation Accuracy**: ~80-82% (Depending on random seed)
