
# BBC News Classification Using NLP

## Project Overview

This project applies Natural Language Processing (NLP) and supervised machine learning techniques to automatically classify BBC news articles into five categories.

The objective is to compare the performance of Logistic Regression and Support Vector Machines (SVM) in multiclass text classification using TF-IDF feature extraction and model evaluation techniques.

## Technologies and Libraries

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- KaggleHub
- Regular Expressions (Regex)
- Jupyter Notebook
- Google Colab

## Dataset

The project utilizes the BBC Full Text and Category dataset obtained from Kaggle, containing 2,225 news articles across five categories.

| Category | Number of Articles |
|---|---:|
| Sport | 511 |
| Business | 510 |
| Politics | 417 |
| Technology | 401 |
| Entertainment | 386 |
| **Total** | **2,225** |

Dataset: [BBC Full Text and Category](https://www.kaggle.com/datasets/yufengdev/bbc-fulltext-and-category)

## Project Workflow

### 1. Data Ingestion
- Imported the BBC News dataset using KaggleHub.
- Loaded and explored the dataset using Pandas.
- Analyzed the distribution of news categories.

### 2. Text Preprocessing
- Converted text to lowercase.
- Removed punctuation, numerical values, and unnecessary whitespace.
- Removed English stop words.
- Converted text into numerical features using TF-IDF vectorization.
- Limited the feature space to 5,000 features.
- Encoded categorical labels using LabelEncoder.

### 3. Model Training
The dataset was divided using a stratified 80/20 training and testing split:

- Training samples: 1,780
- Testing samples: 445
- Random state: 2022

Two supervised machine learning models were implemented:

- Logistic Regression
- Support Vector Machine (Linear Kernel)

### 4. Model Evaluation

Both models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrices
- Classification reports

## Results

| Model | Accuracy | Weighted F1-Score |
|---|---:|---:|
| Logistic Regression | 97.30% | 0.97 |
| Support Vector Machine | 97.75% | 0.98 |

The Support Vector Machine achieved the highest observed classification accuracy of 97.75%, slightly outperforming Logistic Regression.

SVM also achieved an F1-score of 0.99 across the entertainment, sport, and technology categories.

## Visualizations

The project includes the following visualizations:

- News category distribution
- Logistic Regression confusion matrix
- SVM confusion matrix
- Model accuracy comparison

## Installation and Usage

1. Download or clone this repository.
2. Install the required Python libraries:

   ```bash
   pip install pandas numpy scikit-learn matplotlib kagglehub jupyter
   ```

3. Open `Deep_Learning_Project_3_(NLP).ipynb` using Jupyter Notebook or Google Colab.
4. Run the notebook cells sequentially.

The dataset is automatically retrieved through KaggleHub.

## Future Improvements

- Fit the TF-IDF vectorizer exclusively on the training dataset to prevent data leakage.
- Remove duplicate articles before splitting the dataset.
- Implement cross-validation and hyperparameter tuning.
- Explore transformer-based models such as BERT.
- Develop a REST API for real-time news article classification.

## Conclusion

This project demonstrates how Natural Language Processing and supervised machine learning can be used to automate document classification.

Both models achieved high classification accuracy, with SVM producing the strongest observed performance. The project highlights the effectiveness of text preprocessing, feature engineering, and comparative model evaluation in solving real-world text classification problems.
