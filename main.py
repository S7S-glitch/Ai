import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# 1. Load Dataset
folder = Path(__file__).resolve().parent

csv_file = folder / "Banknote_Authentication.csv"

if not csv_file.exists():
    csv_file = folder / "Banknote_Authentication (1).csv"

data = pd.read_csv(csv_file)

print(data.head())

# 2. Dataset Information
print("Dataset shape:", data.shape)
print("Column names:", data.columns.tolist())

print("\nData types:")
print(data.dtypes)

print("\nMissing values:")
print(data.isnull().sum())

data.info()

print(data.describe())

# 3. Data Visualization
data['class'].value_counts().sort_index().plot(kind='bar')

plt.title('Number of Examples in Each Class')
plt.xlabel('Class')
plt.ylabel('Number of Examples')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# 4. Histograms
data[['variance', 'skewness', 'curtosis', 'entropy']].hist(
    figsize=(10, 7),
    bins=20
)

plt.suptitle('Distribution of Input Features')
plt.tight_layout()
plt.show()

# 5. Scatter Plot
for class_value in sorted(data['class'].unique()):
    part = data[data['class'] == class_value]

    plt.scatter(
        part['variance'],
        part['skewness'],
        label=f'Class {class_value}',
        alpha=0.6
    )

plt.title('Variance vs Skewness')
plt.xlabel('Variance')
plt.ylabel('Skewness')
plt.legend()
plt.tight_layout()
plt.show()

# 6. Features and Target
X = data.drop('class', axis=1)
y = data['class']

print("Input features shape:", X.shape)
print("Target shape:", y.shape)

# 7. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# 8. Create Model
model = GaussianNB()

# 9. Train Model
model.fit(X_train, y_train)

print("Model training completed.")

# 10. Prediction
y_pred = model.predict(X_test)

results = pd.DataFrame({
    'Actual class': y_test.values,
    'Predicted class': y_pred
})

print(results.head(10))

# 11. Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)
print(f"Accuracy Percentage: {accuracy * 100:.2f}%")

# 12. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)

disp.plot()
plt.title('Confusion Matrix')
plt.tight_layout()
plt.show()

# 13. Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
