# ML Template 
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Load
df = pd.read_csv('data.csv')

# 2. X, y alag karo
X = df.drop('target', axis=1) 
y = df['target']

# 3. Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# 5. Check
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
