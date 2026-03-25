# Day-77-Random-forest

###  Overview

**Random Forest** is an **ensemble machine learning algorithm** that builds multiple decision trees and combines their outputs to improve accuracy.

It is used for both **classification and regression** problems.

---

##  How Random Forest Works

1. Create multiple **decision trees** using different subsets of data
2. Each tree makes a prediction
3. Final output is:

   * **Classification** → Majority vote
   * **Regression** → Average of predictions

---

##  Key Concepts

###  Ensemble Learning

Combining multiple models to get better performance.

###  Bagging (Bootstrap Aggregation)

* Random sampling of data
* Reduces overfitting

###  Feature Randomness

Each tree uses a random subset of features → improves diversity

---

##  Implementation (Python)

```python id="4x7zj1"
from sklearn.ensemble import RandomForestClassifier
import numpy as np

X = np.array([[1], [2], [3], [4]])
y = np.array([0, 0, 1, 1])

model = RandomForestClassifier(n_estimators=10)
model.fit(X, y)

prediction = model.predict([[2.5]])
print(prediction)
```

---

##  Advantages

- High accuracy
- Reduces overfitting
- Works well with large datasets
- Handles missing values better

---

##  Disadvantages

* More complex than a single tree
* Slower training time
* Less interpretable

---

##  Use Cases

* Fraud detection
* Recommendation systems
* Medical diagnosis
* Customer analytics

---

##  Key Takeaways

- Combination of multiple decision trees
- Uses bagging and randomness
- More robust than a single decision tree

