import pandas as pd
import numpy as np
from flask import Flask, request, render_template_string
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, r2_score

# Models
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

app = Flask(__name__)

# --------------------------
# HTML Template
# --------------------------
HTML = """
<!DOCTYPE html>
<html>
<head>
<title>AutoML System</title>
</head>
<body>
<h2>Upload CSV Dataset</h2>
<form method="post" enctype="multipart/form-data">
<input type="file" name="file">
<input type="submit" value="Upload">
</form>

{% if result %}
<h3>Result:</h3>
<pre>{{ result }}</pre>
{% endif %}
</body>
</html>
"""

# --------------------------
# Data Processing
# --------------------------
def preprocess_data(df):
    df = df.copy()

    # Drop rows with all nulls
    df.dropna(how='all', inplace=True)

    # Separate features and target (last column as target)
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    # Encode categorical columns
    for col in X.select_dtypes(include='object').columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

    if y.dtype == 'object':
        y = LabelEncoder().fit_transform(y)

    return X, y

# --------------------------
# Detect Problem Type
# --------------------------
def detect_problem(y):
    if len(np.unique(y)) < 10:
        return "classification"
    return "regression"

# --------------------------
# Model Selection
# --------------------------
def get_models(problem_type):
    if problem_type == "classification":
        return {
            "Logistic Regression": (LogisticRegression(max_iter=1000), {}),
            "Decision Tree": (DecisionTreeClassifier(), {
                "model__max_depth": [5, 10, None]
            }),
            "Random Forest": (RandomForestClassifier(), {
                "model__n_estimators": [100, 200]
            }),
            "SVM": (SVC(), {
                "model__C": [0.1, 1, 10]
            }),
            "KNN": (KNeighborsClassifier(), {
                "model__n_neighbors": [3, 5, 7]
            })
        }
    else:
        return {
            "Linear Regression": (LinearRegression(), {}),
            "Decision Tree": (DecisionTreeRegressor(), {
                "model__max_depth": [5, 10, None]
            }),
            "Random Forest": (RandomForestRegressor(), {
                "model__n_estimators": [100, 200]
            })
        }

# --------------------------
# Train & Evaluate
# --------------------------
def train_models(X, y, problem_type):
    models = get_models(problem_type)
    results = {}

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    for name, (model, params) in models.items():
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
            ("model", model)
        ])

        grid = GridSearchCV(pipeline, params, cv=3)
        grid.fit(X_train, y_train)

        y_pred = grid.predict(X_test)

        if problem_type == "classification":
            score = accuracy_score(y_test, y_pred)
        else:
            score = r2_score(y_test, y_pred)

        results[name] = {
            "score": score,
            "params": grid.best_params_
        }

    return results

# --------------------------
# Get Best Model
# --------------------------
def get_best(results):
    return max(results.items(), key=lambda x: x[1]['score'])

# --------------------------
# Suggest Hyperparameters
# --------------------------
def suggest_hyperparameters(model_name, params, problem_type):
    suggestions = []

    if 'Random Forest' in model_name:
        suggestions.append('Try increasing n_estimators to 300 or 500 for better stability.')
        suggestions.append('Consider tuning max_depth, min_samples_split, and min_samples_leaf.')
    elif 'Decision Tree' in model_name:
        suggestions.append('Try tuning max_depth, min_samples_split, min_samples_leaf.')
        suggestions.append('Use grid search over max_depth=[5,10,20,None].')
    elif 'Logistic Regression' in model_name:
        suggestions.append('Try different C values (0.01, 0.1, 1, 10) and penalty=\'l2\'.')
        suggestions.append('Consider solver=\'liblinear\' for small datasets.')
    elif 'SVM' in model_name:
        suggestions.append('Try kernel=\'rbf\', C=[0.1,1,10,100], gamma=[\'scale\', \'auto\'].')
    elif 'KNN' in model_name:
        suggestions.append('Try different n_neighbors values (1,3,5,7,9) and weights=\'distance\'.')
    elif 'Linear Regression' in model_name:
        suggestions.append('Try feature engineering, polynomial features, or regularization (Ridge/Lasso).')

    if problem_type == 'classification':
        suggestions.append('If accuracy is low, consider handling class imbalance with SMOTE or class_weight=\'balanced\'.')

    return suggestions

# --------------------------
# Format Results
# --------------------------

def format_results(results, problem_type):
    sorted_results = sorted(results.items(), key=lambda x: x[1]['score'], reverse=True)
    lines = ['Model ranking (best first):']

    for i, (name, info) in enumerate(sorted_results, start=1):
        lines.append(f"{i}. {name} - Score: {info['score']:.4f}, Params: {info['params']}")

    best_name, best_info = sorted_results[0]
    lines.append('')
    lines.append(f"Best Model: {best_name} (score={best_info['score']:.4f})")

    suggestions = suggest_hyperparameters(best_name, best_info.get('params', {}), problem_type)
    if suggestions:
        lines.append('Suggested hyperparameter actions to increase accuracy:')
        for s in suggestions:
            lines.append(f"- {s}")

    return '\n'.join(lines)

# --------------------------
# Flask Route
# --------------------------
@app.route('/', methods=['GET', 'POST'])
def index():
    result_text = None

    if request.method == 'POST':
        file = request.files['file']
        if file:
            df = pd.read_csv(file)

            X, y = preprocess_data(df)
            problem_type = detect_problem(y)

            results = train_models(X, y, problem_type)
            result_text = format_results(results, problem_type)

    return render_template_string(HTML, result=result_text)

# --------------------------
# Run App
# --------------------------
if __name__ == '__main__':
    app.run(debug=True)
