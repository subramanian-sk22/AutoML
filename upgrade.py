# =========================
# FINAL AutoML System (WITH NLP SUPPORT)
# =========================

import matplotlib
matplotlib.use('Agg')

import pandas as pd
import numpy as np
import base64
from io import BytesIO
from flask import Flask, request, render_template_string
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer
import matplotlib.pyplot as plt

app = Flask(__name__)

HTML = """
<html>
<body>
<h2>🚀 AutoML with NLP</h2>
<form method='post' enctype='multipart/form-data'>
<input type='file' name='file'>
<button type='submit'>Run</button>
</form>

{% if result %}<pre>{{result}}</pre>{% endif %}
{% if plot %}<h3>Accuracy Comparison</h3><img src='data:image/png;base64,{{plot}}'>{% endif %}
{% if lc_plot %}<h3>Learning Curve</h3><img src='data:image/png;base64,{{lc_plot}}'>{% endif %}
</body>
</html>
"""

# --------------------------
# Detect NLP dataset
# --------------------------
def is_text_data(X):
    for col in X.columns:
        if X[col].dtype == 'object':
            avg_len = X[col].astype(str).apply(len).mean()
            if avg_len > 20:
                return True, col
    return False, None

# --------------------------
# Preprocess
# --------------------------
def preprocess(df):
    df = df.dropna(how='all')
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    is_nlp, text_col = is_text_data(X)

    if is_nlp:
        vectorizer = TfidfVectorizer(max_features=500)
        X = vectorizer.fit_transform(X[text_col].astype(str)).toarray()
    else:
        for col in X.select_dtypes(include='object').columns:
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    if y.dtype == 'object':
        y = LabelEncoder().fit_transform(y)

    return X, y, is_nlp

# --------------------------
def select_features(X, y, is_nlp):
    if is_nlp:
        return X
    return SelectKBest(f_classif, k=min(10, X.shape[1])).fit_transform(X, y)

# --------------------------
def get_models(is_nlp):
    if is_nlp:
        return {
            "NaiveBayes": RandomForestClassifier(),
            "SVM": SVC()
        }
    return {
        "RandomForest": RandomForestClassifier(),
        "GradientBoost": GradientBoostingClassifier(),
        "SVM": SVC()
    }

# --------------------------
def train_models(X, y, is_nlp):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = get_models(is_nlp)
    results = {}
    best_model = None
    best_score = 0

    for name, model in models.items():
        pipe = Pipeline([
            ("imp", SimpleImputer()),
            ("scaler", StandardScaler()),
            ("model", model)
        ])

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        score = accuracy_score(y_test, y_pred)

        results[name] = score

        if score > best_score:
            best_score = score
            best_model = pipe

    return results, best_model, X_train, y_train

# --------------------------
def plot_accuracy(results):
    plt.figure()
    plt.bar(results.keys(), results.values())
    buf = BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    img = base64.b64encode(buf.getvalue()).decode()
    plt.close()
    return img

# --------------------------
def plot_learning_curve(model, X, y):
    sizes, train_scores, test_scores = learning_curve(model, X, y, cv=3)

    plt.figure()
    plt.plot(sizes, np.mean(train_scores, axis=1))
    plt.plot(sizes, np.mean(test_scores, axis=1))

    buf = BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    img = base64.b64encode(buf.getvalue()).decode()
    plt.close()
    return img

# --------------------------
def suggestions(results, is_nlp):
    best = max(results, key=results.get)
    score = results[best]

    tips = "\n💡 Suggestions:\n"

    if is_nlp:
        tips += "- Try more text preprocessing (stopwords removal, stemming)\n"
        tips += "- Use advanced models like BERT\n"

    if score < 0.7:
        tips += "- Add more data\n"
    elif score < 0.9:
        tips += "- Tune hyperparameters\n"
    else:
        tips += "- Model is strong\n"

    return tips

# --------------------------
@app.route('/', methods=['GET','POST'])
def index():
    result = plot = lc_plot = None

    if request.method == 'POST':
        file = request.files['file']
        if file:
            df = pd.read_csv(file)

            X, y, is_nlp = preprocess(df)
            X = select_features(X, y, is_nlp)

            results, best_model, X_train, y_train = train_models(X, y, is_nlp)

            plot = plot_accuracy(results)
            lc_plot = plot_learning_curve(best_model, X_train, y_train)

            dtype = "NLP Dataset" if is_nlp else "Structured Dataset"
            result = f"Dataset Type: {dtype}\nResults: {results}" + suggestions(results, is_nlp)

    return render_template_string(HTML, result=result, plot=plot, lc_plot=lc_plot)

# --------------------------
if __name__ == '__main__':
    app.run(debug=True)
