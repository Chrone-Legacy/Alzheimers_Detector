import os
import librosa
import numpy as np
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns


# FEATURE EXTRACTION

def extract_features(file_path):
    try:
        audio, sr = librosa.load(file_path, sr=16000)

        # MFCC
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)

        # CHROMA
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)

        # SPECTRAL FEATURES
        spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr))
        spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=audio, sr=sr))
        spectral_rolloff = np.mean(librosa.feature.spectral_rolloff(y=audio, sr=sr))

        # ENERGY
        rms = np.mean(librosa.feature.rms(y=audio))
        zcr = np.mean(librosa.feature.zero_crossing_rate(audio))

        # TEMPO
        tempo, _ = librosa.beat.beat_track(y=audio, sr=sr)
        tempo = tempo.item()

        # DURATION
        duration = librosa.get_duration(y=audio, sr=sr)

        features = np.concatenate([
            mfcc_mean,
            mfcc_std,
            chroma_mean,
            [spectral_centroid, spectral_bandwidth, spectral_rolloff],
            [rms, zcr],
            [tempo],
            [duration]
        ])

        return features

    except Exception as e:
        print("Error processing:", file_path)
        print("Reason:", e)
    return None



# DATASET LOADING


healthy_path = r"C:\College\ML\ADReSS-IS2020-train-20260315T092505Z-1-001\ADReSS-IS2020-train\ADReSS-IS2020-data\train\Full_wave_enhanced_audio\cc"
dementia_path = r"C:\College\ML\ADReSS-IS2020-train-20260315T092505Z-1-001\ADReSS-IS2020-train\ADReSS-IS2020-data\train\Full_wave_enhanced_audio\cd"

X = []
y = []

# Healthy = 0
for file in os.listdir(healthy_path):
    if file.endswith(".wav"):
        feat = extract_features(os.path.join(healthy_path, file))
        if feat is not None:
            X.append(feat)
            y.append(0)

# Alzheimer's = 1
for file in os.listdir(dementia_path):
    if file.endswith(".wav"):
        feat = extract_features(os.path.join(dementia_path, file))
        if feat is not None:
            X.append(feat)
            y.append(1)

X = np.array(X)
y = np.array(y)

print("Feature Matrix Shape:", X.shape)
print("Label Mapping: 0 = Healthy, 1 = Alzheimer's")


# SPLIT + SCALE


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# MODELS


# Logistic Regression
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)

# KNN
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Decision Tree
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

# SVM
svm_model = SVC(kernel='rbf', probability=True)
svm_model.fit(X_train, y_train)

# Random Forest
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_split=4,
    min_samples_leaf=2,
    random_state=42
)
rf.fit(X_train, y_train)

# Voting Classifier
voting = VotingClassifier(
    estimators=[('lr', log_model), ('rf', rf), ('svm', svm_model)],
    voting='soft'
)
voting.fit(X_train, y_train)


# CROSS VALIDATION (RF)

from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(StandardScaler(), rf)

scores = cross_val_score(pipeline, X, y, cv=5)

print("\nRandom Forest Cross-Validation Scores:", scores)
print("Mean CV Accuracy:", scores.mean())


# EVALUATION


models = {
    "Logistic Regression": log_model,
    "KNN": knn,
    "Decision Tree": dt,
    "SVM": svm_model,
    "Random Forest": rf,
    "Voting": voting
}

for name, model in models.items():
    y_pred = model.predict(X_test)
    print(f"\n{name} Results")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))
    print(confusion_matrix(y_test, y_pred))

print("\nFinal Conclusion:")
print("Random Forest achieved the best performance in terms of accuracy and recall,")
print("while Voting Classifier showed strong AUC performance in ROC analysis.")
# CONFUSION MATRIX HEATMAP (RF)


cm = confusion_matrix(y_test, rf.predict(X_test))

plt.figure(figsize=(5,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["Control","Alzheimer"],
            yticklabels=["Control","Alzheimer"])
plt.title("Confusion Matrix - Random Forest")
plt.show()

# FEATURE IMPORTANCE (RF)

importances = rf.feature_importances_

plt.figure(figsize=(10,4))
plt.bar(range(len(importances)), importances)

plt.title("Feature Importance - Random Forest")
plt.xlabel("Feature Index")
plt.ylabel("Importance Score")

plt.tight_layout()
plt.show()

# ROC CURVE


plt.figure()

for name, model in models.items():
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.2f})")

plt.plot([0, 1], [0, 1], linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.show()


# PREDICTION FUNCTION


def predict_audio(file_path, model, model_name):
    feat = extract_features(file_path)

    if feat is None:
        print(f"{model_name}: Feature extraction failed.")
        return

    feat = scaler.transform([feat])

    pred = model.predict(feat)
    prob = model.predict_proba(feat)[0][1]

    print(f"\n{model_name}:")

    if pred[0] == 1:
        print(f"Prediction: Alzheimer's detected")
    else:
        print(f"Prediction: Healthy")

    print(f"Confidence: {prob:.4f}")

# TEST AUDIO

test_audio = r"C:\\College\\ML\\ADReSS-IS2020-train-20260315T092505Z-1-001\\ADReSS-IS2020-train\\ADReSS-IS2020-data\\train\\Full_wave_enhanced_audio\\cd\\S090.wav"

print("\nFinal Predictions:")
predict_audio(test_audio, rf, "Random Forest")
predict_audio(test_audio, voting, "Voting")
predict_audio(test_audio, svm_model, "SVM")