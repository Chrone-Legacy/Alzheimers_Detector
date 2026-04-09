import os
import librosa
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

#Feature Extraction

# def extract_features(file_path):
#     try:
#         audio, sr = librosa.load(file_path, sr=None)
#         mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
#         mfcc_mean = np.mean(mfcc.T, axis=0)
#         return mfcc_mean
#     except Exception as e:
#         print("Error processing file:", file_path)
#         return None

def extract_features(file_path):
    try:
        audio, sr = librosa.load(file_path, sr=16000)

        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)

        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)

        features = np.concatenate((mfcc_mean, mfcc_std))

        return features

    except Exception as e:
        print("Error processing file:", file_path)
        return None

#Dataset Paths

healthy_path = r"C:\College\ML\ADReSS-IS2020-train-20260315T092505Z-1-001\ADReSS-IS2020-train\ADReSS-IS2020-data\train\Full_wave_enhanced_audio\cc"
dementia_path = r"C:\College\ML\ADReSS-IS2020-train-20260315T092505Z-1-001\ADReSS-IS2020-train\ADReSS-IS2020-data\train\Full_wave_enhanced_audio\cd"

X = []
y = []

# Healthy=0
for file in os.listdir(healthy_path):
    if file.endswith(".wav"):
        full_path = os.path.join(healthy_path, file)
        features = extract_features(full_path)
        if features is not None:
            X.append(features)
            y.append(0)

# Dementia=1
for file in os.listdir(dementia_path):
    if file.endswith(".wav"):
        full_path = os.path.join(dementia_path, file)
        features = extract_features(full_path)
        if features is not None:
            X.append(features)
            y.append(1)

X = np.array(X)
y = np.array(y)

print("Feature Matrix Shape:", X.shape)
print("Labels Shape:", y.shape)

#Train Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#Scaling

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#Logistic Regression

log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)

y_pred_log = log_model.predict(X_test)

print("\nLogistic Regression Results")
print("Accuracy:", accuracy_score(y_test, y_pred_log))
print("Classification Report:\n", classification_report(y_test, y_pred_log))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_log))

#KNN
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

y_pred_knn = knn.predict(X_test)

print("\nKNN Results")
print("Accuracy:", accuracy_score(y_test, y_pred_knn))
print("Classification Report:\n", classification_report(y_test, y_pred_knn))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_knn))

#Decision Tree 

dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)

print("\nDecision Tree Results")
print("Accuracy:", accuracy_score(y_test, y_pred_dt))
print("Classification Report:\n", classification_report(y_test, y_pred_dt))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_dt))

def predict_audio(file_path, model, scaler):
    features = extract_features(file_path)
    
    if features is None:
        print("Could not extract features.")
        return
    
    features = scaler.transform([features])  
    
    prediction = model.predict(features)
    probability = model.predict_proba(features)[0][1]
    
    if prediction[0] == 1:
        print(f"Prediction: Alzheimer's detected")
    else:
        print(f"Prediction: Healthy Control")
    
    print(f"Confidence (AD probability): {probability:.4f}")

def predict_audio(file_path, model, scaler):
    features = extract_features(file_path)
    
    if features is None:
        print("Could not extract features.")
        return
    
    features = scaler.transform([features])  
    
    prediction = model.predict(features)
    probability = model.predict_proba(features)[0][1]
    
    if prediction[0] == 1:
        print(f"Prediction: Alzheimer's detected")
    else:
        print(f"Prediction: Healthy Control")
    
    print(f"Confidence (AD probability): {probability:.4f}")


#Testing Audio
print("Testing Results: ")
test_audio = r"C:\College\ML\test-20260315T092507Z-1-001\test\ADReSS-IS2020-test\ADReSS-IS2020-data\test\Full_wave_enhanced_audio\S163.wav"
predict_audio(test_audio, knn, scaler)
predict_audio(test_audio, log_model, scaler)
predict_audio(test_audio , dt, scaler)

# ROC CURVE