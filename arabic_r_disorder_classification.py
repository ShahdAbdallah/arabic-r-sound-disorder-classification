import os
import argparse
import numpy as np
import librosa

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


def extract_features(audio_path, sr=8000, duration=2.0):
    y, sr = librosa.load(audio_path, sr=sr)

    y, _ = librosa.effects.trim(y, top_db=25)

    target_len = int(sr * duration)

    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]

    rms = librosa.feature.rms(y=y).mean()
    zcr = librosa.feature.zero_crossing_rate(y).mean()

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=12)
    delta = librosa.feature.delta(mfcc)
    delta_delta = librosa.feature.delta(mfcc, order=2)

    mfcc_mean = mfcc.mean(axis=1)
    mfcc_std = mfcc.std(axis=1)

    delta_mean = delta.mean(axis=1)
    delta_std = delta.std(axis=1)

    delta_delta_mean = delta_delta.mean(axis=1)
    delta_delta_std = delta_delta.std(axis=1)

    pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
    pitch_values = pitches[pitches > 0]

    if len(pitch_values) > 0:
        pitch_mean = np.mean(pitch_values)
        pitch_std = np.std(pitch_values)
        pitch_min = np.min(pitch_values)
        pitch_max = np.max(pitch_values)
    else:
        pitch_mean = 0
        pitch_std = 0
        pitch_min = 0
        pitch_max = 0

    features = np.concatenate([
        [rms, zcr, pitch_mean, pitch_std, pitch_min, pitch_max],
        mfcc_mean,
        mfcc_std,
        delta_mean,
        delta_std,
        delta_delta_mean,
        delta_delta_std
    ])

    return features


def load_dataset(dataset_path):
    features = []
    labels = []

    for label in sorted(os.listdir(dataset_path)):
        class_path = os.path.join(dataset_path, label)

        if not os.path.isdir(class_path):
            continue

        for file_name in os.listdir(class_path):
            if not file_name.lower().endswith((".wav", ".mp3", ".flac", ".m4a")):
                continue

            audio_path = os.path.join(class_path, file_name)

            try:
                feature_vector = extract_features(audio_path)
                features.append(feature_vector)
                labels.append(label)
            except Exception as e:
                print(f"Skipped {audio_path}: {e}")

    return np.array(features), np.array(labels)


def convert_to_binary_labels(labels, normal_label="correct"):
    binary_labels = []

    for label in labels:
        if label.lower() == normal_label.lower():
            binary_labels.append("normal")
        else:
            binary_labels.append("abnormal")

    return np.array(binary_labels)


def train_and_evaluate(model, model_name, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)

    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)
    print("Accuracy:", round(acc * 100, 2), "%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    return acc


def run_experiment(dataset_path, binary=False):
    X, y = load_dataset(dataset_path)

    if len(X) == 0:
        raise ValueError("No audio files found. Check dataset path and folder structure.")

    if binary:
        y = convert_to_binary_labels(y, normal_label="correct")

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    models = {
        "SVM": SVC(kernel="linear", C=1.0),
        "Random Forest": RandomForestClassifier(
            n_estimators=500,
            max_depth=20,
            random_state=42
        )
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            eval_metric="mlogloss",
            random_state=42
        )

    results = {}

    for name, model in models.items():
        acc = train_and_evaluate(
            model,
            name,
            X_train,
            X_test,
            y_train,
            y_test
        )
        results[name] = acc

    print("\nFinal Accuracy Summary:")
    for name, acc in results.items():
        print(f"{name}: {round(acc * 100, 2)}%")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Path to dataset folder"
    )

    parser.add_argument(
        "--binary",
        action="store_true",
        help="Use binary classification: normal vs abnormal"
    )

    args = parser.parse_args()

    run_experiment(args.dataset, binary=args.binary)


if __name__ == "__main__":
    main()