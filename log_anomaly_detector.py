import re
import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import IsolationForest

def load_logs(file_path):
    with open(file_path, "r") as f:
        return [line.strip() for line in f.readlines() if line.strip()]

def preprocess(logs):
    # remove timestamps and numbers
    cleaned = []
    for log in logs:
        log = re.sub(r"\d+", "", log)
        log = re.sub(r"\[.*?\]", "", log)
        cleaned.append(log.lower())
    return cleaned

def detect_anomalies(logs):
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(logs)

    model = IsolationForest(contamination=0.1, random_state=42)
    model.fit(X)

    preds = model.predict(X)
    return preds

def main():
    if len(sys.argv) < 2:
        print("Usage: python log_anomaly_detector.py logfile.txt")
        return

    logs = load_logs(sys.argv[1])
    processed = preprocess(logs)
    preds = detect_anomalies(processed)

    print("\n🚨 Anomalies Detected:\n")
    for log, pred in zip(logs, preds):
        if pred == -1:
            print(log)

if __name__ == "__main__":
    main()
