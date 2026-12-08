"""
AI-Powered Intelligent Cybersecurity Threat Detection and Intrusion Prevention System
=====================================================================================
One file, whole system:

    Traffic (Scapy live capture or simulator)  ->  Pandas feature table
        ->  AI engine (scikit-learn + TensorFlow neural network, anomaly detection)
        ->  Risk score + MITRE ATT&CK  ->  Alerts, firewall blocking, logs (SQLite / MySQL / MongoDB)
        ->  Flask REST API  ->  ReactJS dashboard (HTML + CSS + JavaScript, served by this same file)

Run
    pip install flask scikit-learn pandas numpy joblib reportlab
    python app.py                       # first run trains the models, then http://127.0.0.1:5001
    python app.py --live                # real packet capture (pip install scapy, run as administrator/root)

Optional (all auto-detected)
    pip install tensorflow              # the neural network then uses TensorFlow/Keras instead of scikit-learn
    DB_TYPE=mysql   MYSQL_HOST=... MYSQL_USER=... MYSQL_PASSWORD=... MYSQL_DB=ids      (pip install pymysql)
    DB_TYPE=mongodb MONGO_URI=mongodb://localhost:27017                                  (pip install pymongo)
    PORT=5002 python app.py             # use another port if 5001 is taken (macOS uses 5000 for AirPlay)

Demo logins:  admin/admin123 (full)   analyst/analyst123 (triage)   viewer/viewer123 (read-only)
"""
import os, sys, io, csv, json, time, math, queue, random, string, re, sqlite3, subprocess, platform
import shutil, threading, warnings, collections, importlib.util, urllib.request
from collections import Counter
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, jsonify, Response
from werkzeug.security import generate_password_hash, check_password_hash
from itsdangerous import URLSafeTimedSerializer, BadSignature
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, IsolationForest
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, precision_score, recall_score

warnings.filterwarnings("ignore")
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# =====================================================================================
# 1. CONFIGURATION  (everything can be overridden with environment variables)
# =====================================================================================
PROJECT_NAME = "AI-Powered Intelligent Cybersecurity Threat Detection and Intrusion Prevention System"
GROUP_MEMBER = "Gajula Jayadeep (23B81A05E8)"
SECRET_KEY = os.environ.get("IDS_SECRET", "change-me-in-production")
CONF_THRESHOLD = 0.60                 # minimum classifier confidence to name an attack
MAX_FAILED_LOGINS, LOCKOUT_SECONDS = 5, 300
WHITELIST = {"127.0.0.1", "10.0.0.1"}  # these addresses are never blocked
REAL_FIREWALL = os.environ.get("IDS_REAL_FIREWALL") == "1"   # real iptables rules (Linux + root only)
RISK_RATE_LIMIT, RISK_TEMP_BLOCK, RISK_PERMANENT_BLOCK = 40, 60, 85
TEMP_BLOCK_SECONDS = 900
WEBHOOK_URL = os.environ.get("WEBHOOK_URL")                  # optional: alerts are POSTed here (Slack, Teams, ...)

DB_TYPE = os.environ.get("DB_TYPE", "sqlite").lower()        # sqlite | mysql | mongodb
PORT = int(os.environ.get("PORT", 5001))                     # 5001 because macOS uses port 5000 for AirPlay

USE_TENSORFLOW = False
if os.environ.get("USE_TENSORFLOW", "1") == "1" and importlib.util.find_spec("tensorflow"):
    try:
        import tensorflow as tf
        USE_TENSORFLOW = True
    except Exception:
        USE_TENSORFLOW = False

# =====================================================================================
# 2. TRAINING DATA  (Pandas)  -  flow statistics in the style of CICIDS2017 + phishing URLs
# =====================================================================================
FEATURES = ["pkts_per_s", "bytes_per_s", "avg_pkt_size", "pkt_size_std", "syn_ratio", "rst_ratio",
            "unique_dst_ports", "conn_per_min", "dst_port", "duration", "iat_std", "bytes_ratio", "auth_fail_rate"]
CLASSES = ["Normal", "DDoS", "PortScan", "BruteForce", "Malware-C2"]

# How each traffic type looks.  ("ln", median, spread) = log-normal, ("u", low, high) = uniform,
# ("int", low, high) = integer, ("pick", [values]) = random choice.  bytes_per_s is derived.
PROFILES = {
    "Normal": dict(pkts_per_s=("ln", 25, .9), avg_pkt_size=("u", 250, 1000), pkt_size_std=("u", 150, 500), syn_ratio=("u", .02, .3),
                   rst_ratio=("u", 0, .05), unique_dst_ports=("int", 1, 4), conn_per_min=("ln", 8, .8), dst_port=("pick", [80, 443, 53, 8080, 25, 993]),
                   duration=("ln", 8, 1), iat_std=("ln", .4, .8), bytes_ratio=("ln", 1.2, .6), auth_fail_rate=("u", 0, .5)),
    "DDoS": dict(pkts_per_s=("ln", 6000, .7), avg_pkt_size=("u", 40, 160), pkt_size_std=("u", 2, 40), syn_ratio=("u", .7, 1),
                 rst_ratio=("u", 0, .1), unique_dst_ports=("int", 1, 3), conn_per_min=("ln", 1800, .8), dst_port=("pick", [80, 443]),
                 duration=("u", 1, 60), iat_std=("ln", .001, .6), bytes_ratio=("ln", 40, .5), auth_fail_rate=("u", 0, .5)),
    "PortScan": dict(pkts_per_s=("ln", 300, .8), avg_pkt_size=("u", 40, 70), pkt_size_std=("u", 1, 10), syn_ratio=("u", .85, 1),
                     rst_ratio=("u", .4, .9), unique_dst_ports=("int", 60, 1000), conn_per_min=("ln", 250, .7), dst_port=("int", 1, 65535),
                     duration=("u", 1, 30), iat_std=("ln", .01, .7), bytes_ratio=("ln", 3, .4), auth_fail_rate=("u", 0, .5)),
    "BruteForce": dict(pkts_per_s=("ln", 35, .6), avg_pkt_size=("u", 90, 220), pkt_size_std=("u", 10, 60), syn_ratio=("u", .15, .45),
                       rst_ratio=("u", .05, .3), unique_dst_ports=("int", 1, 2), conn_per_min=("ln", 90, .6), dst_port=("pick", [22, 21, 3389, 23]),
                       duration=("u", 5, 120), iat_std=("ln", .05, .5), bytes_ratio=("ln", 1, .3), auth_fail_rate=("ln", 60, .6)),
    "Malware-C2": dict(pkts_per_s=("ln", 2.5, .5), avg_pkt_size=("u", 80, 350), pkt_size_std=("u", 5, 30), syn_ratio=("u", .05, .3),
                       rst_ratio=("u", 0, .05), unique_dst_ports=("int", 1, 3), conn_per_min=("ln", 3, .5), dst_port=("pick", [4444, 6667, 8081, 1337, 31337]),
                       duration=("u", 300, 3600), iat_std=("ln", .02, .4), bytes_ratio=("ln", .2, .5), auth_fail_rate=("u", 0, .5)),
    # Two attack types that are NOT used for training - they test zero-day detection.
    "Unseen-SlowLoris": dict(pkts_per_s=("ln", 4, .5), avg_pkt_size=("u", 40, 90), pkt_size_std=("u", 1, 8), syn_ratio=("u", .3, .6),
                             rst_ratio=("u", 0, .05), unique_dst_ports=("int", 1, 2), conn_per_min=("ln", 90, .6), dst_port=("pick", [80, 443]),
                             duration=("u", 200, 1500), iat_std=("ln", 2.5, .6), bytes_ratio=("ln", 6, .5), auth_fail_rate=("u", 0, .5)),
    "Unseen-Exfiltration": dict(pkts_per_s=("ln", 250, .6), avg_pkt_size=("u", 900, 1500), pkt_size_std=("u", 5, 60), syn_ratio=("u", .01, .05),
                                rst_ratio=("u", 0, .02), unique_dst_ports=("int", 1, 2), conn_per_min=("ln", 2, .4), dst_port=("pick", [443, 22, 21]),
                                duration=("u", 200, 1500), iat_std=("ln", .15, .5), bytes_ratio=("ln", .05, .5), auth_fail_rate=("u", 0, .4)),
}

def gen_flows(label, n, rng):
    """Generate n synthetic flows of one traffic type as a Pandas DataFrame."""
    cols = {}
    for name, spec in PROFILES[label].items():
        kind = spec[0]
        if kind == "ln":     cols[name] = rng.lognormal(np.log(spec[1]), spec[2], n)
        elif kind == "u":    cols[name] = rng.uniform(spec[1], spec[2], n)
        elif kind == "int":  cols[name] = rng.integers(spec[1], spec[2], n)
        else:                cols[name] = rng.choice(spec[1], n)
    cols["bytes_per_s"] = cols["pkts_per_s"] * cols["avg_pkt_size"]
    df = pd.DataFrame(cols)[FEATURES].astype(float)
    if label.startswith("Unseen"):
        df = df * np.exp(rng.normal(0, .2, df.shape))
    df["label"] = label
    return df

def make_dataset(n_per_class=3000, seed=42, blur=0.15):
    """Training table.  15% of flows are blended with another class and all values get noise,
    so the models face realistic, overlapping traffic instead of perfectly separable data."""
    rng = np.random.default_rng(seed)
    df = pd.concat([gen_flows(c, n_per_class, rng) for c in CLASSES], ignore_index=True)
    values, labels = df[FEATURES].to_numpy(), df["label"].to_numpy()
    for i in rng.choice(len(df), int(blur * len(df)), replace=False):
        j = rng.integers(len(df))
        while labels[j] == labels[i]:
            j = rng.integers(len(df))
        a, b = np.maximum(values[i], 1e-3), np.maximum(values[j], 1e-3)
        values[i] = np.exp(.5 * np.log(a) + .5 * np.log(b))
    df[FEATURES] = values * np.exp(rng.normal(0, .2, values.shape))
    return df.sample(frac=1, random_state=1).reset_index(drop=True)

LEGIT_SITES = ["google.com", "wikipedia.org", "github.com", "cvr.ac.in", "microsoft.com", "amazon.in", "stackoverflow.com",
               "youtube.com", "linkedin.com", "python.org", "nptel.ac.in", "irctc.co.in", "sbi.co.in", "flipkart.com"]
BRANDS = ["paypal", "sbi", "hdfc", "amazon", "netflix", "microsoft", "google", "apple", "icici", "instagram"]
WORDS = ["login", "verify", "secure", "update", "account", "signin", "confirm", "banking", "wallet", "support"]
BAD_TLDS = ["xyz", "top", "tk", "ml", "click", "online", "site", "icu", "cf"]

def _rand_text(rnd, n):
    return "".join(rnd.choices(string.ascii_lowercase + string.digits, k=n))

def make_urls(n=4000, seed=7):
    """Legitimate and phishing-style URLs for training the phishing model."""
    rnd, rows = random.Random(seed), []
    for _ in range(n):
        site = rnd.choice(LEGIT_SITES)
        path = "/".join(rnd.choice(["docs", "about", "search", "wiki", "home", "learn"]) for _ in range(rnd.randint(0, 3)))
        rows.append((f"https://{rnd.choice(['', 'www.', 'mail.', 'docs.'])}{site}/{path}", 0))
        brand, word, tld, kind = rnd.choice(BRANDS), rnd.choice(WORDS), rnd.choice(BAD_TLDS), rnd.random()
        if kind < .25:   url = f"http://{brand}-{word}-{rnd.choice(WORDS)}.{tld}/{word}.php?id={_rand_text(rnd, 12)}"
        elif kind < .5:  url = f"http://{rnd.randint(11, 223)}.{rnd.randint(0, 255)}.{rnd.randint(0, 255)}.{rnd.randint(1, 254)}/{brand}/{word}"
        elif kind < .75: url = f"https://{word}.{brand}.com.{_rand_text(rnd, 6)}.{tld}/{word}?session={_rand_text(rnd, 24)}"
        else:            url = f"http://{brand}.com@{_rand_text(rnd, 8)}.{tld}/{word}/{_rand_text(rnd, 10)}.html"
        rows.append((url, 1))
        if rnd.random() < .35:      # hard cases: odd-looking legitimate URLs ...
            rows.append((rnd.choice([f"http://{rnd.choice(LEGIT_SITES)}/{_rand_text(rnd, 10)}?ref={_rand_text(rnd, 20)}&id={rnd.randint(1000, 99999)}",
                                     f"https://{rnd.choice(['login', 'account', 'secure', 'support'])}.{rnd.choice(LEGIT_SITES)}/signin"]), 0))
        if rnd.random() < .35:      # ... and clean-looking phishing URLs
            rows.append((rnd.choice([f"https://{brand}-{word}.com/{word}", f"https://www.{brand}.{rnd.choice(['online', 'site', 'top'])}/"]), 1))
    return pd.DataFrame(rows, columns=["url", "label"])

# =====================================================================================
# 3. AI MODELS  (scikit-learn  +  TensorFlow/Keras)
# =====================================================================================
class NeuralNet:
    """Neural-network classifier.  Uses TensorFlow/Keras when it is installed,
    otherwise falls back to scikit-learn's MLPClassifier.  Same interface either way."""

    def __init__(self):
        self.scaler, self.keras, self.mlp, self.classes_ = StandardScaler(), None, None, None
        self.backend = "TensorFlow/Keras" if USE_TENSORFLOW else "scikit-learn MLP"

    def _prepare(self, X):
        return self.scaler.transform(np.log1p(np.asarray(X, dtype=float)))

    def fit(self, X, y):
        self.classes_ = np.array(sorted(set(y)))
        target = np.searchsorted(self.classes_, np.asarray(y))
        Z = self.scaler.fit_transform(np.log1p(np.asarray(X, dtype=float)))
        if USE_TENSORFLOW:
            tf.random.set_seed(7)
            layers = tf.keras.layers
            self.keras = tf.keras.Sequential([layers.Input(shape=(Z.shape[1],)), layers.Dense(64, activation="relu"), layers.Dropout(.1),
                                              layers.Dense(32, activation="relu"), layers.Dense(len(self.classes_), activation="softmax")])
            self.keras.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
            self.keras.fit(Z, target, epochs=40, batch_size=64, verbose=0)
        else:
            self.mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=7).fit(Z, target)
        return self

    def predict_proba(self, X):
        Z = self._prepare(X)
        return self.keras.predict(Z, verbose=0) if self.keras is not None else self.mlp.predict_proba(Z)

    def __getstate__(self):                      # Keras models are saved as JSON + weights so joblib can pickle them
        state = self.__dict__.copy()
        if self.keras is not None:
            state["keras"] = (self.keras.to_json(), self.keras.get_weights())
        return state

    def __setstate__(self, state):
        if state.get("keras") is not None:
            model = tf.keras.models.model_from_json(state["keras"][0])
            model.set_weights(state["keras"][1])
            state["keras"] = model
        self.__dict__.update(state)


class Ensemble:
    """Soft voting: the class probabilities of all member models are averaged."""

    def __init__(self, members):
        self.members = members                   # {"RandomForest": model, ...}
        self.classes_ = next(iter(members.values())).classes_

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.members.values()], axis=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def train(extra_normal=None):
    """Train and evaluate every model, then save them to model/.  Prints a full report."""
    os.makedirs("model", exist_ok=True)
    df = make_dataset()
    if extra_normal is not None and len(extra_normal):         # analyst-corrected false positives
        extra = extra_normal[FEATURES].copy(); extra["label"] = "Normal"
        df = pd.concat([df, extra], ignore_index=True)
    X, y = df[FEATURES], df["label"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.25, stratify=y, random_state=7)
    print(f"Dataset: {len(df)} flows, {len(FEATURES)} features, classes={CLASSES}\nTrain {len(X_train)} | Test {len(X_test)}\n")

    # ---- 1. supervised classifiers (known attacks) ----
    members = {"RandomForest": RandomForestClassifier(n_estimators=200, max_depth=16, n_jobs=-1, random_state=7),
               "GradientBoosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=.1, random_state=7),
               "Neural Network": NeuralNet()}
    results = []
    print("=== Model comparison (test set) ===")
    for name, model in members.items():
        started = time.time(); model.fit(X_train, y_train); seconds = time.time() - started
        label = name if name != "Neural Network" else f"Neural Network ({model.backend})"
        results.append(evaluate(label, y_test, model.classes_[model.predict_proba(X_test).argmax(axis=1)], seconds))
    ensemble = Ensemble(members)
    predicted = ensemble.predict(X_test)
    results.append(evaluate("Ensemble (final)", y_test, predicted, sum(r["train_s"] for r in results)))
    print("\n=== Ensemble classification report ===")
    print(classification_report(y_test, predicted, digits=3))
    matrix = confusion_matrix(y_test, predicted, labels=CLASSES)

    # ---- 2. anomaly detectors, trained on NORMAL traffic only (zero-day / unknown behaviour) ----
    normal = X_train[y_train == "Normal"]
    scaler = StandardScaler().fit(np.log1p(normal.to_numpy()))
    Z = scaler.transform(np.log1p(normal.to_numpy()))
    autoencoder = MLPRegressor(hidden_layer_sizes=(10, 4, 10), max_iter=600, random_state=7).fit(Z, Z)

    def reconstruction_error(frame):
        z = scaler.transform(np.log1p(frame.to_numpy()))
        return ((autoencoder.predict(z) - z) ** 2).mean(axis=1)

    threshold = float(np.percentile(reconstruction_error(normal), 99))
    iso = IsolationForest(n_estimators=200, contamination=.01, random_state=7).fit(normal)
    is_anomaly = lambda frame: (reconstruction_error(frame) > threshold) | (iso.predict(frame) == -1)

    print("=== Zero-day test: attack types never seen in training ===")
    rng, zero_day = np.random.default_rng(99), {}
    for name in ["Unseen-SlowLoris", "Unseen-Exfiltration"]:
        zero_day[name] = float(is_anomaly(gen_flows(name, 1000, rng)[FEATURES]).mean())
        print(f"{name:<22} detected as anomaly: {zero_day[name] * 100:5.1f}%")
    false_alarm = float(is_anomaly(X_test[y_test == "Normal"]).mean())
    print(f"Normal traffic wrongly flagged by the anomaly layer: {false_alarm * 100:.2f}%\n")

    logs = np.log1p(normal.to_numpy())
    joblib.dump({"ensemble": ensemble, "autoencoder": autoencoder, "scaler": scaler, "threshold": threshold, "iso": iso,
                 "baseline": {"mean": logs.mean(0), "std": logs.std(0) + 1e-6}}, "model/ids_models.joblib")

    # ---- 3. phishing URL model ----
    urls = make_urls()
    Xu = np.array([url_features(u) for u in urls.url])
    Xa, Xb, ya, yb = train_test_split(Xu, urls.label, test_size=.25, stratify=urls.label, random_state=3)
    phish_model = RandomForestClassifier(n_estimators=150, random_state=3).fit(Xa, ya)
    pred = phish_model.predict(Xb)
    phishing_scores = dict(accuracy=accuracy_score(yb, pred), precision=precision_score(yb, pred), recall=recall_score(yb, pred), f1=f1_score(yb, pred))
    print("=== Phishing URL model ===\n" + "  ".join(f"{k}={v * 100:.2f}%" for k, v in phishing_scores.items()))
    joblib.dump(phish_model, "model/phishing.joblib")

    json.dump({"models": results, "classes": CLASSES, "confusion": matrix.tolist(), "zero_day": zero_day, "anomaly_fp_rate": false_alarm,
               "phishing": phishing_scores, "n_features": len(FEATURES), "nn_backend": members["Neural Network"].backend,
               "trained_on": "synthetic CICIDS2017-style flows (replace with real data in Stage 2)",
               "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")}, open("model/metrics.json", "w"), indent=1)
    print("\nSaved: model/ids_models.joblib, model/phishing.joblib, model/metrics.json")


def evaluate(name, y_true, y_pred, seconds):
    row = dict(model=name, accuracy=accuracy_score(y_true, y_pred), macro_f1=f1_score(y_true, y_pred, average="macro"),
               precision=precision_score(y_true, y_pred, average="macro"), recall=recall_score(y_true, y_pred, average="macro"), train_s=seconds)
    print(f"{name:<34} acc={row['accuracy'] * 100:5.2f}%  F1={row['macro_f1']:.3f}  train={seconds:5.1f}s")
    return row

# =====================================================================================
# 4. THREAT INTELLIGENCE  -  MITRE ATT&CK, severity, geo-IP, blocklist, risk score
# =====================================================================================
MITRE = {"DDoS": ("T1498", "Network Denial of Service"), "PortScan": ("T1046", "Network Service Discovery"),
         "BruteForce": ("T1110", "Brute Force"), "Malware-C2": ("T1071", "Application Layer Protocol (C2)"),
         "Phishing": ("T1566", "Phishing"), "Anomaly": ("-", "Unknown / zero-day behaviour")}
SEVERITY = {"DDoS": "Critical", "Malware-C2": "High", "BruteForce": "High", "PortScan": "Medium", "Anomaly": "Medium", "Phishing": "High"}
SEVERITY_POINTS = {"Critical": 30, "High": 20, "Medium": 10}
GEO = {"203.0.113.": "Russia", "198.51.100.": "China", "185.220.101.": "Germany", "192.0.2.": "Brazil",
       "45.155.205.": "Netherlands", "192.168.": "Internal LAN"}          # demo table - use MaxMind GeoLite2 in production
BLOCKLIST = {"203.0.113.45", "203.0.113.46", "185.220.101.7", "198.51.100.23"}   # demo threat-intel feed

def country_of(ip):
    return next((name for prefix, name in GEO.items() if ip.startswith(prefix)), "Unknown")

def risk_score(confidence, severity, repeats, on_blocklist, both_anomaly_layers=False):
    """0-100 score from model confidence, severity, repeat offences and threat-intel hits."""
    score = 50 * confidence + SEVERITY_POINTS.get(severity, 0) + min(repeats, 5) * 3
    score += 15 if on_blocklist else 0
    score += 8 if both_anomaly_layers else 0
    return int(max(0, min(100, round(score))))

# =====================================================================================
# 5. DETECTION ENGINE  -  ensemble + anomaly layer + explanation
# =====================================================================================
class Detector:
    """Loads the trained models and judges one network flow at a time."""

    def __init__(self, path="model/ids_models.joblib"):
        saved = joblib.load(path)
        self.ensemble, self.autoencoder, self.scaler = saved["ensemble"], saved["autoencoder"], saved["scaler"]
        self.threshold, self.iso, self.baseline = saved["threshold"], saved["iso"], saved["baseline"]
        self.classes = list(self.ensemble.classes_)
        self.repeat_offences = Counter()

    def reconstruction_error(self, x):
        z = self.scaler.transform(np.log1p(x))
        return float(((self.autoencoder.predict(z) - z) ** 2).mean())

    def explain(self, x):
        """Which features are furthest from normal traffic (in standard deviations)?"""
        z = (np.log1p(x) - self.baseline["mean"]) / self.baseline["std"]
        top = np.argsort(-np.abs(z))[:3]
        return [f"{FEATURES[i]} {'high' if z[i] > 0 else 'low'} ({z[i]:+.1f}σ vs normal)" for i in top if abs(z[i]) > 1.5]

    def predict(self, flow):
        x = np.array([[flow[name] for name in FEATURES]], dtype=float)
        frame = pd.DataFrame(x, columns=FEATURES)
        probabilities = self.ensemble.predict_proba(frame)[0]
        best = int(probabilities.argmax()); label, confidence = self.classes[best], float(probabilities[best])
        autoencoder_flag = self.reconstruction_error(x) > self.threshold
        isolation_flag = self.iso.predict(frame)[0] == -1
        anomalous = autoencoder_flag or isolation_flag

        if label != "Normal" and confidence >= CONF_THRESHOLD:
            verdict = label                                       # a known attack
        elif anomalous:
            verdict = "Anomaly"                                   # unknown / zero-day behaviour
            confidence = max(.55, min(.99, 1 - float(probabilities[self.classes.index("Normal")]) * .5))
        else:
            return {"label": "Normal"}
        return {"label": verdict, "confidence": round(confidence, 3), "severity": SEVERITY[verdict], "anomaly": anomalous,
                "both_layers": bool(autoencoder_flag and isolation_flag), "reasons": self.explain(x[0]), "mitre": MITRE[verdict]}

# =====================================================================================
# 6. PHISHING URL DETECTION
# =====================================================================================
CREDENTIAL_WORDS = ["login", "verify", "secure", "update", "account", "signin", "confirm", "bank", "wallet", "support", "password"]
BAD_TLD_SET = set(BAD_TLDS) | {"gq"}
URL_FEATURE_NAMES = ["url_len", "host_len", "dots", "hyphens", "digits_ratio", "has_at", "is_ip", "https", "subdomains",
                     "keywords", "bad_tld", "entropy", "query_len", "path_depth", "brand_misuse", "punycode"]

def _entropy(text):
    if not text: return 0.0
    counts = Counter(text)
    return -sum(c / len(text) * math.log2(c / len(text)) for c in counts.values())

def url_features(url):
    parsed = urlparse(url if "://" in url else "http://" + url)
    host = parsed.hostname or ""; parts = host.split(".")
    official = lambda b: any(host == b + s or host.endswith("." + b + s) for s in (".com", ".in", ".co.in"))
    return [len(url), len(host), host.count("."), host.count("-"), sum(c.isdigit() for c in url) / max(len(url), 1),
            int("@" in url), int(bool(re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host))), int(parsed.scheme == "https"),
            max(len(parts) - 2, 0), sum(w in url.lower() for w in CREDENTIAL_WORDS), int(parts[-1] in BAD_TLD_SET), _entropy(host),
            len(parsed.query), parsed.path.count("/"), int(any(b in host and not official(b) for b in BRANDS)), int("xn--" in host)]

class PhishingModel:
    def __init__(self, path="model/phishing.joblib"):
        self.model = joblib.load(path)

    def check(self, url):
        features = url_features(url); named = dict(zip(URL_FEATURE_NAMES, features))
        score = float(self.model.predict_proba(np.array([features]))[0][1])
        verdict = "Phishing" if score >= .5 else "Safe"
        clues = []
        if named["is_ip"]: clues.append("IP address used instead of a domain")
        if named["has_at"]: clues.append("'@' in the URL hides the real host")
        if named["bad_tld"]: clues.append("suspicious top-level domain")
        if named["keywords"] >= 2: clues.append("several credential keywords (login / verify / secure ...)")
        if named["brand_misuse"]: clues.append("brand name used outside its official domain")
        if named["subdomains"] >= 3: clues.append("many nested subdomains")
        if not named["https"]: clues.append("no HTTPS")
        if named["punycode"]: clues.append("punycode (look-alike characters)")
        return {"url": url, "verdict": verdict, "score": round(score * 100, 1), "reasons": clues[:4] if verdict == "Phishing" else []}

# =====================================================================================
# 7. DATABASE  -  SQLite (default), MySQL or MongoDB behind one tiny interface
#    insert / find / update / upsert / count   ->   the rest of the program never sees SQL or Mongo syntax
# =====================================================================================
SCHEMA = {   # portable column types (work in SQLite and MySQL)
    "users":    {"username": "VARCHAR(100)", "pw": "VARCHAR(255)", "role": "VARCHAR(20)", "failed": "INT", "locked_until": "DOUBLE"},
    "alerts":   {"ts": "DOUBLE", "src_ip": "VARCHAR(64)", "country": "VARCHAR(64)", "attack": "VARCHAR(32)", "mitre": "VARCHAR(100)",
                 "severity": "VARCHAR(16)", "risk": "INT", "confidence": "DOUBLE", "anomaly": "INT", "action": "VARCHAR(32)",
                 "reasons": "TEXT", "status": "VARCHAR(20)", "flow": "TEXT"},
    "blocked":  {"ip": "VARCHAR(64)", "ts": "DOUBLE", "reason": "VARCHAR(64)", "expires": "DOUBLE", "active": "INT", "mode": "VARCHAR(16)"},
    "traffic":  {"ts": "INT", "total": "INT", "malicious": "INT"},
    "phishing": {"ts": "DOUBLE", "url": "TEXT", "verdict": "VARCHAR(16)", "score": "DOUBLE", "reasons": "TEXT", "source": "VARCHAR(64)"},
    "audit":    {"ts": "DOUBLE", "actor": "VARCHAR(64)", "action": "VARCHAR(40)", "detail": "TEXT"},
    "feedback": {"ts": "DOUBLE", "flow": "TEXT", "label": "VARCHAR(32)"},
}

class SqlStore:
    """SQLite or MySQL.  Both speak SQL; only the connection and the placeholder (? or %s) differ."""

    def __init__(self, kind):
        self.kind, self.lock = kind, threading.Lock()
        if kind == "mysql":
            import pymysql
            self.placeholder = "%s"
            self.conn = pymysql.connect(host=os.environ.get("MYSQL_HOST", "localhost"), user=os.environ.get("MYSQL_USER", "root"),
                                        password=os.environ.get("MYSQL_PASSWORD", ""), database=os.environ.get("MYSQL_DB", "ids"),
                                        autocommit=True, cursorclass=pymysql.cursors.DictCursor)
            primary_key = "INT AUTO_INCREMENT PRIMARY KEY"
        else:
            self.placeholder = "?"
            self.conn = sqlite3.connect("ids.db", check_same_thread=False)
            self.conn.row_factory = sqlite3.Row
            primary_key = "INTEGER PRIMARY KEY AUTOINCREMENT"
        for table, columns in SCHEMA.items():
            body = ", ".join(f"{name} {kind_}" for name, kind_ in columns.items())
            self._run(f"CREATE TABLE IF NOT EXISTS {table} (id {primary_key}, {body})")

    def _run(self, sql, args=()):
        with self.lock:
            if self.kind == "mysql":
                self.conn.ping(reconnect=True)
            cursor = self.conn.cursor()
            cursor.execute(sql, args)
            rows = [dict(r) for r in cursor.fetchall()] if cursor.description else []
            self.conn.commit()
            return rows, cursor.lastrowid

    def insert(self, table, doc):
        marks = ",".join([self.placeholder] * len(doc))
        return self._run(f"INSERT INTO {table} ({','.join(doc)}) VALUES ({marks})", list(doc.values()))[1]

    def find(self, table, where=None, order=None, limit=0):
        sql, args = f"SELECT * FROM {table}", []
        if where:
            sql += " WHERE " + " AND ".join(f"{k}={self.placeholder}" for k in where); args = list(where.values())
        if order:
            sql += f" ORDER BY {order[0]} {'DESC' if order[1] else 'ASC'}"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return self._run(sql, args)[0]

    def count(self, table, where=None):
        return len(self.find(table, where))

    def update(self, table, where, changes):
        sets = ",".join(f"{k}={self.placeholder}" for k in changes)
        conditions = " AND ".join(f"{k}={self.placeholder}" for k in where)
        self._run(f"UPDATE {table} SET {sets} WHERE {conditions}", list(changes.values()) + list(where.values()))

    def upsert(self, table, where, doc):
        self.update(table, where, doc) if self.count(table, where) else self.insert(table, doc)


class MongoStore:
    """MongoDB.  Every document also gets an integer 'id' so the API behaves like the SQL stores."""

    def __init__(self):
        from pymongo import MongoClient
        self.db = MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:27017"))[os.environ.get("MONGO_DB", "ids")]

    def insert(self, table, doc):
        from pymongo import ReturnDocument
        counter = self.db.counters.find_one_and_update({"_id": table}, {"$inc": {"n": 1}}, upsert=True, return_document=ReturnDocument.AFTER)
        self.db[table].insert_one({**doc, "id": counter["n"]})
        return counter["n"]

    def find(self, table, where=None, order=None, limit=0):
        cursor = self.db[table].find(where or {}, {"_id": 0})
        if order: cursor = cursor.sort(order[0], -1 if order[1] else 1)
        if limit: cursor = cursor.limit(int(limit))
        return list(cursor)

    def count(self, table, where=None):
        return self.db[table].count_documents(where or {})

    def update(self, table, where, changes):
        self.db[table].update_many(where, {"$set": changes})

    def upsert(self, table, where, doc):
        self.db[table].update_one(where, {"$set": doc}, upsert=True)


store = None      # created in main(): SqlStore("sqlite"|"mysql") or MongoStore()

def open_store():
    return MongoStore() if DB_TYPE in ("mongodb", "mongo") else SqlStore("mysql" if DB_TYPE == "mysql" else "sqlite")

def audit(actor, action, detail=""):
    store.insert("audit", {"ts": time.time(), "actor": actor, "action": action, "detail": str(detail)})

# =====================================================================================
# 8. INTRUSION PREVENTION  -  firewall actions (simulated unless IDS_REAL_FIREWALL=1 on Linux as root)
# =====================================================================================
def _real_firewall():
    return (REAL_FIREWALL and platform.system() == "Linux" and shutil.which("iptables")
            and hasattr(os, "geteuid") and os.geteuid() == 0)

def block_ip(ip, ttl=None):
    if ip in WHITELIST:
        return False, "whitelisted"
    if _real_firewall():
        subprocess.run(["iptables", "-I", "INPUT", "-s", ip, "-j", "DROP"], check=False)
    return True, ("iptables DROP" if _real_firewall() else "simulated DROP") + (f" for {ttl // 60} min" if ttl else " (permanent)")

def rate_limit_ip(ip):
    if ip in WHITELIST:
        return False, "whitelisted"
    if _real_firewall():
        subprocess.run(["iptables", "-I", "INPUT", "-s", ip, "-m", "limit", "--limit", "10/second", "-j", "ACCEPT"], check=False)
    return True, "rate-limited to 10 packets/s" + ("" if _real_firewall() else " (simulated)")

def unblock_ip(ip):
    if _real_firewall():
        subprocess.run(["iptables", "-D", "INPUT", "-s", ip, "-j", "DROP"], check=False)

NOTIFICATIONS = []     # recent notifications shown on the Admin page

def notify(alert):
    """High-risk alerts are logged and optionally POSTed to a webhook (Slack, Teams, ...)."""
    if alert["risk"] < 60:
        return
    text = f"[IDPS] {alert['severity']} {alert['attack']} from {alert['src_ip']} ({alert['country']}) risk {alert['risk']}/100 - {alert['action']}"
    NOTIFICATIONS.insert(0, {"ts": time.time(), "text": text}); del NOTIFICATIONS[50:]
    if WEBHOOK_URL:
        def post():
            try:
                urllib.request.urlopen(urllib.request.Request(WEBHOOK_URL, json.dumps({"text": text}).encode(), {"Content-Type": "application/json"}), timeout=8)
            except Exception:
                pass
        threading.Thread(target=post, daemon=True).start()

# =====================================================================================
# 9. TRAFFIC SOURCES  -  Scapy live capture, or a realistic simulator for demos
# =====================================================================================
class Simulator:
    """One second of traffic per call: normal flows plus rotating attack campaigns and phishing URLs."""
    ATTACKERS = {"DDoS": ["203.0.113.%d" % i for i in (45, 46, 88, 120, 131)], "PortScan": ["198.51.100.%d" % i for i in (23, 57, 91)],
                 "BruteForce": ["185.220.101.%d" % i for i in (7, 34, 62, 99)], "Malware-C2": ["192.168.1.%d" % i for i in (77, 142)],
                 "Unseen-SlowLoris": ["45.155.205.%d" % i for i in (11, 12)], "Unseen-Exfiltration": ["192.0.2.%d" % i for i in (50, 51)]}
    BAD_URLS = ["http://paypal-secure-login.xyz/verify.php?id=8f3k2j", "http://192.168.44.12/sbi/login", "https://account.update.hdfc.com.x8k2.top/signin?s=aa91",
                "http://amazon.com@kd82hs.tk/confirm/2s8d.html", "https://netflix-support.online/password"]
    GOOD_URLS = ["https://www.google.com/search", "https://github.com/", "https://cvr.ac.in/", "https://docs.python.org/3/", "https://www.wikipedia.org/"]

    def __init__(self):
        self.rng, self.campaign, self.until = np.random.default_rng(), None, 0

    def _current_campaign(self):
        now = time.time()
        if now > self.until:
            if self.campaign and random.random() < .5:
                self.campaign, self.until = None, now + random.randint(8, 20)          # quiet period
            else:
                self.campaign, self.until = random.choice(list(self.ATTACKERS)), now + random.randint(6, 14)
        return self.campaign

    def one_flow(self, label, ip):
        row = gen_flows(label, 1, self.rng).iloc[0].to_dict(); row.pop("label"); row["src_ip"] = ip
        return row

    def batch(self):
        load = int(6 + 4 * math.sin(time.time() / 25) + random.randint(0, 3))
        flows = [self.one_flow("Normal", "192.168.1.%d" % random.randint(2, 250)) for _ in range(load)]
        campaign = self._current_campaign()
        if campaign:
            flows += [self.one_flow(campaign, random.choice(self.ATTACKERS[campaign])) for _ in range(random.randint(1, 3))]
        urls = []
        if random.random() < .5:
            urls.append((random.choice(self.BAD_URLS if random.random() < .25 else self.GOOD_URLS), "192.168.1.%d" % random.randint(2, 250)))
        return flows, urls


class LiveCapture:
    """Real traffic with Scapy: packets are grouped per source IP and turned into the same 13 features."""

    def __init__(self, interface=None, window=2.0):
        self.interface, self.window, self.flows, self.lock = interface, window, {}, threading.Lock()

    def _on_packet(self, packet):
        from scapy.all import IP, TCP
        if IP not in packet:
            return
        with self.lock:
            f = self.flows.setdefault(packet[IP].src, dict(t0=time.time(), times=[], sizes=[], syn=0, rst=0, ports=set(), dport=0, auth=0))
            f["times"].append(time.time()); f["sizes"].append(len(packet))
            if TCP in packet:
                tcp = packet[TCP]
                f["ports"].add(tcp.dport); f["dport"] = tcp.dport
                f["syn"] += int(bool(tcp.flags & 0x02) and not tcp.flags & 0x10)
                f["rst"] += int(bool(tcp.flags & 0x04))
                f["auth"] += int(tcp.dport in (21, 22, 23, 3389) and bool(tcp.flags & 0x02))

    def start(self):
        from scapy.all import sniff
        threading.Thread(target=lambda: sniff(iface=self.interface, prn=self._on_packet, store=False), daemon=True).start()

    def drain(self):
        """Return finished flows (older than the window) as feature dictionaries."""
        done, now = [], time.time()
        with self.lock:
            for ip, f in list(self.flows.items()):
                span = max(now - f["t0"], 1e-3)
                if span < self.window:
                    continue
                n, sizes = len(f["sizes"]), np.array(f["sizes"])
                gaps = np.diff(f["times"]) if n > 1 else np.array([0.0])
                done.append(dict(src_ip=ip, pkts_per_s=n / span, bytes_per_s=sizes.sum() / span, avg_pkt_size=sizes.mean(), pkt_size_std=sizes.std(),
                                 syn_ratio=f["syn"] / n, rst_ratio=f["rst"] / n, unique_dst_ports=len(f["ports"]) or 1, conn_per_min=n / span * 6,
                                 dst_port=f["dport"], duration=span, iat_std=float(gaps.std()), bytes_ratio=1.0, auth_fail_rate=f["auth"] / span * 60))
                del self.flows[ip]
        return done

# =====================================================================================
# 10. DETECTION PIPELINE  -  flow -> AI verdict -> risk score -> alert -> automatic response
# =====================================================================================
detector = phishing = None       # loaded in main() once the models exist
STATS, STARTED, SUBSCRIBERS = Counter(), time.time(), []
ATTACK_TYPES = ("DDoS", "PortScan", "BruteForce", "Malware-C2", "Anomaly", "Phishing")

def publish(event):
    """Push an event to every browser connected to the live stream."""
    for q in list(SUBSCRIBERS):
        try: q.put_nowait(event)
        except queue.Full: pass

def respond(ip, attack, risk):
    """Playbook: the higher the risk, the stronger the response."""
    if ip in WHITELIST:
        return "Whitelisted"
    if store.count("blocked", {"ip": ip, "active": 1}):
        return "Already blocked"
    if risk >= RISK_PERMANENT_BLOCK or (attack == "DDoS" and risk >= RISK_TEMP_BLOCK + 10):
        mode, expires = "permanent", None
        ok, message = block_ip(ip)
    elif risk >= RISK_TEMP_BLOCK:
        mode, expires = "temporary", time.time() + TEMP_BLOCK_SECONDS
        ok, message = block_ip(ip, TEMP_BLOCK_SECONDS)
    elif risk >= RISK_RATE_LIMIT:
        ok, message = rate_limit_ip(ip)
        audit("system", "rate_limit", f"{ip} {message}")
        return "Rate-limited" if ok else "Alert"
    else:
        return "Monitor"
    if not ok:
        return "Alert"
    store.upsert("blocked", {"ip": ip}, {"ip": ip, "ts": time.time(), "reason": attack, "expires": expires, "active": 1, "mode": mode})
    audit("system", "auto_block", f"{ip} {attack} risk={risk} {message}")
    return "Blocked" if mode == "permanent" else "Temp-blocked"

def handle_flow(flow):
    """Analyse one flow.  Returns 1 if it was a threat, else 0."""
    ip = flow["src_ip"]
    if store.count("blocked", {"ip": ip, "active": 1}):
        STATS["dropped"] += 1
        return 0
    verdict = detector.predict(flow)
    STATS["total"] += 1
    if verdict["label"] == "Normal":
        return 0
    label = verdict["label"]
    STATS["malicious"] += 1; STATS[label] += 1
    detector.repeat_offences[ip] += 1
    risk = risk_score(verdict["confidence"], verdict["severity"], detector.repeat_offences[ip] - 1, ip in BLOCKLIST, verdict["both_layers"])
    action = respond(ip, label, risk)
    row = {"ts": time.time(), "src_ip": ip, "country": country_of(ip), "attack": label, "mitre": " ".join(MITRE[label]),
           "severity": verdict["severity"], "risk": risk, "confidence": verdict["confidence"], "anomaly": int(verdict["anomaly"]),
           "action": action, "reasons": json.dumps(verdict["reasons"]), "status": "open", "flow": json.dumps({k: float(flow[k]) for k in FEATURES})}
    row["id"] = store.insert("alerts", row)
    event = {**row, "reasons": verdict["reasons"], "flow": None}
    notify(event); publish(event)
    print(f"[{time.strftime('%H:%M:%S')}] {row['severity']:<8} {label:<10} risk={risk:>3} conf={row['confidence']:.2f} src={ip:<15} {row['country']:<12} -> {action}", flush=True)
    return 1

def handle_url(url, source):
    """Check one URL with the phishing model; phishing URLs raise an alert."""
    result = phishing.check(url)
    STATS["urls"] += 1
    store.insert("phishing", {"ts": time.time(), "url": url, "verdict": result["verdict"], "score": result["score"],
                              "reasons": json.dumps(result["reasons"]), "source": source})
    if result["verdict"] == "Phishing":
        STATS["Phishing"] += 1; STATS["malicious"] += 1
        risk = min(100, int(result["score"] * .8 + 20))
        row = {"ts": time.time(), "src_ip": source, "country": "Internal LAN", "attack": "Phishing", "mitre": " ".join(MITRE["Phishing"]),
               "severity": "High", "risk": risk, "confidence": result["score"] / 100, "anomaly": 0, "action": "URL blocked",
               "reasons": json.dumps([url] + result["reasons"]), "status": "open", "flow": None}
        row["id"] = store.insert("alerts", row)
        publish({**row, "reasons": [url] + result["reasons"]})
    return result

def release_expired_blocks():
    for row in store.find("blocked", {"active": 1}):
        if row["expires"] and row["expires"] < time.time():
            unblock_ip(row["ip"]); store.update("blocked", {"ip": row["ip"]}, {"active": 0}); audit("system", "auto_unblock", row["ip"])

def pipeline(live):
    """Background thread: take traffic once per second and push it through the AI engine."""
    source = LiveCapture() if live else Simulator()
    if live:
        source.start()
    while True:
        flows, urls = (source.drain(), []) if live else source.batch()
        threats = sum(handle_flow(f) for f in flows)
        for url, src in urls:
            handle_url(url, src)
        store.insert("traffic", {"ts": int(time.time()), "total": len(flows), "malicious": threats})
        release_expired_blocks()
        time.sleep(1)

# =====================================================================================
# 11. REST API  (Flask)
# =====================================================================================
app = Flask(__name__)
tokens = URLSafeTimedSerializer(SECRET_KEY)
ROLE_RANK = {"viewer": 1, "analyst": 2, "admin": 3}

def require(role="viewer"):
    """Decorator: the caller needs a valid token and at least this role."""
    def decorator(view):
        def wrapper(*args, **kwargs):
            token = request.headers.get("Authorization", "").replace("Bearer ", "") or request.args.get("token", "")
            try:
                user = tokens.loads(token, max_age=8 * 3600)
            except BadSignature:
                return jsonify(error="unauthorized"), 401
            if ROLE_RANK[user["role"]] < ROLE_RANK[role]:
                return jsonify(error=f"{role} role required"), 403
            request.user = user
            return view(*args, **kwargs)
        wrapper.__name__ = view.__name__
        return wrapper
    return decorator

# ---------- authentication ----------
@app.post("/api/login")
def login():
    body = request.json or {}
    users = store.find("users", {"username": body.get("username")})
    user = users[0] if users else None
    if user and user["locked_until"] > time.time():
        return jsonify(error="account locked after repeated failures - try again later"), 423
    if not user or not check_password_hash(user["pw"], body.get("password", "")):
        if user:                                   # brute-force protection for the console itself
            failed = user["failed"] + 1
            locked = time.time() + LOCKOUT_SECONDS if failed >= MAX_FAILED_LOGINS else 0
            store.update("users", {"username": user["username"]}, {"failed": 0 if locked else failed, "locked_until": locked})
        audit(body.get("username", "?"), "login_failed", request.remote_addr)
        return jsonify(error="invalid credentials"), 401
    store.update("users", {"username": user["username"]}, {"failed": 0})
    audit(user["username"], "login", request.remote_addr)
    return jsonify(token=tokens.dumps({"user": user["username"], "role": user["role"]}), user=user["username"], role=user["role"])

@app.get("/api/users")
@require("admin")
def list_users():
    return jsonify([{"username": u["username"], "role": u["role"]} for u in store.find("users")])

@app.post("/api/users")
@require("admin")
def add_user():
    body = request.json or {}
    if body.get("role") not in ROLE_RANK or len(body.get("password", "")) < 6 or not body.get("username"):
        return jsonify(error="username, role and a 6+ character password are required"), 400
    if store.count("users", {"username": body["username"]}):
        return jsonify(error="user already exists"), 409
    store.insert("users", {"username": body["username"], "pw": generate_password_hash(body["password"]), "role": body["role"], "failed": 0, "locked_until": 0})
    audit(request.user["user"], "add_user", f"{body['username']} ({body['role']})")
    return jsonify(ok=True)

# ---------- dashboard data ----------
def alert_json(row):
    row = dict(row)
    row["reasons"] = json.loads(row.get("reasons") or "[]")
    row["flow"] = json.loads(row["flow"]) if row.get("flow") else None
    return row

@app.get("/api/overview")
@require()
def overview():
    alerts = store.find("alerts", order=("id", True), limit=2000)
    recent = [a["risk"] for a in alerts if a["ts"] > time.time() - 120]
    by_source = collections.defaultdict(list)
    for a in alerts:
        by_source[a["src_ip"]].append(a)
    top = sorted(({"src_ip": ip, "country": rows[0]["country"], "n": len(rows), "risk": max(r["risk"] for r in rows)} for ip, rows in by_source.items()),
                 key=lambda r: -r["n"])[:6]
    series = list(reversed(store.find("traffic", order=("ts", True), limit=60)))
    return jsonify(total=STATS["total"], malicious=STATS["malicious"], dropped=STATS["dropped"], urls=STATS["urls"], phishing=STATS["Phishing"],
                   blocked=store.count("blocked", {"active": 1}), threat_level=int(sum(recent) / len(recent)) if recent else 0,
                   uptime=int(time.time() - STARTED), by_type={k: STATS[k] for k in ATTACK_TYPES},
                   severity=dict(Counter(a["severity"] for a in alerts)), top_sources=top,
                   countries=[{"country": c, "n": n} for c, n in Counter(a["country"] for a in alerts).most_common(6)],
                   series=[{"ts": r["ts"], "total": r["total"], "malicious": r["malicious"]} for r in series])

@app.get("/api/alerts")
@require()
def list_alerts():
    where = {k: request.args[k] for k in ("attack", "severity", "status") if request.args.get(k)}
    return jsonify([alert_json(a) for a in store.find("alerts", where, order=("id", True), limit=int(request.args.get("limit", 40)))])

@app.post("/api/alerts/<int:alert_id>/status")
@require("analyst")
def set_alert_status(alert_id):
    status = (request.json or {}).get("status")
    rows = store.find("alerts", {"id": alert_id})
    if status not in ("open", "resolved", "false_positive") or not rows:
        return jsonify(error="bad request"), 400
    alert = rows[0]
    store.update("alerts", {"id": alert_id}, {"status": status})
    if status == "false_positive":                 # feedback loop: release the IP, remember the flow as normal traffic
        unblock_ip(alert["src_ip"]); store.update("blocked", {"ip": alert["src_ip"]}, {"active": 0}); WHITELIST.add(alert["src_ip"])
        if alert["flow"]:
            store.insert("feedback", {"ts": time.time(), "flow": alert["flow"], "label": "Normal"})
    audit(request.user["user"], f"alert_{status}", f"#{alert_id} {alert['attack']} {alert['src_ip']}")
    return jsonify(ok=True)

@app.get("/api/baseline")
@require()
def baseline():
    """Normal-traffic statistics - the dashboard uses them to draw the behaviour radar of an alert."""
    return jsonify(features=FEATURES, mean=[float(x) for x in detector.baseline["mean"]], std=[float(x) for x in detector.baseline["std"]])

@app.get("/api/models")
@require()
def models_info():
    return jsonify(json.load(open("model/metrics.json")))

# ---------- firewall ----------
@app.get("/api/blocked")
@require()
def list_blocked():
    return jsonify(store.find("blocked", {"active": 1}, order=("ts", True)))

@app.post("/api/block")
@require("analyst")
def manual_block():
    ip = (request.json or {}).get("ip", "").strip()
    ok, message = block_ip(ip) if ip else (False, "ip required")
    if not ok:
        return jsonify(error=message), 400
    store.upsert("blocked", {"ip": ip}, {"ip": ip, "ts": time.time(), "reason": "Manual", "expires": None, "active": 1, "mode": "permanent"})
    audit(request.user["user"], "manual_block", ip)
    return jsonify(ok=True)

@app.post("/api/unblock")
@require("analyst")
def manual_unblock():
    ip = (request.json or {}).get("ip")
    unblock_ip(ip); store.update("blocked", {"ip": ip}, {"active": 0}); audit(request.user["user"], "unblock", ip)
    return jsonify(ok=True)

# ---------- phishing ----------
@app.post("/api/phishing/check")
@require()
def check_url():
    url = (request.json or {}).get("url", "").strip()
    return jsonify(handle_url(url, "manual-check")) if url else (jsonify(error="url required"), 400)

@app.get("/api/phishing/recent")
@require()
def recent_urls():
    return jsonify([{**r, "reasons": json.loads(r["reasons"])} for r in store.find("phishing", order=("id", True), limit=15)])

# ---------- attack lab ----------
@app.post("/api/simulate")
@require("analyst")
def simulate():
    """Inject synthetic attack traffic into the live pipeline (no real traffic is generated)."""
    kind = (request.json or {}).get("type")
    if kind == "Phishing":
        results = [{"url": u, "score": handle_url(u, "192.168.1.%d" % random.randint(2, 250))["score"]} for u in random.sample(Simulator.BAD_URLS, 3)]
        audit(request.user["user"], "simulate", kind)
        return jsonify(type=kind, results=results)
    if kind not in Simulator.ATTACKERS:
        return jsonify(error="unknown attack type"), 400
    sim = Simulator()
    ip = random.choice(Simulator.ATTACKERS[kind]).rsplit(".", 1)[0] + "." + str(random.randint(150, 250))
    for _ in range(3):
        handle_flow(sim.one_flow(kind, ip))
    found = store.find("alerts", {"src_ip": ip}, order=("id", True), limit=1)
    audit(request.user["user"], "simulate", f"{kind} from {ip}")
    a = found[0] if found else None
    return jsonify(type=kind, ip=ip, detected=bool(a), attack=a and a["attack"], severity=a and a["severity"], risk=a and a["risk"], action=a and a["action"])

# ---------- AI re-training, audit, notifications, live stream ----------
RETRAIN = {"running": False, "message": "idle"}

@app.post("/api/retrain")
@require("admin")
def retrain():
    if RETRAIN["running"]:
        return jsonify(error="already running"), 409
    def job():
        global detector
        RETRAIN.update(running=True, message="training on the dataset + analyst feedback ...")
        try:
            rows = store.find("feedback")
            extra = pd.DataFrame([json.loads(r["flow"]) for r in rows]) if rows else None
            train(extra)
            detector = Detector()
            RETRAIN["message"] = f"done - models reloaded ({len(rows)} analyst-corrected flows included)"
            audit("system", "retrain", RETRAIN["message"])
        except Exception as error:
            RETRAIN["message"] = f"failed: {error}"
        RETRAIN["running"] = False
    threading.Thread(target=job, daemon=True).start()
    return jsonify(ok=True)

@app.get("/api/retrain/status")
@require()
def retrain_status():
    return jsonify(RETRAIN)

@app.get("/api/audit")
@require("admin")
def audit_log():
    return jsonify(store.find("audit", order=("id", True), limit=60))

@app.get("/api/notifications")
@require()
def notifications():
    return jsonify(NOTIFICATIONS[:20])

@app.get("/api/stream")
@require()
def stream():
    """Server-sent events: every new alert is pushed to the browser instantly."""
    q = queue.Queue(maxsize=200); SUBSCRIBERS.append(q)
    def events():
        try:
            yield "retry: 3000\n\n"
            while True:
                try: yield f"data: {json.dumps(q.get(timeout=15))}\n\n"
                except queue.Empty: yield ": keepalive\n\n"
        finally:
            SUBSCRIBERS.remove(q)
    return Response(events(), mimetype="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

# ---------- reports ----------
@app.get("/api/report.csv")
@require()
def report_csv():
    out = io.StringIO(); writer = csv.writer(out)
    writer.writerow(["id", "time", "src_ip", "country", "attack", "mitre", "severity", "risk", "confidence", "action", "status"])
    for a in store.find("alerts", order=("id", True)):
        writer.writerow([a["id"], time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(a["ts"])), a["src_ip"], a["country"], a["attack"], a["mitre"],
                         a["severity"], a["risk"], a["confidence"], a["action"], a["status"]])
    return Response(out.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=alerts.csv"})

@app.get("/api/report.pdf")
@require()
def report_pdf():
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer
    styles, alerts = getSampleStyleSheet(), store.find("alerts", order=("id", True))

    def table(header, rows):
        t = Table([header] + rows, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3864")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                               ("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), .25, colors.grey)]))
        return t
    by_attack = collections.defaultdict(list)
    for a in alerts: by_attack[a["attack"]].append(a)
    top = Counter(a["src_ip"] for a in alerts).most_common(8)
    body = [Paragraph(PROJECT_NAME, styles["Title"]), Paragraph(f"Prepared by: {GROUP_MEMBER} | Security Incident Report - " + time.strftime("%d %b %Y, %H:%M:%S"), styles["Normal"]), Spacer(1, 10),
            Paragraph(f"Flows analysed: {STATS['total']} | Threats: {STATS['malicious']} | Active blocks: {store.count('blocked', {'active': 1})} | Phishing URLs: {STATS['Phishing']}", styles["Normal"]), Spacer(1, 10),
            Paragraph("Incidents by attack type (MITRE ATT&CK)", styles["Heading2"]),
            table(["Attack", "MITRE technique", "Count", "Average risk"], [[k, v[0]["mitre"], len(v), int(sum(x["risk"] for x in v) / len(v))] for k, v in by_attack.items()]), Spacer(1, 10),
            Paragraph("Top attacking sources", styles["Heading2"]), table(["Source IP", "Alerts"], [[ip, n] for ip, n in top]), Spacer(1, 10),
            Paragraph("Most recent alerts", styles["Heading2"]),
            table(["Time", "Source", "Attack", "Severity", "Risk", "Action"],
                  [[time.strftime("%H:%M:%S", time.localtime(a["ts"])), a["src_ip"], a["attack"], a["severity"], a["risk"], a["action"]] for a in alerts[:20]])]
    buffer = io.BytesIO(); SimpleDocTemplate(buffer, pagesize=A4, topMargin=36, bottomMargin=36).build(body)
    return Response(buffer.getvalue(), mimetype="application/pdf", headers={"Content-Disposition": "attachment; filename=incident_report.pdf"})

@app.get("/api/health")
def health():
    return jsonify(status="ok", project=PROJECT_NAME, group_member=GROUP_MEMBER, database=DB_TYPE, neural_network="TensorFlow" if USE_TENSORFLOW else "scikit-learn", uptime=int(time.time() - STARTED))

@app.get("/")
def home():
    if os.path.exists("index.html"):
        with open("index.html", "r", encoding="utf-8") as f:
            return Response(f.read(), mimetype="text/html")
    return Response(PAGE, mimetype="text/html")

# =====================================================================================
# 12. WEB DASHBOARD  -  ReactJS + HTML + CSS + JavaScript (served by the route above)
# =====================================================================================
PAGE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark"><head><meta charset="utf-8">
<title>AI-Powered Intelligent Cybersecurity Threat Detection and Intrusion Prevention System</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><text y='20' font-size='20'>🛡️</text></svg>">
<style>

:root{--bg:#070d1a;--bg2:#0b1426;--card:rgba(20,33,58,.72);--card2:#122038;--line:rgba(148,174,215,.14);--tx:#e8eef9;--mut:#8ea3c4;--ac:#38bdf8;--ac2:#818cf8;--red:#f87171;--amb:#fbbf24;--grn:#34d399;--vio:#c084fc;--org:#fb923c;--pink:#f472b6;--sh:0 8px 30px rgba(0,0,0,.35);--glow:0 0 0 1px rgba(56,189,248,.25),0 0 24px rgba(56,189,248,.12)}
[data-theme=light]{--bg:#eef2f9;--bg2:#e3e9f5;--card:rgba(255,255,255,.85);--card2:#f6f8fd;--line:rgba(30,50,90,.12);--tx:#13203a;--mut:#5a6d8f;--sh:0 6px 22px rgba(30,50,90,.10);--glow:0 0 0 1px rgba(2,132,199,.25)}
*{box-sizing:border-box}html,body{height:100%}body{margin:0;font-family:Inter,"Segoe UI",system-ui,Arial,sans-serif;font-size:14px;color:var(--tx);background:radial-gradient(1200px 600px at 85% -10%,rgba(99,102,241,.16),transparent 60%),radial-gradient(900px 500px at -10% 110%,rgba(56,189,248,.12),transparent 60%),var(--bg);overflow-x:hidden}
svg{display:block}button{font-family:inherit}
/* ---------- login ---------- */
#login{position:fixed;inset:0;display:grid;grid-template-columns:1.15fr 1fr;z-index:50;background:var(--bg)}
.l-hero{position:relative;padding:60px 64px;display:flex;flex-direction:column;justify-content:center;overflow:hidden;background:linear-gradient(135deg,#0b1a3a 0%,#0a1230 55%,#150f3a 100%)}
.l-hero:before{content:"";position:absolute;inset:0;background-image:linear-gradient(rgba(56,189,248,.07) 1px,transparent 1px),linear-gradient(90deg,rgba(56,189,248,.07) 1px,transparent 1px);background-size:44px 44px;mask-image:radial-gradient(circle at 40% 45%,#000 20%,transparent 75%);animation:drift 24s linear infinite}
@keyframes drift{to{background-position:44px 44px}}
.l-hero>*{position:relative;color:#e8eef9}.l-hero h1{font-size:38px;line-height:1.15;margin:18px 0 14px;font-weight:800;letter-spacing:-.5px}.l-hero h1 span{background:linear-gradient(90deg,#38bdf8,#a78bfa);-webkit-background-clip:text;background-clip:text;color:transparent}
.l-hero p{color:#9db1d3;max-width:520px;line-height:1.6}.feat{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:26px;max-width:560px}
.feat div{background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.09);border-radius:12px;padding:12px 14px;font-size:12.5px;color:#c6d3ea}.feat b{display:block;color:#fff;margin-bottom:2px;font-size:13px}
.l-form{display:flex;align-items:center;justify-content:center;padding:30px}.l-box{width:100%;max-width:370px}
.l-box h2{margin:0 0 4px;font-size:24px}.l-box .s{color:var(--mut);margin-bottom:22px}
label.f{display:block;font-size:12px;color:var(--mut);margin:12px 0 5px;font-weight:600}
.inp{width:100%;background:var(--card2);border:1px solid var(--line);color:var(--tx);padding:11px 13px;border-radius:10px;font-size:14px;outline:none;transition:.15s}.inp:focus{border-color:var(--ac);box-shadow:0 0 0 3px rgba(56,189,248,.18)}
.btn{background:linear-gradient(135deg,#38bdf8,#6366f1);color:#fff;border:0;border-radius:10px;padding:11px 18px;font-weight:700;cursor:pointer;font-size:13.5px;transition:.15s;box-shadow:0 6px 18px rgba(99,102,241,.35)}.btn:hover{transform:translateY(-1px);filter:brightness(1.08)}.btn:disabled{opacity:.5;cursor:not-allowed;transform:none}
.btn.ghost{background:transparent;color:var(--ac);border:1px solid var(--ac);box-shadow:none}.btn.sm{padding:6px 11px;font-size:12px;border-radius:8px}.btn.danger{background:transparent;color:var(--red);border:1px solid var(--red);box-shadow:none}
.roles{display:flex;gap:8px;margin-top:16px}.roles button{flex:1;background:var(--card2);border:1px solid var(--line);color:var(--mut);border-radius:9px;padding:8px;font-size:12px;cursor:pointer}.roles button:hover{color:var(--tx);border-color:var(--ac)}
#err{color:var(--red);font-size:13px;min-height:20px;margin-top:8px}
/* ---------- shell ---------- */
#app{display:none;min-height:100vh}#side{position:fixed;left:0;top:0;bottom:0;width:236px;background:linear-gradient(180deg,var(--bg2),var(--bg));border-right:1px solid var(--line);padding:18px 14px;display:flex;flex-direction:column;z-index:10}
.brand{display:flex;align-items:center;gap:11px;padding:4px 8px 18px}.brand .lg{width:38px;height:38px;border-radius:11px;background:linear-gradient(135deg,#38bdf8,#6366f1);display:grid;place-items:center;box-shadow:0 6px 18px rgba(99,102,241,.4)}
.brand b{font-size:15px;letter-spacing:.1px}.brand b i{font-style:normal;color:var(--ac)}.brand small{display:block;color:var(--mut);font-size:10.5px;margin-top:1px}
.nav{display:flex;flex-direction:column;gap:3px;margin-top:6px}.nav button{display:flex;align-items:center;gap:12px;background:transparent;border:0;color:var(--mut);padding:10px 12px;border-radius:10px;cursor:pointer;font-size:13.5px;font-weight:600;text-align:left;position:relative;transition:.15s}
.nav button svg{width:18px;height:18px;stroke:currentColor;fill:none;stroke-width:1.9;stroke-linecap:round;stroke-linejoin:round}.nav button:hover{color:var(--tx);background:rgba(148,174,215,.07)}
.nav button.on{color:#fff;background:linear-gradient(90deg,rgba(56,189,248,.22),rgba(99,102,241,.10));box-shadow:inset 3px 0 0 var(--ac)}[data-theme=light] .nav button.on{color:#0b3b66}
.nav .bd{margin-left:auto;background:var(--red);color:#fff;border-radius:10px;font-size:10.5px;padding:1px 7px;font-weight:800}.nav kbd{margin-left:auto;font-size:10px;color:var(--mut);opacity:.6;border:1px solid var(--line);border-radius:4px;padding:0 5px}
.side-foot{margin-top:auto;display:flex;flex-direction:column;gap:10px}.mini{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:11px 12px;font-size:12px;color:var(--mut)}.mini b{color:var(--tx)}
.mini .row{display:flex;justify-content:space-between;margin:3px 0}.ok{color:var(--grn)}.user{display:flex;align-items:center;gap:10px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:9px 11px}
.avatar{width:34px;height:34px;border-radius:50%;background:linear-gradient(135deg,#a78bfa,#38bdf8);display:grid;place-items:center;font-weight:800;color:#fff;font-size:14px;flex:none}
#main{margin-left:236px;min-height:100vh}.top{display:flex;align-items:center;gap:14px;padding:14px 26px;position:sticky;top:0;z-index:9;background:linear-gradient(180deg,var(--bg) 60%,transparent);backdrop-filter:blur(8px)}
.top h1{font-size:20px;margin:0;font-weight:800;letter-spacing:-.2px}.top .crumb{color:var(--mut);font-size:12px}.sp{flex:1}
.pill{display:inline-flex;align-items:center;gap:7px;padding:6px 12px;border-radius:20px;font-size:12px;font-weight:800;letter-spacing:.4px;border:1px solid var(--line)}
.dot{width:8px;height:8px;border-radius:50%;background:var(--grn);box-shadow:0 0 0 0 rgba(52,211,153,.7);animation:pu 1.8s infinite}@keyframes pu{70%{box-shadow:0 0 0 8px rgba(52,211,153,0)}100%{box-shadow:0 0 0 0 rgba(52,211,153,0)}}
.ib{width:36px;height:36px;border-radius:10px;border:1px solid var(--line);background:var(--card);display:grid;place-items:center;cursor:pointer;color:var(--mut);position:relative}.ib:hover{color:var(--tx);border-color:var(--ac)}
.ib svg{width:17px;height:17px;stroke:currentColor;fill:none;stroke-width:1.9;stroke-linecap:round;stroke-linejoin:round}.ib .n{position:absolute;top:-5px;right:-5px;background:var(--red);color:#fff;font-size:10px;border-radius:9px;padding:0 5px;font-weight:800}
.view{display:none;padding:4px 26px 40px;max-width:1560px;animation:fi .35s ease}.view.on{display:block}@keyframes fi{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
.grid{display:grid;gap:16px;margin-bottom:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:16px 18px;box-shadow:var(--sh);backdrop-filter:blur(10px);transition:border-color .2s,transform .2s;min-width:0}.card:hover{border-color:rgba(56,189,248,.28)}
.card h3{margin:0 0 12px;font-size:11px;letter-spacing:.9px;text-transform:uppercase;color:var(--mut);font-weight:700;display:flex;align-items:center;gap:8px}.card h3 .r{margin-left:auto;text-transform:none;letter-spacing:0;font-weight:500}
.sub{color:var(--mut);font-size:12px}.kpi{position:relative;overflow:hidden}.kpi .v{font-size:30px;font-weight:800;letter-spacing:-.5px;margin:2px 0}.kpi .d{font-size:11.5px;color:var(--mut)}.kpi .sp-l{position:absolute;right:0;bottom:0;left:0;height:46px;opacity:.9}
.kpi .ic{position:absolute;right:14px;top:14px;width:32px;height:32px;border-radius:9px;display:grid;place-items:center;opacity:.9}.kpi .ic svg{width:17px;height:17px;stroke:currentColor;fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.hero{display:grid;grid-template-columns:330px 1fr;gap:16px;margin-bottom:16px}.k4{display:grid;grid-template-columns:repeat(4,1fr);gap:16px}
.gauge{text-align:center}.gauge .gv{font-size:46px;font-weight:800;margin-top:-62px;letter-spacing:-1.5px}.gauge .gl{font-weight:800;letter-spacing:1px;font-size:13px;margin-top:2px}.gauge .gs{margin-top:10px;font-size:12px;color:var(--mut);line-height:1.6}
.g32{grid-template-columns:2fr 1fr}.g23{grid-template-columns:1fr 2fr}.g21{grid-template-columns:2fr 1fr}.g11{grid-template-columns:1fr 1fr}
.tag{display:inline-block;padding:2px 9px;border-radius:20px;font-size:11px;font-weight:800;white-space:nowrap}
.Critical{background:rgba(248,113,113,.16);color:#fca5a5;box-shadow:inset 0 0 0 1px rgba(248,113,113,.4)}.High{background:rgba(251,146,60,.15);color:#fdba74;box-shadow:inset 0 0 0 1px rgba(251,146,60,.4)}.Medium{background:rgba(251,191,36,.14);color:#fcd34d;box-shadow:inset 0 0 0 1px rgba(251,191,36,.38)}.None{background:rgba(52,211,153,.14);color:#6ee7b7}
[data-theme=light] .Critical{color:#b91c1c}[data-theme=light] .High{color:#c2410c}[data-theme=light] .Medium{color:#a16207}
.chip{display:inline-block;padding:2px 8px;border-radius:7px;font-size:10.5px;font-weight:700;font-family:Consolas,monospace;background:rgba(192,132,252,.14);color:var(--vio)}
table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:9px 8px;border-bottom:1px solid var(--line);font-size:12.5px;vertical-align:middle}th{color:var(--mut);font-size:10.5px;text-transform:uppercase;letter-spacing:.6px;font-weight:700}tr:last-child td{border-bottom:0}
.feed{max-height:318px;overflow:auto}.fe{display:flex;gap:10px;padding:9px 6px;border-bottom:1px solid var(--line);animation:slide .45s ease;font-size:12.5px}.fe:last-child{border-bottom:0}@keyframes slide{from{opacity:0;transform:translateX(-14px);background:rgba(56,189,248,.18)}}
.fe .ci{width:30px;height:30px;border-radius:9px;display:grid;place-items:center;font-size:14px;flex:none}.fe small{color:var(--mut);display:block}
.hm{display:grid;gap:3px}.hm .r{display:grid;grid-template-columns:96px repeat(24,1fr);gap:3px;align-items:center}.hm .l{font-size:11px;color:var(--mut)}.hm i{height:20px;border-radius:4px;background:rgba(148,174,215,.08);display:block}
.mt{display:grid;grid-template-columns:repeat(5,1fr);gap:8px}.mt div{border:1px solid var(--line);border-radius:11px;padding:10px 6px;text-align:center;font-size:10.5px;color:var(--mut);transition:.3s}.mt b{display:block;font-size:11.5px;color:var(--tx);font-family:Consolas,monospace;margin-bottom:2px}.mt div.hot{border-color:var(--red);background:rgba(248,113,113,.12);box-shadow:0 0 18px rgba(248,113,113,.25);color:var(--tx)}.mt em{display:block;font-style:normal;font-size:15px;font-weight:800;margin-top:3px;color:var(--tx)}
.bar{display:flex;align-items:center;gap:10px;margin:8px 0;font-size:12.5px}.bar .n{width:92px;color:var(--mut);flex:none}.bar .t{flex:1;height:9px;background:rgba(148,174,215,.1);border-radius:6px;overflow:hidden}.bar .t i{display:block;height:100%;border-radius:6px;transition:width .8s cubic-bezier(.2,.8,.2,1)}.bar b{width:46px;text-align:right}
.map{width:100%;display:block;border-radius:12px;background:radial-gradient(circle at 55% 40%,rgba(56,189,248,.07),transparent 70%)}
.toolbar{display:flex;gap:9px;align-items:center;flex-wrap:wrap;margin-bottom:14px}.seg{display:flex;gap:6px;flex-wrap:wrap}.seg button{background:var(--card2);border:1px solid var(--line);color:var(--mut);padding:6px 12px;border-radius:20px;cursor:pointer;font-size:12px;font-weight:700}.seg button.on{color:#fff;background:linear-gradient(135deg,#38bdf8,#6366f1);border-color:transparent}
select.inp{width:auto;padding:7px 10px;font-size:12.5px}
.al{display:grid;grid-template-columns:34px minmax(180px,1.6fr) minmax(120px,1fr) 90px 70px 100px auto;gap:12px;align-items:center;padding:11px 14px;border-radius:12px;background:var(--card2);border:1px solid var(--line);border-left:4px solid var(--mut);margin-bottom:8px;cursor:pointer;transition:.15s;font-size:12.5px}.al:hover{border-color:rgba(56,189,248,.4);transform:translateX(2px)}
.al.Critical{border-left-color:var(--red)}.al.High{border-left-color:var(--org)}.al.Medium{border-left-color:var(--amb)}.al .ti{font-weight:700;font-size:13px}.al .st{font-size:11px;color:var(--mut)}
.det{background:var(--card2);border:1px solid var(--line);border-radius:12px;margin:-2px 0 10px;padding:14px 18px;display:grid;grid-template-columns:1.3fr 1fr;gap:22px;animation:fi .25s}.dev{display:flex;align-items:center;gap:9px;margin:7px 0;font-size:12px}.dev .nm{width:130px;font-family:Consolas,monospace;color:var(--mut);font-size:11.5px}.dev .tr{flex:1;height:8px;background:rgba(148,174,215,.1);border-radius:5px;position:relative}.dev .tr i{position:absolute;top:0;height:100%;border-radius:5px}
.act{background:rgba(52,211,153,.08);border:1px solid rgba(52,211,153,.25);border-radius:10px;padding:10px 12px;font-size:12.5px;line-height:1.55}
.badge{padding:3px 9px;border-radius:7px;font-size:11px;font-weight:700;background:rgba(148,174,215,.12)}.b-bl{background:rgba(248,113,113,.15);color:#fca5a5}.b-rl{background:rgba(251,191,36,.14);color:#fcd34d}.b-ok{background:rgba(52,211,153,.14);color:#6ee7b7}
.ladder{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.lad{border-radius:14px;padding:16px;border:1px solid var(--line);background:var(--card2);position:relative;overflow:hidden}.lad:before{content:"";position:absolute;left:0;top:0;bottom:0;width:4px}.lad.a:before{background:var(--amb)}.lad.b:before{background:var(--org)}.lad.c:before{background:var(--red)}.lad .big{font-size:26px;font-weight:800}
.bl{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:12px}.blc{background:var(--card2);border:1px solid var(--line);border-radius:14px;padding:14px;position:relative}.blc .ip{font-family:Consolas,monospace;font-size:15px;font-weight:700}.blc .cd{font-family:Consolas,monospace;color:var(--amb);font-weight:700}
.ring{position:relative;display:grid;place-items:center}.ring span{position:absolute;font-weight:800;font-size:13px}
.verdict{display:flex;align-items:center;gap:18px;margin-top:14px}.verdict h2{margin:0;font-size:26px}.ind{margin-top:12px;display:grid;gap:7px}.ind div{background:var(--card2);border:1px solid var(--line);border-radius:9px;padding:8px 12px;font-size:12.5px;display:flex;gap:9px;align-items:center}
.pipe{display:flex;align-items:stretch;gap:0;flex-wrap:wrap}.pipe .s{flex:1;min-width:120px;background:var(--card2);border:1px solid var(--line);border-radius:12px;padding:11px;font-size:11.5px;color:var(--mut);position:relative;margin-right:22px}.pipe .s b{display:block;color:var(--tx);font-size:12.5px;margin-bottom:3px}.pipe .s:not(:last-child):after{content:"➜";position:absolute;right:-19px;top:50%;transform:translateY(-50%);color:var(--ac)}
.heat td{text-align:center;font-weight:800;border:3px solid transparent;border-radius:8px;background-clip:padding-box}.heat th{text-align:center}
#toasts{position:fixed;right:20px;top:20px;display:flex;flex-direction:column;gap:10px;z-index:99}.toast{background:var(--card2);border:1px solid var(--line);border-left:4px solid var(--red);padding:11px 15px;border-radius:12px;box-shadow:var(--sh);font-size:12.5px;max-width:340px;animation:slide .4s ease}.toast b{display:block;margin-bottom:2px}
.tip{position:absolute;pointer-events:none;background:#0b1426;color:#e8eef9;border:1px solid rgba(148,174,215,.3);border-radius:9px;padding:7px 10px;font-size:11.5px;opacity:0;transition:opacity .1s;z-index:5;white-space:nowrap}
.tl{display:grid;gap:0}.tl div{display:grid;grid-template-columns:78px 78px 150px 1fr;gap:10px;padding:8px 4px;border-bottom:1px solid var(--line);font-size:12px}.tl .t{color:var(--mut)}
@media(max-width:1180px){.hero,.g32,.g23,.g21,.g11,.det,.ladder{grid-template-columns:1fr}.k4{grid-template-columns:1fr 1fr}.al{grid-template-columns:34px 1fr 90px auto}.al .hide{display:none}}
@media(max-width:860px){#side{width:68px}#side .brand div,#side .nav span,#side .side-foot .mini,#side .user div,.nav kbd{display:none}#main{margin-left:68px}#login{grid-template-columns:1fr}.l-hero{display:none}}

/* ===== advanced features ===== */
body.compact .card{padding:11px 14px}body.compact .al{padding:7px 12px;margin-bottom:5px}body.compact th,body.compact td{padding:5px 7px}body.compact .view{padding-top:0}
.cmd-bg{position:fixed;inset:0;background:rgba(3,8,20,.62);backdrop-filter:blur(5px);z-index:80;display:none;align-items:flex-start;justify-content:center;padding-top:13vh}.cmd-bg.on{display:flex}
.cmd{width:min(640px,92vw);background:var(--card2);border:1px solid var(--line);border-radius:16px;box-shadow:0 30px 90px rgba(0,0,0,.55);overflow:hidden;animation:fi .2s}
.cmd>input{width:100%;border:0;background:transparent;padding:17px 20px;font-size:16px;color:var(--tx);outline:none;border-bottom:1px solid var(--line)}
.cmd ul{list-style:none;margin:0;padding:7px;max-height:360px;overflow:auto}.cmd li{padding:10px 13px;border-radius:10px;cursor:pointer;display:flex;gap:12px;align-items:center;font-size:13.5px}.cmd li.sel,.cmd li:hover{background:rgba(56,189,248,.14)}.cmd li small{margin-left:auto;color:var(--mut);font-family:Consolas,monospace}
.cmd .ft{padding:9px 16px;border-top:1px solid var(--line);color:var(--mut);font-size:11.5px;display:flex;gap:16px}
.dbg{position:fixed;inset:0;background:rgba(3,8,20,.5);z-index:60;display:none}.dbg.on{display:block}
.drawer{position:fixed;top:0;right:0;bottom:0;width:min(540px,100vw);transform:translateX(105%);transition:transform .32s cubic-bezier(.2,.8,.2,1);background:var(--bg2);border-left:1px solid var(--line);z-index:70;overflow:auto;padding:22px 24px 40px;box-shadow:-20px 0 60px rgba(0,0,0,.4)}.drawer.on{transform:none}
.drawer h2{margin:0;font-size:20px}.dg{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:16px 0}.dg>div{background:var(--card2);border:1px solid var(--line);border-radius:11px;padding:9px 12px;font-size:12.5px}.dg small{display:block;color:var(--mut);font-size:10.5px;text-transform:uppercase;letter-spacing:.5px;margin-bottom:2px}
.drawer h4{margin:20px 0 9px;font-size:11px;letter-spacing:.8px;text-transform:uppercase;color:var(--mut)}.ft2{width:100%;font-size:12px}.ft2 td{padding:5px 6px}.ft2 td:nth-child(2){font-family:Consolas,monospace;text-align:right}.ft2 td:nth-child(3){text-align:right;font-weight:700;width:70px}
.dd{position:fixed;top:62px;right:96px;width:370px;max-height:70vh;overflow:auto;background:var(--card2);border:1px solid var(--line);border-radius:14px;box-shadow:var(--sh);z-index:40;display:none}.dd.on{display:block;animation:fi .2s}
.ddh{display:flex;justify-content:space-between;align-items:center;padding:12px 14px;border-bottom:1px solid var(--line)}.ddi{display:flex;gap:11px;padding:11px 14px;border-bottom:1px solid var(--line);cursor:pointer;align-items:center;font-size:12.5px}.ddi:hover{background:rgba(56,189,248,.08)}
.banner{position:fixed;top:0;left:0;right:0;background:#7f1d1d;color:#fecaca;text-align:center;padding:7px;font-size:12.5px;z-index:95;display:none;font-weight:700}
.al.ck{grid-template-columns:22px 34px minmax(180px,1.6fr) minmax(120px,1fr) 90px 70px 100px auto}.chk{accent-color:var(--ac);width:16px;height:16px;cursor:pointer}
.bulk{display:flex;gap:10px;align-items:center;background:rgba(56,189,248,.1);border:1px solid rgba(56,189,248,.35);border-radius:12px;padding:9px 14px;margin-bottom:10px}
.labg{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px}.lab{background:var(--card2);border:1px solid var(--line);border-radius:14px;padding:14px;display:flex;flex-direction:column;gap:6px;transition:.2s}.lab:hover{border-color:var(--ac);transform:translateY(-2px)}.lab .e{font-size:24px}.lab b{font-size:14px}.lab p{margin:0 0 6px;color:var(--mut);font-size:12px;line-height:1.5;flex:1}
.term{background:#050a14;border:1px solid var(--line);border-radius:12px;font-family:Consolas,monospace;font-size:12px;padding:12px 14px;min-height:190px;max-height:380px;overflow:auto;line-height:1.75;color:#b6c4de}.term .ok{color:#34d399}.term .no{color:#f87171}.term .dm{color:#7a8db0}
.sw{display:flex;gap:9px}.sw i{width:26px;height:26px;border-radius:50%;cursor:pointer;border:2px solid transparent}.sw i.on{border-color:var(--tx)}
.set{display:grid;grid-template-columns:1fr auto;gap:12px;align-items:center;margin:13px 0;font-size:13.5px}.kb{display:grid;grid-template-columns:auto 1fr;gap:6px 14px;font-size:12.5px;color:var(--mut)}.kb b{font-family:Consolas,monospace;color:var(--tx);background:var(--card);border:1px solid var(--line);border-radius:6px;padding:1px 7px;text-align:center}
#wallx{position:fixed;right:22px;bottom:22px;z-index:50;display:none}
body.wall #side,body.wall .top .ib,body.wall .top .sub{display:none}body.wall #main{margin-left:0}body.wall #wallx{display:block}body.wall .view{max-width:none}body.wall .kpi .v{font-size:40px}body.wall .top h1{font-size:26px}
@media print{#side,.top,.drawer,#toasts{display:none!important}#main{margin:0}body{background:#fff;color:#000}}
</style></head>
<body>
<div id="root"></div>
<!-- ReactJS + Babel (JSX compiler) are loaded from a CDN: the browser needs internet access on first load -->
<script crossorigin src="https://unpkg.com/react@18.3.1/umd/react.production.min.js"></script>
<script crossorigin src="https://unpkg.com/react-dom@18.3.1/umd/react-dom.production.min.js"></script>
<script src="https://unpkg.com/@babel/standalone@7.26.4/babel.min.js"></script>
<script type="text/babel" data-presets="react">
const { useState, useEffect, useRef, useCallback, useContext, createContext } = React;

/* =====================================================================
   ReactJS dashboard - AI-Powered Intelligent Cybersecurity Threat
   Detection and Intrusion Prevention System
   ===================================================================== */

/* ---------- constants ---------- */
const COLORS = { DDoS: "#f87171", PortScan: "#fbbf24", BruteForce: "#fb923c", "Malware-C2": "#c084fc", Anomaly: "#38bdf8", Phishing: "#f472b6" };
const TYPES = Object.keys(COLORS);
const ICONS = { DDoS: "⚡", PortScan: "📡", BruteForce: "🔑", "Malware-C2": "🦠", Anomaly: "🧬", Phishing: "🎣" };
const FLAGS = { Russia: "🇷🇺", China: "🇨🇳", Germany: "🇩🇪", Brazil: "🇧🇷", Netherlands: "🇳🇱", "Internal LAN": "🏢", Unknown: "🌐" };
const RANK = { viewer: 1, analyst: 2, admin: 3 };
const ADVICE = {
  DDoS: "Rate-limit or block the source, enable SYN-cookie / upstream DDoS protection and notify the ISP.",
  PortScan: "Block the source and review which ports are exposed. Close unused services.",
  BruteForce: "Block the source, enforce MFA and account lockout, rotate any exposed credentials.",
  "Malware-C2": "Isolate the internal host, collect evidence (memory / disk) and scan for persistence.",
  Anomaly: "Unknown behaviour - investigate manually. If it is legitimate, mark it as a false positive so the model learns.",
  Phishing: "Block the URL / domain, warn the user, and reset credentials if the link was opened.",
};
const SHORT = { pkts_per_s: "pkts/s", bytes_per_s: "bytes/s", avg_pkt_size: "pkt size", pkt_size_std: "size σ", syn_ratio: "SYN", rst_ratio: "RST",
  unique_dst_ports: "ports", conn_per_min: "conn/min", dst_port: "dst port", duration: "duration", iat_std: "IAT σ", bytes_ratio: "out/in", auth_fail_rate: "auth fail" };
const TOKEN_KEY = "ids_token", USER_KEY = "ids_user";

/* ---------- helpers ---------- */
const clock = ts => new Date(ts * 1000).toLocaleTimeString();
const ago = ts => { const s = Math.max(0, Date.now() / 1000 - ts); return s < 60 ? Math.floor(s) + "s ago" : s < 3600 ? Math.floor(s / 60) + "m ago" : Math.floor(s / 3600) + "h ago"; };
const riskColor = r => (r >= 85 ? "#f87171" : r >= 60 ? "#fb923c" : r >= 40 ? "#fbbf24" : "#34d399");
const levelOf = l => (l >= 80 ? ["CRITICAL", "#f87171"] : l >= 60 ? ["HIGH", "#fb923c"] : l >= 35 ? ["ELEVATED", "#fbbf24"] : ["LOW", "#34d399"]);
const actionClass = a => (/lock/.test(a) ? "b-bl" : /Rate/.test(a) ? "b-rl" : "b-ok");

async function api(path, options = {}) {
  const res = await fetch("/api/" + path, {
    headers: { Authorization: "Bearer " + localStorage.getItem(TOKEN_KEY), "Content-Type": "application/json" }, ...options });
  if (res.status === 401 && path !== "login") { localStorage.removeItem(TOKEN_KEY); location.reload(); throw "unauthorized"; }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw data.error || "request failed";
  return data;
}

/** Custom hook: load a REST endpoint now and then every `ms` milliseconds (0 = once). */
function usePoll(path, ms = 2500) {
  const [data, setData] = useState(null);
  const load = useCallback(() => api(path).then(setData).catch(() => {}), [path]);
  useEffect(() => {
    load();
    if (!ms) return;
    const timer = setInterval(load, ms);
    return () => clearInterval(timer);
  }, [load, ms]);
  return [data, load];
}

const AppContext = createContext(null);
const useApp = () => useContext(AppContext);

/* =====================================================================
   Small chart components (plain SVG)
   ===================================================================== */
function Ring({ value, color, size = 40, stroke = 5 }) {
  const r = (size - stroke) / 2, C = 2 * Math.PI * r;
  return (
    <div className="ring" style={{ width: size, height: size }}>
      <svg width={size} height={size}>
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="rgba(148,174,215,.14)" strokeWidth={stroke} />
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke={color} strokeWidth={stroke} strokeLinecap="round"
                strokeDasharray={`${(C * value) / 100} ${C}`} transform={`rotate(-90 ${size / 2} ${size / 2})`} />
      </svg>
      <span style={{ fontSize: size > 50 ? 18 : 11 }}>{Math.round(value)}</span>
    </div>
  );
}

function Sparkline({ values, color }) {
  const id = "sp" + React.useId().replace(/:/g, "");
  const W = 260, H = 46;
  if (values.length < 2) return null;
  const max = Math.max(1, ...values);
  const points = values.map((v, i) => [(W * i) / (values.length - 1), H - 4 - ((H - 10) * v) / max]);
  const line = "M" + points.map(p => p.join(",")).join(" L");
  return (
    <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" width="100%" height={H}>
      <defs><linearGradient id={id} x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor={color} stopOpacity=".35" /><stop offset="1" stopColor={color} stopOpacity="0" /></linearGradient></defs>
      <path d={`${line} L${W},${H} L0,${H}Z`} fill={`url(#${id})`} />
      <path d={line} fill="none" stroke={color} strokeWidth="2" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

function Gauge({ value }) {
  const L = Math.PI * 80, [, color] = levelOf(value);
  return (
    <svg viewBox="0 0 200 118" width="100%" style={{ maxWidth: 290, margin: "0 auto" }}>
      <defs><linearGradient id="gaugeGradient" x1="0" x2="1"><stop offset="0" stopColor="#34d399" /><stop offset=".5" stopColor="#fbbf24" /><stop offset="1" stopColor="#f87171" /></linearGradient></defs>
      <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="rgba(148,174,215,.14)" strokeWidth="15" strokeLinecap="round" />
      <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="url(#gaugeGradient)" strokeWidth="15" strokeLinecap="round"
            strokeDasharray={L} strokeDashoffset={L * (1 - value / 100)} style={{ transition: "stroke-dashoffset 1s cubic-bezier(.2,.8,.2,1)" }} />
      <text x="100" y="94" textAnchor="middle" fontSize="40" fontWeight="800" fill={color}>{value}</text>
    </svg>
  );
}

function AreaChart({ data, height = 250 }) {
  const [hover, setHover] = useState(null);
  const id = "ac" + React.useId().replace(/:/g, "");
  const W = 700, pad = { l: 34, r: 8, t: 10, b: 26 }, n = data.length;
  if (n < 2) return <div className="sub">collecting data…</div>;
  const max = Math.max(6, ...data.map(d => d.total));
  const x = i => pad.l + ((W - pad.l - pad.r) * i) / (n - 1);
  const y = v => pad.t + (height - pad.t - pad.b) * (1 - v / max);
  const smooth = key => data.map((d, i) => {
    if (!i) return `M${x(0)},${y(d[key])}`;
    const mid = (x(i - 1) + x(i)) / 2;
    return `C${mid},${y(data[i - 1][key])} ${mid},${y(d[key])} ${x(i)},${y(d[key])}`;
  }).join(" ");
  const base = height - pad.b;
  const point = hover !== null ? data[hover] : null;
  return (
    <div style={{ position: "relative" }}>
      <svg viewBox={`0 0 ${W} ${height}`} width="100%">
        <defs>
          <linearGradient id={id + "a"} x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#38bdf8" stopOpacity=".4" /><stop offset="1" stopColor="#38bdf8" stopOpacity="0" /></linearGradient>
          <linearGradient id={id + "b"} x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#f87171" stopOpacity=".5" /><stop offset="1" stopColor="#f87171" stopOpacity="0" /></linearGradient>
        </defs>
        {[0, 1, 2, 3, 4].map(i => { const yy = pad.t + ((height - pad.t - pad.b) * i) / 4; return (
          <g key={i}><line x1={pad.l} x2={W - pad.r} y1={yy} y2={yy} stroke="rgba(148,174,215,.12)" />
            <text x={pad.l - 6} y={yy + 3} textAnchor="end" fontSize="10" fill="#8ea3c4">{Math.round(max * (1 - i / 4))}</text></g>); })}
        <path d={`${smooth("total")} L${x(n - 1)},${base} L${x(0)},${base}Z`} fill={`url(#${id}a)`} />
        <path d={smooth("total")} fill="none" stroke="#38bdf8" strokeWidth="2.2" />
        <path d={`${smooth("malicious")} L${x(n - 1)},${base} L${x(0)},${base}Z`} fill={`url(#${id}b)`} />
        <path d={smooth("malicious")} fill="none" stroke="#f87171" strokeWidth="2" />
        <g fontSize="10.5" fill="#8ea3c4"><circle cx={W - 150} cy={height - 8} r="4" fill="#38bdf8" /><text x={W - 142} y={height - 4}>total</text>
          <circle cx={W - 95} cy={height - 8} r="4" fill="#f87171" /><text x={W - 87} y={height - 4}>malicious</text></g>
        {point && <line x1={x(hover)} x2={x(hover)} y1={pad.t} y2={base} stroke="#8ea3c4" strokeDasharray="3 3" />}
        <rect x={pad.l} y={pad.t} width={W - pad.l - pad.r} height={height - pad.t - pad.b} fill="transparent"
              onMouseMove={e => { const box = e.currentTarget.getBoundingClientRect(); setHover(Math.max(0, Math.min(n - 1, Math.round(((e.clientX - box.left) / box.width) * (n - 1))))); }}
              onMouseLeave={() => setHover(null)} />
      </svg>
      {point && <div className="tip" style={{ opacity: 1, left: `${(x(hover) / W) * 100}%`, top: 8, transform: "translateX(-50%)" }}>
        <b>{clock(point.ts)}</b><br /><span style={{ color: "#38bdf8" }}>● total {point.total}</span> &nbsp;<span style={{ color: "#f87171" }}>● malicious {point.malicious}</span></div>}
    </div>
  );
}

function Donut({ counts }) {
  const total = TYPES.reduce((sum, k) => sum + (counts[k] || 0), 0), R = 64, C = 2 * Math.PI * R;
  let offset = 0;
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 18, flexWrap: "wrap", justifyContent: "center" }}>
      <svg viewBox="0 0 180 180" width="170">
        <circle r={R} cx="90" cy="90" fill="none" stroke="rgba(148,174,215,.1)" strokeWidth="20" />
        {TYPES.filter(k => counts[k]).map(k => {
          const length = (counts[k] / total) * C;
          const slice = <circle key={k} r={R} cx="90" cy="90" fill="none" stroke={COLORS[k]} strokeWidth="20" strokeDasharray={`${Math.max(length - 2, 0)} ${C}`} strokeDashoffset={-offset} transform="rotate(-90 90 90)" />;
          offset += length;
          return slice;
        })}
        <text x="90" y="92" textAnchor="middle" fontSize="30" fontWeight="800" fill="currentColor">{total}</text>
        <text x="90" y="110" textAnchor="middle" fontSize="10" fill="#8ea3c4">THREATS</text>
      </svg>
      <div style={{ fontSize: 12.5 }}>
        {TYPES.map(k => (<div key={k} style={{ margin: "5px 0", display: "flex", gap: 8, alignItems: "center" }}>
          <i style={{ width: 10, height: 10, borderRadius: 3, background: COLORS[k] }} /><span style={{ color: "var(--mut)", width: 84 }}>{k}</span><b>{counts[k] || 0}</b></div>))}
      </div>
    </div>
  );
}

function Bars({ items, color, max, format = v => v }) {
  const top = max || Math.max(1, ...items.map(i => i[1]));
  if (!items.length) return <div className="sub">no data yet</div>;
  return items.map(([name, value]) => (
    <div className="bar" key={name}><span className="n">{name}</span>
      <div className="t"><i style={{ width: Math.max(2, (value / top) * 100) + "%", background: typeof color === "function" ? color(name) : color }} /></div>
      <b>{format(value)}</b></div>));
}

/** Radar: how far each flow feature is from normal traffic (z-score, -4 .. +4 standard deviations). */
function Radar({ z, names }) {
  const S = 330, c = S / 2, R = 102, n = names.length, clamp = v => Math.max(-4, Math.min(4, v));
  const at = (i, radius) => { const a = -Math.PI / 2 + (2 * Math.PI * i) / n; return [c + radius * Math.cos(a), c + radius * Math.sin(a)]; };
  const points = z.map((v, i) => at(i, ((clamp(v) + 4) / 8) * R));
  return (
    <svg viewBox={`0 0 ${S} ${S}`} width="100%" style={{ maxWidth: 360, margin: "0 auto" }}>
      {[-4, -2, 0, 2, 4].map(k => <circle key={k} cx={c} cy={c} r={((k + 4) / 8) * R} fill="none" stroke={k === 0 ? "#34d399" : "rgba(148,174,215,.2)"} strokeDasharray={k === 0 ? "5 4" : ""} />)}
      {names.map((name, i) => { const [x, y] = at(i, R), [lx, ly] = at(i, R + 17); return (
        <g key={name}><line x1={c} y1={c} x2={x} y2={y} stroke="rgba(148,174,215,.18)" />
          <text x={lx} y={ly + 3} fontSize="9.5" fill="#8ea3c4" textAnchor={lx < c - 8 ? "end" : lx > c + 8 ? "start" : "middle"}>{SHORT[name] || name}</text></g>); })}
      <polygon points={points.map(p => p.join(",")).join(" ")} fill="rgba(248,113,113,.22)" stroke="#f87171" strokeWidth="2" />
      {points.map((p, i) => <circle key={i} cx={p[0]} cy={p[1]} r={Math.abs(z[i]) > 3 ? 4.2 : 2.8} fill={Math.abs(z[i]) > 3 ? "#fbbf24" : "#f87171"} />)}
    </svg>
  );
}

/* ---------- dot-matrix world map (canvas) ---------- */
const LAND = [
  [[-168,66],[-160,70],[-140,70],[-120,72],[-95,72],[-80,70],[-62,60],[-55,50],[-67,45],[-76,38],[-81,30],[-80,25],[-97,26],[-97,18],[-88,16],[-84,10],[-78,8],[-82,8],[-92,15],[-105,20],[-117,32],[-124,40],[-125,49],[-135,58],[-148,61],[-165,60]],
  [[-73,78],[-60,82],[-30,83],[-20,75],[-22,70],[-40,62],[-50,64],[-58,75]],
  [[-80,10],[-72,12],[-62,10],[-52,5],[-35,-5],[-39,-14],[-48,-26],[-58,-38],[-65,-42],[-68,-52],[-73,-52],[-74,-40],[-71,-20],[-76,-14],[-81,-5]],
  [[-10,36],[-9,43],[-2,48],[2,51],[8,54],[10,58],[5,62],[15,69],[28,71],[40,67],[40,56],[30,46],[28,41],[23,36],[12,38],[8,44],[3,43],[-5,36]],
  [[-10,52],[-5,59],[2,58],[2,51],[-5,50]],
  [[-17,21],[-10,30],[-5,36],[10,37],[20,32],[32,31],[35,27],[43,12],[51,12],[40,-3],[40,-15],[35,-25],[27,-34],[18,-34],[12,-18],[9,-1],[8,5],[-8,4],[-17,14]],
  [[26,41],[36,37],[35,30],[43,13],[52,16],[59,22],[57,26],[66,25],[73,20],[77,8],[80,13],[88,22],[92,22],[98,15],[101,3],[104,1],[109,12],[106,20],[121,24],[122,31],[120,38],[127,37],[129,42],[140,48],[142,52],[156,57],[162,60],[180,65],[180,70],[140,73],[110,77],[80,73],[60,69],[50,68],[40,66],[40,56],[28,45]],
  [[130,31],[135,35],[140,41],[142,45],[144,43],[140,36],[135,33]],
  [[113,-22],[122,-18],[130,-12],[137,-12],[142,-11],[146,-19],[153,-26],[150,-37],[141,-38],[131,-31],[115,-34]],
  [[95,5],[105,-6],[115,-8],[120,-5],[105,2]],
];
const insidePolygon = (x, y, poly) => {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
};
const LAND_DOTS = [];
for (let lon = -178; lon <= 178; lon += 3.2) for (let lat = 80; lat >= -56; lat -= 3.2) if (LAND.some(poly => insidePolygon(lon, lat, poly))) LAND_DOTS.push([lon, lat]);
const COUNTRY_POS = { Russia: [61.5, 105.3], China: [35.9, 104.2], Germany: [51.2, 10.4], Brazil: [-14.2, -51.9], Netherlands: [52.1, 5.3], "Internal LAN": [17.4, 78.5] };

function WorldMap({ counts, height = 320 }) {
  const canvas = useRef(null), latest = useRef(counts);
  latest.current = counts;
  useEffect(() => {
    let frame;
    const draw = t => {
      const cv = canvas.current;
      if (cv && cv.clientWidth) {
        const dpr = Math.min(2, window.devicePixelRatio || 1), w = cv.clientWidth;
        if (cv.width !== Math.round(w * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(height * dpr); }
        const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, height);
        const light = document.documentElement.dataset.theme === "light";
        const project = (lat, lon) => [((lon + 180) / 360) * w, ((90 - lat - 10) / 146) * height];
        g.fillStyle = light ? "rgba(60,90,140,.28)" : "rgba(120,160,220,.30)";
        LAND_DOTS.forEach(([lon, lat]) => { const [px, py] = project(lat, lon); g.beginPath(); g.arc(px, py, Math.max(1.2, w / 330), 0, 7); g.fill(); });
        const home = project(...COUNTRY_POS["Internal LAN"]);
        Object.keys(latest.current).filter(c => COUNTRY_POS[c] && c !== "Internal LAN").forEach((country, i) => {
          const [px, py] = project(...COUNTRY_POS[country]), mx = (px + home[0]) / 2, my = Math.min(py, home[1]) - Math.abs(px - home[0]) * 0.28 - 20;
          g.strokeStyle = "rgba(248,113,113,.38)"; g.lineWidth = 1.4; g.beginPath(); g.moveTo(px, py); g.quadraticCurveTo(mx, my, home[0], home[1]); g.stroke();
          for (let k = 0; k < 2; k++) {                       // packets travelling along the arc
            const u = (t / 1700 + i * 0.31 + k * 0.5) % 1;
            g.fillStyle = "#fecaca"; g.beginPath();
            g.arc((1 - u) * (1 - u) * px + 2 * (1 - u) * u * mx + u * u * home[0], (1 - u) * (1 - u) * py + 2 * (1 - u) * u * my + u * u * home[1], 2.4, 0, 7); g.fill();
          }
          const pulse = (t / 900 + i * 0.2) % 1;
          g.fillStyle = "rgba(248,113,113,.9)"; g.beginPath(); g.arc(px, py, 4.2, 0, 7); g.fill();
          g.strokeStyle = `rgba(248,113,113,${0.6 * (1 - pulse)})`; g.beginPath(); g.arc(px, py, (6 + Math.min(latest.current[country], 40) * 0.25) * (0.4 + pulse), 0, 7); g.stroke();
          g.fillStyle = light ? "#13203a" : "#e8eef9"; g.font = "600 11px Segoe UI, sans-serif"; g.fillText(`${country} · ${latest.current[country]}`, px + 9, py + 4);
        });
        const pulse = (t / 1200) % 1;
        g.fillStyle = "#38bdf8"; g.beginPath(); g.arc(home[0], home[1], 5, 0, 7); g.fill();
        g.strokeStyle = `rgba(56,189,248,${0.7 * (1 - pulse)})`; g.lineWidth = 2; g.beginPath(); g.arc(home[0], home[1], 6 + pulse * 18, 0, 7); g.stroke();
        g.fillStyle = light ? "#0b3b66" : "#7dd3fc"; g.font = "700 11px Segoe UI, sans-serif"; g.fillText("Protected network", home[0] + 10, home[1] + 16);
      }
      frame = requestAnimationFrame(draw);
    };
    frame = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(frame);
  }, [height]);
  return <canvas ref={canvas} className="map" style={{ height }} />;
}

/* ---------- tiny UI pieces ---------- */
const Card = ({ title, right, children, style }) => (
  <div className="card" style={style}>{title && <h3>{title}{right && <span className="r">{right}</span>}</h3>}{children}</div>);
const Tag = ({ severity }) => <span className={"tag " + severity}>{severity}</span>;

/* =====================================================================
   Pages
   ===================================================================== */
function Overview({ feed }) {
  const [o] = usePoll("overview"), [alerts] = usePoll("alerts?limit=250");
  const [trend, setTrend] = useState({ thr: [], blk: [], ph: [] });
  const [paused, setPaused] = useState(false), [frozen, setFrozen] = useState([]);
  useEffect(() => { if (o) setTrend(t => ({ thr: [...t.thr.slice(-59), o.threat_level], blk: [...t.blk.slice(-39), o.blocked], ph: [...t.ph.slice(-39), o.phishing] })); }, [o]);
  if (!o) return <div className="sub">Loading…</div>;
  const [levelName, levelColor] = levelOf(o.threat_level);
  const uptime = o.uptime >= 3600 ? `${Math.floor(o.uptime / 3600)}h ${Math.floor((o.uptime % 3600) / 60)}m` : o.uptime >= 60 ? `${Math.floor(o.uptime / 60)}m ${o.uptime % 60}s` : o.uptime + "s";
  const recentAlerts = (alerts || []).filter(a => Date.now() / 1000 - a.ts < 60).length;
  const kpis = [
    ["Flows analysed", o.total, `${o.urls} URLs scanned · ${o.dropped} packets dropped`, "#38bdf8", o.series.map(s => s.total)],
    ["Threats detected", o.malicious, o.total ? (o.malicious / o.total * 100).toFixed(1) + "% of all flows" : "", "#fbbf24", o.series.map(s => s.malicious)],
    ["IPs blocked", o.blocked, `${recentAlerts} alerts in the last minute`, "#f87171", trend.blk],
    ["Phishing URLs", o.phishing, "URL scanner active", "#f472b6", trend.ph],
  ];
  const shown = paused ? frozen : feed;
  return (
    <>
      <div className="hero">
        <Card title="Threat level" right="avg risk · last 2 min" style={{ textAlign: "center" }}>
          <Gauge value={o.threat_level} />
          <div className="gl" style={{ color: levelColor }}>{levelName}</div>
          <div className="gs">{o.blocked} active blocks · {o.malicious} threats detected<br />{o.threat_level >= 60 ? "⚠ Elevated attack activity - review alerts" : "✔ Posture within normal range"}</div>
          <div style={{ marginTop: 12 }}><Sparkline values={trend.thr} color={levelColor} /></div>
          <div className="sub" style={{ fontSize: 10.5 }}>threat level history (this session) · uptime {uptime}</div>
        </Card>
        <div className="k4">
          {kpis.map(([title, value, note, color, values]) => (
            <div className="card kpi" key={title}><h3>{title}</h3><div className="v" style={{ color }}>{value}</div><div className="d">{note}</div>
              <div className="sp-l"><Sparkline values={values} color={color} /></div></div>))}
        </div>
      </div>
      <div className="grid g32">
        <Card title="Network traffic - flows per second" right="last 60 s"><AreaChart data={o.series} /></Card>
        <Card title="Attack distribution"><Donut counts={o.by_type} /></Card>
      </div>
      <div className="grid g21">
        <Card title="Attack timeline" right="last 12 min · 30 s buckets"><Timeline alerts={alerts || []} /></Card>
        <Card title="MITRE ATT&CK observed">
          <div className="mt">{[["T1498", "DDoS", "Impact"], ["T1046", "PortScan", "Discovery"], ["T1110", "BruteForce", "Cred. access"], ["T1071", "Malware-C2", "C&C"], ["T1566", "Phishing", "Initial access"]].map(([id, type, tactic]) => (
            <div key={id} className={o.by_type[type] ? "hot" : ""}><b>{id}</b>{tactic}<em>{o.by_type[type] || 0}</em></div>))}</div>
          <h3 style={{ marginTop: 18 }}>Severity</h3>
          <Bars items={["Critical", "High", "Medium"].map(s => [s, o.severity[s] || 0])} color={n => ({ Critical: "#f87171", High: "#fb923c", Medium: "#fbbf24" })[n]} />
        </Card>
      </div>
      <div className="grid g21">
        <Card title="Attack origins" right={`${o.countries.filter(c => c.country !== "Internal LAN").length} source countries`}>
          <WorldMap counts={Object.fromEntries((alerts || []).reduce((m, a) => m.set(a.country, (m.get(a.country) || 0) + 1), new Map()))} />
        </Card>
        <Card title="Live threat feed" right={<button className="btn ghost sm" onClick={() => { setFrozen(feed); setPaused(!paused); }}>{paused ? "▶ Resume" : "⏸ Pause"}</button>}>
          <div className="feed">{shown.length ? shown.map((e, i) => <FeedItem key={e.id + "-" + i} event={e} />) : <div className="sub" style={{ padding: 14 }}>Waiting for events…</div>}</div>
        </Card>
      </div>
      <div className="grid g11">
        <Card title="Top attacking sources"><table><thead><tr><th>Source</th><th>Country</th><th>Alerts</th><th>Max risk</th></tr></thead><tbody>
          {o.top_sources.map(r => <tr key={r.src_ip}><td><b style={{ fontFamily: "Consolas, monospace" }}>{r.src_ip}</b></td><td>{FLAGS[r.country] || "🌐"} {r.country}</td><td>{r.n}</td><td><Ring value={r.risk} color={riskColor(r.risk)} size={30} stroke={4} /></td></tr>)}</tbody></table></Card>
        <Card title="Top countries"><Bars items={o.countries.map(c => [(FLAGS[c.country] || "🌐") + " " + c.country, c.n])} color="linear-gradient(90deg,#38bdf8,#6366f1)" /></Card>
      </div>
    </>
  );
}

function FeedItem({ event: e }) {
  const { openAlert } = useApp();
  return (
    <div className="fe" style={{ cursor: "pointer" }} onClick={() => e.id && openAlert(e.id)}>
      <div className="ci" style={{ background: COLORS[e.attack] + "22" }}>{ICONS[e.attack] || "⚠"}</div>
      <div style={{ flex: 1, minWidth: 0 }}><b style={{ color: COLORS[e.attack] }}>{e.attack}</b> <Tag severity={e.severity} />
        <small>{e.src_ip} · {FLAGS[e.country] || "🌐"} {e.country} · risk {e.risk} · {e.action}</small></div>
      <small>{clock(e.ts)}</small>
    </div>
  );
}

function Timeline({ alerts }) {
  const now = Date.now() / 1000, BUCKETS = 24, grid = {};
  TYPES.forEach(t => (grid[t] = Array(BUCKETS).fill(0)));
  alerts.forEach(a => { const i = BUCKETS - 1 - Math.floor((now - a.ts) / 30); if (i >= 0 && i < BUCKETS && grid[a.attack]) grid[a.attack][i]++; });
  const max = Math.max(1, ...TYPES.flatMap(t => grid[t]));
  return (
    <div className="hm">
      {TYPES.map(t => (<div className="r" key={t}><span className="l">{ICONS[t]} {t}</span>
        {grid[t].map((v, i) => <i key={i} title={v + " alerts"} style={v ? { background: COLORS[t], opacity: 0.25 + (0.75 * v) / max } : {}} />)}</div>))}
      <div className="r"><span /><span className="sub" style={{ gridColumn: "2 / 8" }}>−12 min</span><span className="sub" style={{ gridColumn: "20 / 26", textAlign: "right" }}>now</span></div>
    </div>
  );
}

function Alerts() {
  const { can, notify, openAlert } = useApp();
  const [filters, setFilters] = useState({ attack: "", severity: "", status: "", q: "" });
  const [grouped, setGrouped] = useState(false);
  const query = ["attack", "severity", "status"].filter(k => filters[k]).map(k => `${k}=${encodeURIComponent(filters[k])}`).join("&");
  const [data, reload] = usePoll("alerts?limit=250" + (query ? "&" + query : ""));
  const set = (k, v) => setFilters(f => ({ ...f, [k]: v }));
  const q = filters.q.trim().toLowerCase();
  const rows = (data || []).filter(a => !q || (a.src_ip + " " + a.country + " " + a.attack).toLowerCase().includes(q));

  const changeStatus = async (id, status) => { await api(`alerts/${id}/status`, { method: "POST", body: JSON.stringify({ status }) });
    notify(status === "resolved" ? "Alert resolved" : "Marked as false positive", status === "resolved" ? "Closed" : "IP released, whitelisted and saved for retraining", "#34d399"); reload(); };
  const exportCsv = () => {
    const lines = [["id", "time", "src_ip", "country", "attack", "mitre", "severity", "risk", "confidence", "action", "status"],
      ...rows.map(r => [r.id, new Date(r.ts * 1000).toISOString(), r.src_ip, r.country, r.attack, r.mitre, r.severity, r.risk, r.confidence, r.action, r.status])];
    const blob = new Blob([lines.map(l => l.map(v => '"' + String(v ?? "").replace(/"/g, '""') + '"').join(",")).join("\n")], { type: "text/csv" });
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "alerts_view.csv"; a.click();
  };
  const groups = Object.entries(rows.reduce((m, a) => ((m[a.src_ip] = m[a.src_ip] || []).push(a), m), {}))
    .map(([ip, list]) => ({ ip, list, risk: Math.max(...list.map(a => a.risk)) })).sort((a, b) => b.risk - a.risk);

  return (
    <Card>
      <div className="toolbar">
        <div className="seg">{["", ...TYPES].map(t => <button key={t || "all"} className={filters.attack === t ? "on" : ""} onClick={() => set("attack", t)}>{t || "All"}</button>)}</div>
        <div style={{ flex: 1 }} />
        <input className="inp" style={{ width: 220 }} placeholder="Search IP or country…" value={filters.q} onChange={e => set("q", e.target.value)} />
        <select className="inp" value={filters.severity} onChange={e => set("severity", e.target.value)}><option value="">All severities</option><option>Critical</option><option>High</option><option>Medium</option></select>
        <select className="inp" value={filters.status} onChange={e => set("status", e.target.value)}><option value="">All status</option><option>open</option><option>resolved</option><option>false_positive</option></select>
      </div>
      <div className="toolbar">
        <span className="sub">{grouped ? `${groups.length} sources behind ${rows.length} alerts` : `${rows.length} alerts`} · click one to investigate</span><div style={{ flex: 1 }} />
        <div className="seg"><button className={grouped ? "" : "on"} onClick={() => setGrouped(false)}>List</button><button className={grouped ? "on" : ""} onClick={() => setGrouped(true)}>Grouped by source</button></div>
        <button className="btn ghost sm" onClick={exportCsv}>⬇ Export view</button>
      </div>
      {!grouped && rows.slice(0, 120).map(a => (
        <div key={a.id} className={"al " + a.severity} onClick={() => openAlert(a.id)}>
          <div className="ci" style={{ background: COLORS[a.attack] + "22", width: 34, height: 34, borderRadius: 9, display: "grid", placeItems: "center" }}>{ICONS[a.attack] || "⚠"}</div>
          <div><div className="ti" style={{ color: COLORS[a.attack] }}>{a.attack} <Tag severity={a.severity} /></div><div className="st">{a.src_ip} · {FLAGS[a.country] || "🌐"} {a.country}</div></div>
          <div className="hide"><span className="chip">{a.mitre || "no mapping"}</span></div>
          <div className="hide"><Ring value={a.risk} color={riskColor(a.risk)} size={38} /></div>
          <div className="hide st">{Math.round(a.confidence * 100)}% conf.</div>
          <div><span className={"badge " + actionClass(a.action)}>{a.action}</span><div className="st" style={{ marginTop: 3 }}>{ago(a.ts)}{a.status !== "open" ? " · " + a.status : ""}</div></div>
          <div style={{ display: "flex", gap: 6 }} onClick={e => e.stopPropagation()}>
            {can("analyst") && a.status === "open" && <><button className="btn ghost sm" onClick={() => changeStatus(a.id, "resolved")}>Resolve</button>
              <button className="btn danger sm" onClick={() => changeStatus(a.id, "false_positive")}>False +</button></>}</div>
        </div>))}
      {grouped && groups.map(g => (
        <div key={g.ip} className={"al " + (g.risk >= 85 ? "Critical" : g.risk >= 60 ? "High" : "Medium")} onClick={() => openAlert(g.list[0].id)}>
          <div className="ci" style={{ width: 34, height: 34, display: "grid", placeItems: "center" }}>{FLAGS[g.list[0].country] || "🌐"}</div>
          <div><div className="ti" style={{ fontFamily: "Consolas, monospace" }}>{g.ip}</div><div className="st">{g.list[0].country} · {g.list.length} alert(s)</div></div>
          <div className="hide">{[...new Set(g.list.map(a => a.attack))].map(t => <span key={t} className="tag" style={{ background: COLORS[t] + "22", color: COLORS[t], margin: 1 }}>{t}</span>)}</div>
          <div className="hide"><Ring value={g.risk} color={riskColor(g.risk)} size={38} /></div><div className="hide st">max risk</div><div className="st">{ago(g.list[0].ts)}</div><div />
        </div>))}
      {!rows.length && <div className="sub" style={{ padding: 22, textAlign: "center" }}>No alerts match the current filters.</div>}
    </Card>
  );
}

/** Slide-in investigation panel for one alert. */
function AlertDrawer({ alertId, onClose }) {
  const { can, notify } = useApp();
  const [info, setInfo] = useState(null);
  const load = useCallback(() => Promise.all([api("alerts?limit=250"), api("blocked"), api("baseline")]).then(([alerts, blocked, baseline]) => {
    const alert = alerts.find(a => a.id === alertId);
    setInfo({ alert, history: alerts.filter(a => alert && a.src_ip === alert.src_ip), isBlocked: !!alert && blocked.some(b => b.ip === alert.src_ip), baseline });
  }).catch(() => {}), [alertId]);
  useEffect(() => { setInfo(null); if (alertId) load(); }, [alertId, load]);
  if (!alertId) return null;
  const a = info && info.alert;
  const z = a && a.flow ? info.baseline.features.map((f, i) => (Math.log1p(a.flow[f]) - info.baseline.mean[i]) / info.baseline.std[i]) : null;
  const act = async (path, body, message) => { await api(path, { method: "POST", body: JSON.stringify(body) }); notify(message, a.src_ip, "#34d399"); load(); };
  return (
    <>
      <div className="dbg on" onClick={onClose} />
      <aside className="drawer on">
        {!a ? <div className="sub">Loading…</div> : <>
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <div style={{ background: COLORS[a.attack] + "22", width: 46, height: 46, borderRadius: 13, display: "grid", placeItems: "center", fontSize: 22 }}>{ICONS[a.attack] || "⚠"}</div>
            <div style={{ flex: 1 }}><h2 style={{ color: COLORS[a.attack] }}>{a.attack}</h2><Tag severity={a.severity} /> <span className="chip">{a.mitre || "no ATT&CK mapping"}</span></div>
            <button className="btn ghost sm" onClick={onClose}>✕</button>
          </div>
          <div className="dg">
            <div><small>Risk score</small><Ring value={a.risk} color={riskColor(a.risk)} size={52} stroke={6} /></div>
            <div><small>Model confidence</small><b style={{ fontSize: 20 }}>{Math.round(a.confidence * 100)}%</b></div>
            <div><small>Source IP</small><b style={{ fontFamily: "Consolas, monospace" }}>{a.src_ip}</b></div>
            <div><small>Country</small>{FLAGS[a.country] || "🌐"} {a.country}</div>
            <div><small>Detected</small>{clock(a.ts)} <span className="sub">({ago(a.ts)})</span></div>
            <div><small>Response / status</small><span className={"badge " + actionClass(a.action)}>{a.action}</span> <span className="sub">{a.status}</span></div>
          </div>
          {z ? <><h4>Behaviour vs normal traffic</h4><Radar z={z} names={info.baseline.features} />
            <div className="sub" style={{ textAlign: "center" }}>centre = −4σ · green ring = normal · outer = +4σ · yellow points are beyond ±3σ</div></>
             : <><h4>Behaviour</h4><div className="sub">No flow features stored for this alert (phishing URL detections have none).</div></>}
          {a.reasons.length > 0 && <><h4>Why the AI flagged it</h4>{a.reasons.map(r => <div key={r} className="ind" style={{ margin: "0 0 6px" }}><div>{r}</div></div>)}</>}
          {z && <><h4>Flow features</h4><table className="ft2"><tbody>{info.baseline.features.map((f, i) => (
            <tr key={f}><td>{SHORT[f] || f}</td><td>{Number(a.flow[f]).toPrecision(4)}</td>
              <td style={{ color: Math.abs(z[i]) > 3 ? "#fbbf24" : Math.abs(z[i]) > 1.5 ? "#fb923c" : "var(--mut)" }}>{z[i] >= 0 ? "+" : ""}{z[i].toFixed(1)}σ</td></tr>))}</tbody></table></>}
          <h4>Recommended response</h4><div className="act">{ADVICE[a.attack]}</div>
          <h4>Source IP history</h4>
          <div className="sub" style={{ marginBottom: 8 }}>{info.history.length} alert(s) · {info.isBlocked ? <b style={{ color: "var(--red)" }}>currently blocked</b> : "not blocked"}</div>
          {info.history.slice(0, 6).map(h => (<div key={h.id} className="fe" style={{ animation: "none" }}><div className="ci" style={{ background: COLORS[h.attack] + "22" }}>{ICONS[h.attack] || "⚠"}</div>
            <div style={{ flex: 1 }}><b style={{ color: COLORS[h.attack] }}>{h.attack}</b><small>risk {h.risk} · {h.action}</small></div><small>{clock(h.ts)}</small></div>))}
          {can("analyst") && <div style={{ display: "flex", gap: 9, flexWrap: "wrap", marginTop: 20 }}>
            {a.status === "open" && <><button className="btn sm" onClick={() => act(`alerts/${a.id}/status`, { status: "resolved" }, "Alert resolved")}>✔ Resolve</button>
              <button className="btn danger sm" onClick={() => act(`alerts/${a.id}/status`, { status: "false_positive" }, "Marked false positive")}>False positive</button></>}
            <button className="btn ghost sm" onClick={() => act(info.isBlocked ? "unblock" : "block", { ip: a.src_ip }, info.isBlocked ? "IP unblocked" : "IP blocked")}>{info.isBlocked ? "Unblock IP" : "Block IP"}</button></div>}
        </>}
      </aside>
    </>
  );
}

function ThreatMap() {
  const [o] = usePoll("overview"), [alerts] = usePoll("alerts?limit=250");
  const counts = Object.fromEntries((alerts || []).reduce((m, a) => m.set(a.country, (m.get(a.country) || 0) + 1), new Map()));
  return (
    <div className="grid g21">
      <Card title="Global attack map" right="arcs show attacks toward the protected network"><WorldMap counts={counts} height={520} /></Card>
      <Card title="Attacks by country">{o && <Bars items={o.countries.map(c => [(FLAGS[c.country] || "🌐") + " " + c.country, c.n])} color="linear-gradient(90deg,#f87171,#fb923c)" />}
        <h3 style={{ marginTop: 22 }}>Attack types</h3>{o && <Bars items={TYPES.map(t => [ICONS[t] + " " + t, o.by_type[t] || 0])} color={n => COLORS[n.split(" ")[1]]} />}</Card>
    </div>
  );
}

function Phishing() {
  const [url, setUrl] = useState(""), [result, setResult] = useState(null);
  const [recent, reload] = usePoll("phishing/recent");
  const scan = async link => { const target = (link || url).trim(); if (!target) return; setUrl(target); setResult(await api("phishing/check", { method: "POST", body: JSON.stringify({ url: target }) })); reload(); };
  const bad = result && result.verdict === "Phishing", color = bad ? "#f87171" : "#34d399";
  return (
    <div className="grid g11">
      <Card title="Phishing URL scanner">
        <div className="sub" style={{ marginBottom: 12 }}>16 lexical features + RandomForest. Try a suspicious or a safe URL.</div>
        <div style={{ display: "flex", gap: 9 }}><input className="inp" value={url} placeholder="http://paypal-secure-login.xyz/verify.php?id=8f3k2j" onChange={e => setUrl(e.target.value)} onKeyDown={e => e.key === "Enter" && scan()} /><button className="btn" onClick={() => scan()}>Scan</button></div>
        <div className="seg" style={{ marginTop: 11 }}>{[["Sample: phishing", "http://paypal-secure-login.xyz/verify.php?id=8f3k2j"], ["Sample: safe", "https://www.google.com/search"], ["Sample: IP login", "http://192.168.44.12/sbi/login"]].map(([label, link]) => <button key={label} onClick={() => scan(link)}>{label}</button>)}</div>
        {result && <><div className="verdict"><Ring value={result.score} color={color} size={92} stroke={9} />
          <div><h2 style={{ color }}>{bad ? "⚠ Phishing detected" : "✔ Looks safe"}</h2><div className="sub">Model risk score {result.score}% · {bad ? "URL would be blocked and an alert raised" : "no action needed"}</div></div></div>
          <div className="ind">{result.reasons.length ? result.reasons.map(r => <div key={r}><span style={{ color: "#f87171" }}>●</span>{r}</div>) : <div><span style={{ color: "#34d399" }}>●</span>No suspicious indicators found</div>}</div></>}
      </Card>
      <Card title="Recent URL checks" right="traffic + manual"><table><thead><tr><th>URL</th><th>Verdict</th><th>Score</th></tr></thead><tbody>
        {(recent || []).map(r => <tr key={r.id}><td style={{ wordBreak: "break-all", fontFamily: "Consolas, monospace", fontSize: 11.5 }}>{r.url}</td><td><span className={"badge " + (r.verdict === "Phishing" ? "b-bl" : "b-ok")}>{r.verdict}</span></td><td>{r.score}%</td></tr>)}</tbody></table></Card>
    </div>
  );
}

function Countdown({ expires }) {
  const [now, setNow] = useState(Date.now() / 1000);
  useEffect(() => { const t = setInterval(() => setNow(Date.now() / 1000), 1000); return () => clearInterval(t); }, []);
  const s = Math.max(0, Math.round(expires - now));
  return <span className="cd">{String(Math.floor(s / 60)).padStart(2, "0")}:{String(s % 60).padStart(2, "0")}</span>;
}

function Firewall() {
  const { can, notify } = useApp();
  const [blocks, reload] = usePoll("blocked"), [ip, setIp] = useState("");
  const unblock = async address => { await api("unblock", { method: "POST", body: JSON.stringify({ ip: address }) }); notify("IP unblocked", address, "#34d399"); reload(); };
  const block = async () => { try { await api("block", { method: "POST", body: JSON.stringify({ ip }) }); notify("IP blocked", ip, "#fb923c"); setIp(""); reload(); } catch (e) { notify("Cannot block", String(e), "#f87171"); } };
  return (
    <>
      <div className="grid"><Card title="Automated response playbook" right="decision is based on the 0–100 risk score"><div className="ladder">
        <div className="lad a"><div className="sub">RISK ≥ 40</div><div className="big">Rate-limit</div><div className="sub">Traffic from the source is throttled to 10 packets/s while analysts review.</div></div>
        <div className="lad b"><div className="sub">RISK ≥ 60</div><div className="big">Temporary block</div><div className="sub">Source is dropped by the firewall and released automatically after 15 minutes.</div></div>
        <div className="lad c"><div className="sub">RISK ≥ 85 · or DDoS ≥ 70</div><div className="big">Permanent block</div><div className="sub">Source is dropped until an analyst removes the rule.</div></div></div></Card></div>
      <Card><div className="toolbar"><b>Active firewall blocks</b><span className="sub">{(blocks || []).length} active</span><div style={{ flex: 1 }} />
        {can("analyst") && <><input className="inp" style={{ width: 200 }} placeholder="IP address to block" value={ip} onChange={e => setIp(e.target.value)} /><button className="btn sm" onClick={block}>Block IP</button></>}</div>
        <div className="bl">{(blocks || []).map(b => (<div className="blc" key={b.ip}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}><span className="ip">{b.ip}</span><span className={"tag " + (b.mode === "permanent" ? "Critical" : "Medium")}>{b.mode}</span></div>
          <div className="sub" style={{ margin: "7px 0" }}>{ICONS[b.reason] || "⛔"} {b.reason} · since {clock(b.ts)}</div>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            {b.expires ? <span className="sub">auto-release in <Countdown expires={b.expires} /></span> : <span className="sub">until removed by an analyst</span>}
            {can("analyst") && <button className="btn ghost sm" onClick={() => unblock(b.ip)}>Unblock</button>}</div></div>))}
          {blocks && !blocks.length && <div className="sub" style={{ padding: 14 }}>No active blocks.</div>}</div></Card>
    </>
  );
}

function Models() {
  const { can, notify } = useApp();
  const [m] = usePoll("models", 0), [status, reload] = usePoll("retrain/status", 4000);
  if (!m) return <div className="sub">Loading…</div>;
  const peak = Math.max(...m.confusion.flat());
  const retrain = async () => { try { await api("retrain", { method: "POST" }); notify("Retraining started", "Models reload automatically", "#38bdf8"); reload(); } catch (e) { notify("Cannot retrain", String(e), "#f87171"); } };
  return (
    <>
      <Card title="Detection pipeline" style={{ marginBottom: 16 }}><div className="pipe">
        {[["1 · Capture", "Scapy / simulator"], [`2 · Features`, `${m.n_features} flow statistics (Pandas)`], ["3 · Ensemble", `RandomForest + GradientBoosting + ${m.nn_backend} network`],
          ["4 · Zero-day layer", "Autoencoder + IsolationForest"], ["5 · Risk engine", "MITRE · intel · 0–100 score"], ["6 · Response", "Alert · rate-limit · block"]].map(([t, d], i) => <div className="s" key={t} style={i === 5 ? { marginRight: 0 } : {}}><b>{t}</b>{d}</div>)}</div></Card>
      <div className="grid g11">
        <Card title="Classifier comparison" right="held-out test set">
          {m.models.map((r, i) => (<div key={r.model} style={{ marginBottom: 14 }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5 }}><b>{r.model}</b><span className="sub">{(r.accuracy * 100).toFixed(2)}% acc · F1 {r.macro_f1.toFixed(3)} · {r.train_s.toFixed(1)} s</span></div>
            <div className="bar" style={{ margin: "4px 0" }}><div className="t" style={{ height: 12 }}><i style={{ width: r.accuracy * 100 + "%", background: i === m.models.length - 1 ? "linear-gradient(90deg,#38bdf8,#6366f1)" : "rgba(148,174,215,.55)" }} /></div></div></div>))}
          <div className="sub">{m.trained_on} · trained {m.trained_at}</div></Card>
        <Card title="Confusion matrix - final ensemble"><table className="heat"><thead><tr><th />{m.classes.map(c => <th key={c}>{c}</th>)}</tr></thead><tbody>
          {m.confusion.map((row, i) => <tr key={i}><th style={{ textAlign: "right" }}>{m.classes[i]}</th>{row.map((v, j) => <td key={j} style={{ background: `rgba(${i === j ? "52,211,153" : "248,113,113"},${0.07 + (0.75 * v) / peak})` }}>{v}</td>)}</tr>)}</tbody></table>
          <div className="sub" style={{ marginTop: 8 }}>Rows = actual class, columns = predicted class.</div></Card>
      </div>
      <div className="grid g11">
        <Card title="Zero-day detection" right="attack types never seen in training">
          <div style={{ display: "flex", gap: 30, alignItems: "center", flexWrap: "wrap" }}>{Object.entries(m.zero_day).map(([k, v]) => (
            <div key={k} style={{ textAlign: "center" }}><Ring value={v * 100} color="#c084fc" size={96} stroke={9} /><div style={{ marginTop: 6, fontWeight: 700 }}>{k.replace("Unseen-", "")}</div><div className="sub">detected as anomaly</div></div>))}</div>
          <div className="sub" style={{ marginTop: 10 }}>Normal traffic wrongly flagged by the anomaly layer: {(m.anomaly_fp_rate * 100).toFixed(2)}%</div>
          <h3 style={{ marginTop: 20 }}>Phishing model <span className="r">synthetic URLs</span></h3><Bars items={Object.entries(m.phishing).map(([k, v]) => [k, v * 100])} color="#f472b6" max={100} format={v => v.toFixed(1) + "%"} /></Card>
        <Card title="Continuous learning"><p className="sub" style={{ lineHeight: 1.6, marginTop: 0 }}>Analysts mark false positives on the Alerts page. Those flows are stored as normal traffic, the source IP is released and whitelisted, and retraining teaches the models from the correction.</p>
          <button className="btn" disabled={!can("admin") || (status && status.running)} onClick={retrain}>Retrain models now</button>
          <div className="sub" style={{ marginTop: 12 }}>{status && status.message}</div><div className="sub">Requires admin role.</div></Card>
      </div>
    </>
  );
}

const LAB = [["DDoS", "⚡", "SYN flood", "Thousands of packets per second from one source"], ["PortScan", "📡", "Port scan", "Tiny SYN probes across hundreds of ports"],
  ["BruteForce", "🔑", "Brute force", "Repeated SSH / FTP / RDP login attempts"], ["Malware-C2", "🦠", "Malware beaconing", "Slow, regular calls to a command-and-control port"],
  ["Unseen-SlowLoris", "🧬", "Zero-day: slow DoS", "Low-and-slow attack the models were never trained on"], ["Unseen-Exfiltration", "📤", "Zero-day: data theft", "Large steady outbound transfer, unseen in training"],
  ["Phishing", "🎣", "Phishing wave", "Sends 3 phishing URLs through the URL scanner"]];

function AttackLab() {
  const { can } = useApp();
  const [log, setLog] = useState([]), [busy, setBusy] = useState(false);
  const say = (html, cls = "") => setLog(l => [...l, { html, cls, key: l.length }]);
  const launch = async type => {
    say(`▶ launching ${type} …`, "dm");
    try {
      const r = await api("simulate", { method: "POST", body: JSON.stringify({ type }) });
      if (r.results) r.results.forEach(x => say(`${x.url} → ${x.score >= 50 ? "PHISHING detected" : "missed"} (${x.score}%)`, x.score >= 50 ? "ok" : "no"));
      else if (r.detected) say(`source ${r.ip} → DETECTED as ${r.attack} · ${r.severity} · risk ${r.risk} · ${r.action}`, "ok");
      else say(`source ${r.ip} → NOT DETECTED - the models treated this traffic as normal`, "no");
    } catch (e) { say("failed: " + e, "no"); }
  };
  const launchAll = async () => { setBusy(true); for (const l of LAB) { await launch(l[0]); await new Promise(r => setTimeout(r, 700)); } setBusy(false); say("— all scenarios finished —", "dm"); };
  return (
    <>
      <div className="grid g21">
        <Card title="Attack simulation lab" right="safe - injects synthetic traffic into the live detection pipeline">
          <div className="labg">{LAB.map(l => (<div className="lab" key={l[0]}><span className="e">{l[1]}</span><b>{l[2]}</b><p>{l[3]}</p>
            <button className="btn sm" disabled={!can("analyst") || busy} onClick={async () => { setBusy(true); await launch(l[0]); setBusy(false); }}>Launch</button></div>))}</div>
          <div className="toolbar" style={{ margin: "14px 0 0" }}><button className="btn" disabled={!can("analyst") || busy} onClick={launchAll}>▶ Launch all scenarios</button><span className="sub">Needs analyst or admin role. Results also appear in Alerts, Threat Map and the live feed.</span></div></Card>
        <Card title="How the system responds"><div className="ind" style={{ marginTop: 0 }}>
          {["🔎 Ensemble classifier names known attacks", "🧬 Autoencoder + IsolationForest flag unseen behaviour", "🎯 Risk score 0–100 (severity, confidence, repeats, blocklist)", "🛡️ ≥40 rate-limit · ≥60 temporary block · ≥85 permanent block", "🧾 Everything is logged to the audit trail"].map(t => <div key={t}>{t}</div>)}</div></Card>
      </div>
      <Card title="Detection log" right={<button className="btn ghost sm" onClick={() => setLog([])}>Clear</button>}>
        <div className="term">{log.length ? log.map(l => <div key={l.key} className={l.cls}>{l.html}</div>) : <span className="dm">Launch a scenario to see how the AI engine reacts…</span>}</div></Card>
    </>
  );
}

function Admin() {
  const { can, notify } = useApp();
  const [notes] = usePoll("notifications"), [audit] = usePoll(can("admin") ? "audit" : "health", 4000), [users, reloadUsers] = usePoll(can("admin") ? "users" : "health", 0);
  const [form, setForm] = useState({ username: "", password: "", role: "viewer" });
  const download = async file => { const res = await fetch("/api/" + file, { headers: { Authorization: "Bearer " + localStorage.getItem(TOKEN_KEY) } });
    const a = document.createElement("a"); a.href = URL.createObjectURL(await res.blob()); a.download = file; a.click(); };
  const addUser = async () => { try { await api("users", { method: "POST", body: JSON.stringify(form) }); notify("User added", form.username, "#34d399"); setForm({ username: "", password: "", role: "viewer" }); reloadUsers(); } catch (e) { notify("Cannot add user", String(e), "#f87171"); } };
  return (
    <>
      <div className="grid g11">
        <Card title="Reports & export"><div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}><button className="btn" onClick={() => download("report.pdf")}>⬇ PDF incident report</button><button className="btn ghost" onClick={() => download("report.csv")}>⬇ Alerts CSV</button></div>
          <h3 style={{ marginTop: 22 }}>Notifications sent <span className="r">risk ≥ 60</span></h3>
          <div className="feed">{(notes || []).map((n, i) => <div className="fe" key={i} style={{ animation: "none" }}><div className="ci" style={{ background: "rgba(56,189,248,.14)" }}>🔔</div><div><small>{clock(n.ts)}</small>{n.text}</div></div>)}
            {notes && !notes.length && <div className="sub" style={{ padding: 10 }}>No notifications yet - only risk ≥ 60 alerts notify.</div>}</div></Card>
        <Card title="User management" right="admin only">
          {can("admin") ? <><div className="toolbar"><input className="inp" style={{ width: 130 }} placeholder="username" value={form.username} onChange={e => setForm({ ...form, username: e.target.value })} />
            <input className="inp" style={{ width: 130 }} type="password" placeholder="password" value={form.password} onChange={e => setForm({ ...form, password: e.target.value })} />
            <select className="inp" value={form.role} onChange={e => setForm({ ...form, role: e.target.value })}><option>viewer</option><option>analyst</option><option>admin</option></select><button className="btn sm" onClick={addUser}>Add user</button></div>
            <table><tbody>{Array.isArray(users) && users.map(u => <tr key={u.username}><td style={{ width: 44 }}><div className="avatar" style={{ width: 30, height: 30, fontSize: 12 }}>{u.username[0].toUpperCase()}</div></td><td><b>{u.username}</b></td><td><span className={"tag " + (u.role === "admin" ? "Critical" : u.role === "analyst" ? "Medium" : "None")}>{u.role}</span></td></tr>)}</tbody></table></>
            : <div className="sub">User management is visible to admins only.</div>}</Card>
      </div>
      <Card title="Audit trail">{can("admin") ? <div className="tl">{Array.isArray(audit) && audit.map(r => <div key={r.id}><span className="t">{clock(r.ts)}</span><span>{r.actor}</span><span><span className="chip">{r.action}</span></span><span className="t">{r.detail}</span></div>)}</div>
        : <div className="sub">The audit trail is visible to admins only.</div>}</Card>
    </>
  );
}

/* =====================================================================
   Shell: login, navigation, command palette, notifications
   ===================================================================== */
function Login({ onLogin }) {
  const [form, setForm] = useState({ username: "admin", password: "admin123" }), [error, setError] = useState("");
  const submit = async () => {
    try { const res = await api("login", { method: "POST", body: JSON.stringify(form) });
      localStorage.setItem(TOKEN_KEY, res.token); localStorage.setItem(USER_KEY, JSON.stringify({ user: res.user, role: res.role })); onLogin({ user: res.user, role: res.role }); }
    catch (e) { setError(String(e)); }
  };
  return (
    <div id="login">
      <div className="l-hero">
        <div className="brand lg" style={{ padding: 0, display: "flex", alignItems: "center", gap: 12 }}><div className="lg" style={{ width: 46, height: 46 }}>🛡️</div><b style={{ fontSize: 15, lineHeight: 1.3, maxWidth: 320 }}>AI-Powered Intelligent Cybersecurity</b></div>
        <h1>AI-Powered Intelligent Cybersecurity <span>Threat Detection</span> and Intrusion Prevention System</h1>
        <p>Real-time network monitoring that detects DDoS, brute-force, port scans, malware communication and phishing - and responds automatically.</p>
        <div className="feat"><div><b>🧠 Hybrid AI engine</b>Ensemble classifier + autoencoder for zero-day threats</div><div><b>🛡️ Auto-response</b>Risk-based blocking, rate-limits and playbooks</div>
          <div><b>🎯 MITRE ATT&CK</b>Every alert mapped, scored and explained</div><div><b>🔐 Role-based access</b>Admin · analyst · viewer with audit trail</div></div>
      </div>
      <div className="l-form"><div className="l-box">
        <h2>Welcome back</h2><div className="s">Sign in to the security operations console</div>
        <label className="f">Username</label><input className="inp" value={form.username} onChange={e => setForm({ ...form, username: e.target.value })} />
        <label className="f">Password</label><input className="inp" type="password" value={form.password} onChange={e => setForm({ ...form, password: e.target.value })} onKeyDown={e => e.key === "Enter" && submit()} />
        <div id="err">{error}</div><button className="btn" style={{ width: "100%", padding: 13 }} onClick={submit}>Sign in →</button>
        <div className="roles">{[["Admin", "admin", "admin123"], ["Analyst", "analyst", "analyst123"], ["Viewer", "viewer", "viewer123"]].map(([label, username, password]) => <button key={label} onClick={() => setForm({ username, password })}>{label}</button>)}</div>
        <div className="sub" style={{ marginTop: 16, textAlign: "center" }}>Demo accounts - change passwords in production</div>
      </div></div>
    </div>
  );
}

const PAGES = [
  { id: "overview", label: "Overview", sub: "Security operations center", icon: "M3 3h7v9H3zM14 3h7v5h-7zM14 12h7v9h-7zM3 16h7v5H3z", view: Overview },
  { id: "alerts", label: "Alerts", sub: "Detections explained, triaged and responded to", icon: "M10.3 3.9L1.8 18a2 2 0 001.7 3h17a2 2 0 001.7-3L13.7 3.9a2 2 0 00-3.4 0zM12 9v4M12 17h.01", view: Alerts },
  { id: "map", label: "Threat Map", sub: "Where attacks originate", icon: "M12 21a9 9 0 100-18 9 9 0 000 18zM3 12h18M12 3a14 14 0 010 18M12 3a14 14 0 000 18", view: ThreatMap },
  { id: "phish", label: "Phishing", sub: "URL scanner and detections", icon: "M4 4h16v16H4zM4 8l8 6 8-6", view: Phishing },
  { id: "firewall", label: "Firewall", sub: "Automated intrusion prevention", icon: "M12 2l8 3v6c0 5-3.4 9.3-8 11-4.6-1.7-8-6-8-11V5l8-3z", view: Firewall },
  { id: "models", label: "AI Models", sub: "Accuracy, zero-day detection and learning", icon: "M9 3v2M15 3v2M9 19v2M15 19v2M3 9h2M3 15h2M19 9h2M19 15h2M7 7h10v10H7z", view: Models },
  { id: "lab", label: "Attack Lab", sub: "Safe attack simulation against the live detection engine", icon: "M9 3h6M10 3v6L4 19a2 2 0 001.8 3h12.4A2 2 0 0020 19l-6-10V3", view: AttackLab },
  { id: "admin", label: "Reports & Admin", sub: "Reports, users, notifications and audit trail", icon: "M12 15a3 3 0 100-6 3 3 0 000 6zM4 21v-2a4 4 0 014-4h8a4 4 0 014 4v2", view: Admin },
];

function CommandPalette({ onClose, onGo, onOpenAlert, actions }) {
  const [query, setQuery] = useState(""), [selected, setSelected] = useState(0), [alerts, setAlerts] = useState([]);
  useEffect(() => { api("alerts?limit=250").then(setAlerts).catch(() => {}); }, []);
  const q = query.trim().toLowerCase();
  const items = [...PAGES.map((p, i) => ({ name: "Go to " + p.label, icon: "➜", hint: String(i + 1), run: () => onGo(p.id) })), ...actions]
    .filter(i => !q || i.name.toLowerCase().includes(q));
  if (q) [...new Set(alerts.filter(a => (a.src_ip + a.country + a.attack).toLowerCase().includes(q)).map(a => a.src_ip))].slice(0, 6).forEach(ip => {
    const list = alerts.filter(a => a.src_ip === ip); items.push({ name: "Investigate " + ip, icon: FLAGS[list[0].country] || "🌐", hint: list.length + " alerts", run: () => onOpenAlert(list[0].id) }); });
  const shown = items.slice(0, 12), run = i => { onClose(); shown[i] && setTimeout(shown[i].run, 60); };
  const onKey = e => {
    if (e.key === "ArrowDown") { e.preventDefault(); setSelected(s => (s + 1) % Math.max(shown.length, 1)); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setSelected(s => (s - 1 + shown.length) % Math.max(shown.length, 1)); }
    else if (e.key === "Enter") run(selected);
  };
  return (
    <div className="cmd-bg on" onClick={e => e.target === e.currentTarget && onClose()}>
      <div className="cmd"><input autoFocus placeholder="Type a command, page or IP address…" value={query} onChange={e => { setQuery(e.target.value); setSelected(0); }} onKeyDown={onKey} />
        <ul>{shown.map((item, i) => <li key={item.name} className={i === selected ? "sel" : ""} onClick={() => run(i)}><span style={{ width: 22, textAlign: "center" }}>{item.icon}</span><span>{item.name}</span><small>{item.hint}</small></li>)}</ul>
        <div className="ft"><span>↑↓ navigate</span><span>↵ run</span><span>esc close</span></div></div>
    </div>
  );
}

function Console({ session, onLogout }) {
  const [page, setPage] = useState(() => (PAGES.some(p => "#" + p.id === location.hash) ? location.hash.slice(1) : "overview"));
  const [feed, setFeed] = useState([]), [unread, setUnread] = useState(0), [online, setOnline] = useState(true);
  const [toasts, setToasts] = useState([]), [openId, setOpenId] = useState(null), [palette, setPalette] = useState(false), [bell, setBell] = useState(false);
  const [theme, setTheme] = useState(localStorage.getItem("ids_theme") || "dark");
  const [overview] = usePoll("overview", 5000);
  const pageRef = useRef(page); pageRef.current = page;
  const can = role => RANK[session.role] >= RANK[role];

  const notify = useCallback((title, message, color = "#f87171") => {
    const id = Date.now() + Math.random();
    setToasts(t => [...t, { id, title, message, color }]);
    setTimeout(() => setToasts(t => t.filter(x => x.id !== id)), 4200);
  }, []);
  const go = id => { setPage(id); location.hash = id; setBell(false); };

  useEffect(() => { document.documentElement.dataset.theme = theme; localStorage.setItem("ids_theme", theme); }, [theme]);
  useEffect(() => { if (page === "alerts") setUnread(0); }, [page]);
  useEffect(() => { api("alerts?limit=15").then(setFeed).catch(() => {}); }, []);          // start the live feed with the latest alerts
  useEffect(() => {                                    // live alert stream (server-sent events)
    const es = new EventSource("/api/stream?token=" + encodeURIComponent(localStorage.getItem(TOKEN_KEY)));
    es.onopen = () => setOnline(true); es.onerror = () => setOnline(false);
    es.onmessage = msg => {
      const event = JSON.parse(msg.data);
      setFeed(f => [event, ...f].slice(0, 40));
      if (pageRef.current !== "alerts") setUnread(n => n + 1);
      if (event.severity === "Critical") notify(`${ICONS[event.attack] || ""} ${event.attack} - Critical`, `${event.src_ip} · risk ${event.risk} · ${event.action}`);
    };
    return () => es.close();
  }, [notify]);
  useEffect(() => {                                    // keyboard shortcuts
    const onKey = e => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); setPalette(true); return; }
      if (e.key === "Escape") { setPalette(false); setOpenId(null); setBell(false); return; }
      if (/INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName)) return;
      const n = Number(e.key); if (n >= 1 && n <= PAGES.length) go(PAGES[n - 1].id);
    };
    window.addEventListener("keydown", onKey); return () => window.removeEventListener("keydown", onKey);
  }, []);

  const current = PAGES.find(p => p.id === page), View = current.view;
  const [levelName, levelColor] = levelOf(overview ? overview.threat_level : 0);
  const paletteActions = [
    { name: "Toggle light / dark theme", icon: "🌓", run: () => setTheme(t => (t === "dark" ? "light" : "dark")) },
    { name: "Log out", icon: "⏻", run: onLogout },
    ...(can("analyst") ? LAB.map(l => ({ name: "Simulate: " + l[2], icon: l[1], run: () => go("lab") })) : []),
  ];
  const context = { can, notify, openAlert: setOpenId, user: session };

  return (
    <AppContext.Provider value={context}>
      {!online && <div className="banner" style={{ display: "block" }}>⚠ Live connection lost - reconnecting…</div>}
      <div id="app" style={{ display: "block" }}>
        <aside id="side">
          <div className="brand"><div className="lg">🛡️</div><div><b style={{ fontSize: 12.5, lineHeight: 1.25, display: "block" }}>AI-Powered Intelligent Cybersecurity</b><small>Threat Detection &amp; Intrusion Prevention System</small></div></div>
          <nav className="nav">{PAGES.map((p, i) => (
            <button key={p.id} className={page === p.id ? "on" : ""} onClick={() => go(p.id)}>
              <svg viewBox="0 0 24 24"><path d={p.icon} /></svg><span>{p.label}</span>
              {p.id === "alerts" && unread > 0 ? <b className="bd">{unread > 99 ? "99+" : unread}</b> : <kbd>{i + 1}</kbd>}</button>))}</nav>
          <div className="side-foot">
            <div className="mini"><div className="row"><span>Engine</span><b className="ok">● Online</b></div><div className="row"><span>Database</span><b>{overview ? "connected" : "…"}</b></div></div>
            <div className="user"><div className="avatar">{session.user[0].toUpperCase()}</div><div style={{ flex: 1, minWidth: 0 }}><b style={{ fontSize: 13 }}>{session.user}</b><div className="sub">{session.role}</div></div>
              <div className="ib" style={{ width: 30, height: 30 }} onClick={onLogout} title="Sign out">⏻</div></div>
          </div>
        </aside>
        <div id="main">
          <div className="top"><div><h1>{current.label}</h1><div className="crumb">{current.sub}</div></div><div className="sp" />
            <span className="pill" style={{ color: levelColor, borderColor: levelColor, background: levelColor + "1f" }}>THREAT · {levelName}</span>
            <span className="pill" style={{ color: "var(--grn)" }}><span className="dot" />LIVE</span>
            <div className="ib" onClick={() => setPalette(true)} title="Command palette (Ctrl+K)">⌕</div>
            <div className="ib" id="bell" onClick={() => setBell(!bell)} title="Notifications">🔔{unread > 0 && <span className="n">{unread > 99 ? "99+" : unread}</span>}</div>
            <div className="ib" onClick={() => setTheme(theme === "dark" ? "light" : "dark")} title="Toggle theme">{theme === "dark" ? "☾" : "☀"}</div></div>
          {bell && <div className="dd on"><div className="ddh"><b>Notifications</b><button className="btn ghost sm" onClick={() => { setUnread(0); setBell(false); }}>Mark all read</button></div>
            {feed.slice(0, 10).map((e, i) => <div className="ddi" key={i} onClick={() => { setBell(false); e.id && setOpenId(e.id); }}><span style={{ fontSize: 18 }}>{ICONS[e.attack] || "⚠"}</span>
              <div style={{ flex: 1 }}><b style={{ color: COLORS[e.attack] }}>{e.attack}</b> <Tag severity={e.severity} /><div className="sub">{e.src_ip} · risk {e.risk} · {e.action}</div></div><small className="sub">{ago(e.ts)}</small></div>)}
            {!feed.length && <div className="sub" style={{ padding: 18 }}>No new events yet.</div>}
            <div style={{ padding: 10 }}><button className="btn sm" style={{ width: "100%" }} onClick={() => go("alerts")}>Open alerts page</button></div></div>}
          <section className="view on" key={page}><View feed={feed} /></section>
        </div>
      </div>
      <AlertDrawer alertId={openId} onClose={() => setOpenId(null)} />
      {palette && <CommandPalette onClose={() => setPalette(false)} onGo={go} onOpenAlert={setOpenId} actions={paletteActions} />}
      <div id="toasts">{toasts.map(t => <div className="toast" key={t.id} style={{ borderLeftColor: t.color }}><b>{t.title}</b>{t.message}</div>)}</div>
    </AppContext.Provider>
  );
}

function App() {
  const [session, setSession] = useState(() => (localStorage.getItem(TOKEN_KEY) ? JSON.parse(localStorage.getItem(USER_KEY) || "null") : null));
  const logout = () => { localStorage.removeItem(TOKEN_KEY); localStorage.removeItem(USER_KEY); setSession(null); };
  useEffect(() => { document.documentElement.dataset.theme = localStorage.getItem("ids_theme") || "dark"; }, []);
  return session ? <Console session={session} onLogout={logout} /> : <Login onLogin={setSession} />;
}

ReactDOM.createRoot(document.getElementById("root")).render(<App />);

</script>
</body></html>
"""

# =====================================================================================
# 13. START-UP
# =====================================================================================
def ensure_models():
    if not (os.path.exists("model/ids_models.joblib") and os.path.exists("model/phishing.joblib")):
        print("First run: training the AI models (about a minute) ...", flush=True)
        train()

def create_demo_users():
    if not store.count("users"):
        for name, password, role in [("admin", "admin123", "admin"), ("analyst", "analyst123", "analyst"), ("viewer", "viewer123", "viewer")]:
            store.insert("users", {"username": name, "pw": generate_password_hash(password), "role": role, "failed": 0, "locked_until": 0})

if __name__ == "__main__":
    ensure_models()
    store = open_store()
    create_demo_users()
    detector, phishing = Detector(), PhishingModel()
    print(f"{PROJECT_NAME}\n  database: {DB_TYPE} | neural network: {'TensorFlow/Keras' if USE_TENSORFLOW else 'scikit-learn MLP'} | "
          f"traffic: {'live Scapy capture' if '--live' in sys.argv else 'simulator'}\n  open http://127.0.0.1:{PORT}", flush=True)
    threading.Thread(target=pipeline, args=("--live" in sys.argv,), daemon=True).start()
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=PORT, debug=False, threaded=True)
