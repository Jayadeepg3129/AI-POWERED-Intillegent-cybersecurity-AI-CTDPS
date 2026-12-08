# AI-Powered Intelligent Cybersecurity Threat Detection and Intrusion Prevention System

**Group Member:** Gajula Jayadeep (`23B81A05E8`)

## Project Structure
```
AI_Powered_Cybersecurity_IDPS/
├── app.py              # Main backend: AI/ML models, anomaly & phishing engines, firewall IPS, REST API
├── index.html          # Interactive ReactJS SOC & IPS Web Dashboard
├── requirements.txt    # Required Python dependencies
├── run_mac.sh          # One-command setup & launcher for macOS (M1/M2/M3)
└── README.md           # Setup and usage guide
```

## Quick Start on macOS (Apple Silicon M1 / M2 / M3)

### Option 1: One-Command Launch
```bash
cd ~/Desktop/AI_Powered_Cybersecurity_IDPS
bash run_mac.sh
```

### Option 2: Manual Commands
```bash
cd ~/Desktop/AI_Powered_Cybersecurity_IDPS
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5001** in Safari or Chrome.

## Demo Login Credentials
| Role | Username | Password | Permissions |
|---|---|---|---|
| Admin | `admin` | `admin123` | Full access, user management, model retraining, audit log |
| Analyst | `analyst` | `analyst123` | Alert triage, Attack Lab simulation, manual IP block/unblock |
| Viewer | `viewer` | `viewer123` | Read-only monitoring & report export |

## Key Features
* **Hybrid AI/ML Detection Engine:** Soft-voting Ensemble (`RandomForest`, `HistGradientBoosting`, `Neural Network`) for known attacks (`DDoS`, `PortScan`, `BruteForce`, `Malware-C2`) plus `Autoencoder` + `IsolationForest` for unseen/zero-day anomalies.
* **Phishing URL Analyzer:** 16 lexical & domain-entropy features with RandomForest classification.
* **Automated Intrusion Prevention:** Risk-scored response tiers (`0–100`) triggering rate-limiting, temporary IP blocks, or permanent blocks, plus PDF/CSV incident reporting.
