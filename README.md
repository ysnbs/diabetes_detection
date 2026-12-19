# Diabetes Detection: an end-to-end MLOps project

[![CI](https://github.com/ysnbs/diabetes_detection/actions/workflows/ci.yml/badge.svg)](https://github.com/ysnbs/diabetes_detection/actions/workflows/ci.yml)

A diabetes risk model trained on the **Pima Indians Diabetes** dataset, wrapped in a complete MLOps lifecycle. The model is trained by a reproducible pipeline and served behind an API. It monitors its own inputs, predictions and real outcomes. When the data drifts, it retrains itself with the newly labeled patients, checks that the new model is at least as good as the current one, scans it for vulnerabilities, and ships it.

The model is deliberately simple. The project is about everything *around* it: reproducibility, tracking, deployment, monitoring, automation and security.

---

## What the project does

1. **Build the model**: download the data from Kaggle, clean it, engineer and select features (mutual information + Boruta), compare 4 models, tune the best one with Optuna, and track everything in MLflow.
2. **Check it**: evaluate on a held-out test set. A **quality gate** only promotes the model if it is not worse than the current champion.
3. **Serve it**: a FastAPI service in a hardened Docker image returns a diabetes probability for each patient, and logs every request.
4. **Watch it**: a drift service compares live requests with the training data (Evidently). Prometheus collects the metrics, and Grafana shows them and fires alerts.
5. **Learn from production**: clinicians send the true outcome to `/feedback`. When an alert fires, these labeled cases are exported to S3 and added to the training data.
6. **Retrain and ship automatically**: GitHub Actions retrains, tests, gates and scans the model (Trivy), then publishes the new images. A manual path (`train` branch) opens a pull request that compares the new model with the champion.

---

## Architecture

```mermaid
flowchart LR
    subgraph Training["Training pipeline (DVC)"]
        K[Kaggle CSV] --> D[download<br/>+ labeled feedback]
        D --> C[clean] --> F[features<br/>MI + Boruta] --> S[select_model<br/>4 models, CV]
        S --> T[tune<br/>Optuna] --> E[evaluate<br/>quality gate]
    end
    S & T & E -. runs, models, registry .-> M[(MLflow)]

    subgraph Serving["Serving + monitoring (Docker / k8s)"]
        API[FastAPI<br/>/predict /feedback] -- logs --> LOGS[(predictions.csv<br/>feedback.csv)]
        LOGS --> DS[drift service<br/>Evidently]
        API -- /metrics --> P[Prometheus]
        DS -- /metrics --> P --> G[Grafana<br/>dashboard + alerts]
    end

    G -- alert webhook --> DS
    DS -- labeled cases --> S3[(AWS S3<br/>feedback · DVC remote · MLflow)]
    DS -- repository_dispatch --> RT[GitHub Actions<br/>retrain.yml]
    RT -- reads feedback --> D
    E --> TV[Trivy scan] --> GHCR[GHCR images] --> API
    BR[push to train branch] --> TR[train.yml] --> PR[PR to main<br/>+ comparison comment]
    M <--> S3
```

There are two loops:

- **Training loop.** `dvc repro` runs the six pipeline stages. DVC knows the inputs and outputs of each stage, so it only re-runs what changed and versions every dataset and model. MLflow records each experiment and keeps the model registry.
- **Feedback loop (continuous training).** Production requests and their true labels are logged. The drift service turns them into drift metrics. When Grafana raises an alert, the drift service exports the labeled cases to S3 and triggers `retrain.yml`. That job retrains on Kaggle data + production data and only deploys a model that passes the quality gate and the Trivy scan.

---

## The ML pipeline explained

| Stage | What it does | Why |
|---|---|---|
| `download` ([src/download.py](src/download.py)) | Downloads the dataset with the Kaggle API. In retraining, it also appends the labeled production cases from S3. | The model learns from patients it actually sees, not only from the original dataset. |
| `clean` ([src/clean.py](src/clean.py)) | Validates the schema, removes duplicates, and treats impossible zeros (glucose, blood pressure, skin thickness, insulin, BMI) as missing. Does a stratified 80/20 split, then fills missing values with **train-set** medians and clips outliers to the train 1st–99th percentiles. | A glucose of 0 means "not measured", not "very low". Learning medians and bounds on the training set only avoids **data leakage** into the test set. |
| `features` ([src/features.py](src/features.py)) | Adds `Glucose_BMI`, `Insulin_Glucose`, `Age_group` and `BMI_category`. Ranks the features with **mutual information**, and confirms or rejects them with **Boruta**. Keeps the Boruta-confirmed features plus the MI top-5. | MI measures how much a single feature tells about the outcome, including non-linear relations. Boruta checks whether a feature beats random "shadow" copies of itself inside a Random Forest, so it captures interactions. Combining the two keeps strong features and drops noise. |
| `select_model` ([src/select_model.py](src/select_model.py)) | 5-fold stratified cross-validation of Logistic Regression, Random Forest, XGBoost and LightGBM, with default settings and class balancing. The winner is chosen by ROC-AUC. | This gives a fair comparison before spending time on tuning. Class balancing matters because only about 35% of patients are diabetic. |
| `tune` ([src/tune.py](src/tune.py)) | Optuna (TPE sampler, 50 trials) searches the winner's hyperparameters. Each trial is scored by cross-validated ROC-AUC and logged as a nested MLflow run. The best parameters are then **refit on the whole training set** and the model is registered. | The CV score estimates how good those parameters are. The final refit uses all the data to get the best model. |
| `evaluate` ([src/evaluate.py](src/evaluate.py)) | Computes test metrics (ROC-AUC, accuracy, F1, recall, precision), a confusion matrix and a ROC curve. The **quality gate** promotes the model to `diabetes-model@champion` only if its ROC-AUC ≥ champion − 0.02. It also writes the reference data for drift monitoring. | No regression can reach production. The test set is never used for training or tuning. |

All settings (seed, split, top-k, trials, thresholds) are in [params.yaml](params.yaml). The stage graph is in [dvc.yaml](dvc.yaml).

**Dataset source.** The pipeline downloads `saurabh00007/diabetescsv`, an exact copy of the 768-row Pima data. The original `uciml/pima-indians-diabetes-database` is now restricted on Kaggle (HTTP 403). You can change the source with `data.kaggle_dataset` in [params.yaml](params.yaml).

---

## Results

Results from a pipeline run on the Pima dataset: 768 patients, split into 614 for training and 154 for testing.

### Feature selection

Boruta confirmed 11 of the 12 features and rejected only `BloodPressure`. The final features (Boruta-confirmed ∪ MI top-5) are `Glucose_BMI`, `Glucose`, `BMI`, `BMI_category`, `Age`, `Insulin`, `Age_group`, `SkinThickness`, `DiabetesPedigreeFunction`, `Insulin_Glucose` and `Pregnancies`. All 4 engineered features were kept.

### Model comparison

5-fold stratified CV on the training set, default settings + class balancing:

| Model | ROC-AUC | Recall | F1 | Precision |
|---|---|---|---|---|
| **Logistic Regression** | **0.846** | **0.734** | **0.687** | **0.649** |
| Random Forest | 0.819 | 0.673 | 0.641 | 0.614 |
| LightGBM | 0.789 | 0.603 | 0.600 | 0.600 |
| XGBoost | 0.770 | 0.608 | 0.609 | 0.615 |

Winner: **Logistic Regression**. Optuna found `C = 0.020` (strong regularisation), with a CV ROC-AUC of 0.848.

**Why did logistic regression win?** The dataset is small and clean (768 rows, tabular). Boosted trees overfit on it, while a well-regularised linear model generalises better. The pipeline picks the winner by CV score, not by preference, so a different dataset could give a different winner.

### Test set

154 unseen patients. The champion is the tuned logistic regression, registered as `diabetes-model` v1 `@champion` (quality gate passed).

| ROC-AUC | Accuracy | Recall | Precision | F1 |
|---|---|---|---|---|
| 0.816 | 0.753 | 0.741 | 0.625 | 0.678 |

In plain words:
- The model catches **74% of diabetic patients** (40 of the 54 in the test set).
- When it predicts "diabetic", it is right **62.5%** of the time.
- A ROC-AUC of about 0.82 is in the typical range reported for this dataset (about 0.80–0.85).

To see them yourself: `dvc metrics show`, `reports/evaluation.png` (confusion matrix + ROC curve), and the MLflow UI.

---

## Technologies used

| Technology | What it is | How it's used here | Files |
|---|---|---|---|
| **pandas, scikit-learn** | Data manipulation and classic ML | Cleaning, imputation, stratified split, CV, Logistic Regression, Random Forest, metrics | `src/` |
| **XGBoost, LightGBM** | Gradient-boosted tree libraries | Two of the four candidate models | `src/models.py` |
| **Boruta** | All-relevant feature selection built on Random Forest | Confirms which features carry real signal | `src/features.py` |
| **Optuna** | Hyperparameter optimisation framework | TPE search over a search space for each model | `src/tune.py`, `src/models.py` |
| **MLflow** | Experiment tracking + model registry | Logs every CV run, Optuna trial, plot and model. Registers `diabetes-model` and moves the `@champion` alias. | `src/select_model.py`, `src/tune.py`, `src/evaluate.py`, `src/tracking.py` |
| **DVC** | Git for data and pipelines | Defines the 6-stage pipeline, caches outputs, versions data and models in an S3 remote (`dvc.lock` pins the exact versions) | `dvc.yaml`, `.dvc/config` |
| **AWS S3** | Object storage | One bucket holds the labeled feedback, the DVC remote, and the MLflow database + artifacts (CI runners are temporary) | `.github/workflows/*.yml` |
| **FastAPI, Pydantic** | Python web framework + data validation | `/predict`, `/feedback`, `/health`, `/metrics`. Pydantic rejects out-of-range patient values. | `api/` |
| **Docker, Docker Compose** | Containers | Multi-stage, non-root, read-only images for the API and the drift service. Compose runs the whole stack locally. | `Dockerfile`, `Dockerfile.monitor`, `docker-compose.yml` |
| **Evidently** | ML monitoring library | KS test on each feature (data drift), Z-tests on predicted and true classes (prediction and label drift) | `monitoring/drift_service.py` |
| **Prometheus** | Time-series metrics database | Scrapes the API (traffic, latency, predictions) and the drift service (drift scores, live accuracy/recall) | `monitoring/prometheus.yml` |
| **Grafana** | Dashboards + alerting | Provisioned dashboard and 3 alert rules. The webhook calls the drift service, which starts retraining. | `monitoring/grafana/` |
| **GitHub Actions, GHCR** | CI/CD + container registry | Lint, tests, security scans, image builds, automatic retraining, PRs from the `train` branch | `.github/workflows/` |
| **Trivy** | Security scanner | Scans dependencies (CVEs), secrets and misconfigurations in the repo, and both Docker images. Blocks deployment of a vulnerable image. | `ci.yml`, `retrain.yml`, `.trivyignore` |
| **Kubernetes, Sealed Secrets** | Container orchestration + encrypted secrets in git | Optional deployment with least-privilege service accounts, resource limits, NetworkPolicy, Pod Security `restricted` | `k8s/` |
| **pytest, ruff** | Testing + linting/formatting | Unit, API and drift tests on synthetic data (no Kaggle key needed). ruff for style and bugs. | `tests/`, `pyproject.toml` |

---

## Monitoring explained

The drift service runs every 30 seconds on the last 100 requests. It compares them with the **reference data**: the held-out test set plus the model's own predictions on it.

| Signal | Test | Meaning |
|---|---|---|
| Data drift | Kolmogorov–Smirnov per feature (drift if p < 0.05) | Patients look different from the training data. `data_drift_share` is the share of drifted features. |
| Prediction drift | Z-test on the predicted class | The model predicts "diabetic" much more or less often than expected |
| Label drift | Z-test on the true labels from `/feedback` (needs ≥ 10 labels) | The real share of diabetic patients changed |
| Live accuracy / recall | Computed from the labeled requests | Is the model still right in production? |

**Grafana alert rules:** data drift share > 0.3, label drift detected, live recall < 0.6. When one fires:
1. Grafana calls `POST /alert` on the drift service, authenticated with a bearer token.
2. The drift service exports every labeled prediction to `s3://<bucket>/feedback/labeled.csv`.
3. It triggers the GitHub `retrain.yml` workflow. A 1-hour cooldown stops repeated alerts from starting several runs.

The full Evidently report is available at `http://localhost:8001/report`.

---

## CI/CD and continuous training explained

| Workflow | Trigger | What it does |
|---|---|---|
| [ci.yml](.github/workflows/ci.yml) | Every push / PR to `main` | ruff → pytest with coverage → **Trivy repo scan** (CVEs, secrets, misconfigurations) → build both images → **Trivy image scans** → smoke test of the API container |
| [retrain.yml](.github/workflows/retrain.yml) | Grafana alert (`repository_dispatch`) or manual | Tests → `dvc repro` on Kaggle + labeled production data → quality gate → `dvc push` → **Trivy scan** → push images to GHCR → commit the new champion metrics |
| [train.yml](.github/workflows/train.yml) | Push to the `train` branch | Same training, compared with the champion on `main`. If the gate passes, it opens a PR to `main` with a comparison comment. |

Example of the PR comment ([scripts/compare_models.py](scripts/compare_models.py)):

| Metric (test set) | Previous champion | New model | Δ |
|---|---|---|---|
| model | random_forest | **xgboost** | |
| roc_auc | 0.820 | **0.840** | 🟢 +0.020 |
| recall | 0.800 | **0.740** | 🔴 -0.060 |

*(Example values. The real comment uses the metrics of each run.)*

**Why S3 for MLflow?** GitHub runners are temporary, so a local `mlflow.db` would disappear after each run. The workflows download `mlflow.db` from S3 before training and upload it afterwards, and MLflow writes models and plots directly to S3. Run history and registry versions (v1, v2, v3…) survive between runs. Both training workflows share one concurrency group, so they never write it at the same time.

**Why DVC?** Every retraining pushes the exact raw data (Kaggle + feedback), processed data and model to the S3 remote, and commits `dvc.lock`. `git checkout <commit> && dvc pull` brings back exactly what any past champion was trained on.

---

## Security

| Control | Where |
|---|---|
| **Trivy** scans dependencies, secrets and IaC misconfigurations on every push, and both images before they are pushed. The action is pinned by commit SHA. | `.github/workflows/ci.yml`, `retrain.yml`, `.trivyignore` |
| Non-root containers, multi-stage images with no build tools | `Dockerfile`, `Dockerfile.monitor` (uid 1000, `HEALTHCHECK`) |
| `cap_drop: ALL`, `no-new-privileges`, read-only root filesystem, CPU/memory limits, ports bound to 127.0.0.1 | `docker-compose.yml` |
| **Least-privilege ServiceAccounts**: one per workload, no RBAC roles, no API token mounted | `k8s/01-serviceaccounts.yaml` |
| **Sealed Secrets**: tokens and AWS keys are committed only in encrypted form | `k8s/02-sealed-secret.yaml`, `k8s/seal-secret.ps1` |
| **Resource requests/limits**, namespace `ResourceQuota` + `LimitRange` | `k8s/04-*.yaml`, `k8s/05-*.yaml`, `k8s/07-resource-quota.yaml` |
| Pod Security `restricted`, `seccompProfile: RuntimeDefault`, default-deny `NetworkPolicy` | `k8s/00-namespace.yaml`, `k8s/06-network-policy.yaml` |
| Least-privilege IAM: the drift service may only upload to `feedback/*` | AWS setup below |
| Bearer token, compared in constant time, on `/alert` and `/check` | `monitoring/drift_service.py` |
| Input validation: value ranges on `/predict`, UUID `request_id` on `/feedback` | `api/schemas.py` |
| CI: minimal `permissions`, secrets only on the steps that need them, alert payload passed through `env` (no script injection) | `.github/workflows/*.yml` |

---

## Run it locally

**Prerequisites:** Python 3.11+, Docker Desktop, a Kaggle account.

### 1. Install
```powershell
git clone https://github.com/ysnbs/diabetes_detection.git
cd diabetes_detection
python -m venv .venv; .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Kaggle key
On *Kaggle → Settings → API → Create New Token*, download `kaggle.json` and put it in `%USERPROFILE%\.kaggle\`. You can also set `KAGGLE_USERNAME` and `KAGGLE_KEY`.

### 3. Train the model
```powershell
dvc repro                                           # runs the 6 stages (only changed ones next time)
dvc metrics show                                    # test metrics + model comparison
dvc dag                                             # pipeline graph
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://localhost:5000
```
Results go to `reports/`: `metrics.json`, `model_comparison.csv`, `evaluation.png` (confusion matrix + ROC), `mi_scores.png`, and the Optuna plots.

### 4. Run the full stack
```powershell
copy .env.example .env
```
In `.env`, set at least `ALERT_WEBHOOK_TOKEN` (any long random string). To run without AWS, leave `FEEDBACK_URI` empty, or set `FEEDBACK_URI=/tmp/labeled.csv` to see the export inside the container (the logs volume is read-only for the drift service). GitHub and AWS values are only needed for automatic retraining.
```powershell
docker compose up --build -d
```
| Service | URL |
|---|---|
| API docs (Swagger) | http://localhost:8000/docs |
| Drift report (Evidently) | http://localhost:8001/report |
| Prometheus | http://localhost:9090 |
| Grafana (admin / password from `.env`) | http://localhost:3000 → *MLOps → Diabetes Model Monitoring* |

```powershell
curl -X POST localhost:8000/predict -H "Content-Type: application/json" `
  -d '{"Pregnancies":2,"Glucose":138,"BloodPressure":62,"SkinThickness":35,"Insulin":0,"BMI":33.6,"DiabetesPedigreeFunction":0.127,"Age":47}'
```

### 5. Demo: make the data drift
```powershell
python -m monitoring.simulate_traffic --mode normal --n 150   # panels stay green
python -m monitoring.simulate_traffic --mode drift  --n 150   # older, higher-glucose patients, more positives
```
The simulator also sends true labels to `/feedback`. About 1–2 minutes later the drift panels rise and the Grafana alerts fire.

### 6. Tests, lint and security scan
```powershell
pytest --cov=src --cov=api --cov=monitoring
ruff check .
docker run --rm -v ${PWD}:/src aquasec/trivy fs --scanners vuln,secret,misconfig --severity CRITICAL,HIGH --skip-dirs /src/.venv /src
```

---

## Automatic retraining setup (GitHub + AWS)

Only needed for the CT/CD part.

- **AWS:** one S3 bucket. Replace `YOUR-BUCKET` in `.dvc/config`.
  - IAM user **drift-service**: `s3:PutObject` on `<bucket>/feedback/*` only.
  - IAM user **ci**: read/write on `<bucket>/dvc/*` and `<bucket>/mlflow/*`, read on `<bucket>/feedback/*`, `s3:ListBucket`.
  - Cost: a few MB of storage, which fits in the AWS free tier and costs well under $0.01 a month after it.
- **GitHub secrets:** `KAGGLE_USERNAME`, `KAGGLE_KEY`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`.
- **GitHub variables:** `S3_BUCKET` and `AWS_DEFAULT_REGION`.
- Turn on *Settings → Actions → General → Allow GitHub Actions to create and approve pull requests* (for `train.yml`).
- **`.env` for the drift service:**
  - `GITHUB_TOKEN`: fine-grained, this repo only, *Contents: read & write*.
  - `GITHUB_REPO`
  - `FEEDBACK_URI=s3://<bucket>/feedback/labeled.csv`
  - its AWS keys
- After the first successful run, commit `reports/champion.json` and `dvc.lock`. Retraining then always compares against this champion.
- To browse the MLflow history from CI locally: `aws s3 cp s3://<bucket>/mlflow/mlflow.db .` then `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

---

## Project structure
```
src/              pipeline stages: download, clean, features, select_model, tune, evaluate
                  + preprocess.py (shared preprocessing), models.py, data.py, tracking.py (MLflow setup)
api/              FastAPI service (main.py, schemas.py)
monitoring/       drift service, traffic simulator, Prometheus + Grafana provisioning
scripts/          dummy artifacts for CI, compare_models.py (PR comment)
tests/            unit, API, drift and comparison tests (synthetic data)
k8s/              Kubernetes manifests (optional)
.github/workflows ci.yml, retrain.yml, train.yml
dvc.yaml          pipeline definition       params.yaml   all settings
```

### Kubernetes (optional)
```powershell
kubectl apply -f https://github.com/bitnami-labs/sealed-secrets/releases/latest/download/controller.yaml
kubectl apply -f k8s/00-namespace.yaml
.\k8s\seal-secret.ps1 -Repo <owner>/<repo> -Token (Read-Host -AsSecureString) `
  -Bucket <bucket> -AwsKeyId <key-id> -AwsSecret (Read-Host -AsSecureString)
# replace OWNER in k8s/04-api.yaml and k8s/05-drift-service.yaml, then:
kubectl apply -f k8s/
```
