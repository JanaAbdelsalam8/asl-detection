# ASL Letter Detection (YOLOv8 + Streamlit)

Detects American Sign Language letters from an image/camera and lets the user
build a sentence letter by letter. AMIT Data Science & AI Diploma graduation project.

## Dataset
Roboflow Universe -> search "ASL letters" -> Export as **YOLOv8** format.
Put it in `dataset/` so you have:

    dataset/train/{images,labels}  dataset/valid/{images,labels}
    dataset/test/{images,labels}   dataset/data.yaml

## Run (Windows PowerShell)
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

    python training\eda.py --fix            # Steps 1-6: EDA, duplicates, outliers, balance
    python training\train.py --baseline     # baseline model (yolov8n, 10 epochs)
    python training\train.py                # final model   (yolov8s, 50 epochs, regularized)
    python training\evaluate.py             # Steps 7-8: curves, metrics, confusion matrix
    streamlit run app\streamlit_app.py      # the app

## Docker
    docker compose -f docker-compose.yaml up --build     # open http://localhost:8501

## Rules checklist (from the course slides)
| Step | Where |
|------|-------|
| 1 Load/explore | `eda.py` (counts, sizes, describe) |
| 2 Duplicates | `eda.py` (MD5 hashing, cross-split leakage, `--fix`) |
| 3 Missing values | `eda.py` (missing/empty labels, corrupt images) |
| 4 Outliers | `eda.py` (IQR on box area, keep if <5%) |
| 5 Visualizations | `eda.py` -> 8 figures in `reports/eda/` |
| 6 Imbalance | `eda.py` (class ratio check) |
| 7 Over/underfitting | `train.py` (early stopping, weight decay, augmentation) + `evaluate.py` learning curves |
| 8 Metrics | `evaluate.py` (precision, recall, F1, mAP50, mAP50-95, confusion matrix, baseline vs final) |

## No GPU? Use Google Colab
Open `colab_run_all.ipynb` in Colab (T4 GPU), run the cells top to bottom, and download `results.zip`.
