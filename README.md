# Inventory Monitoring

Smart shelf audit, sales reconciliation and refill reporting for a mini mart.
Atomcamp AI Bootcamp final project by Muhammad Ahmad (Computer Vision track).

## Run the dashboard

You need Python 3.10 or newer. Open a terminal in this folder:

```
python -m venv venv
venv\Scripts\activate            (Windows)
source venv/bin/activate         (Mac or Linux)
pip install -r requirements.txt
streamlit run app.py
```

Click **Load the demo day** on the first page. The trained model is included, so you do not need to train first.

## Run the notebook

```
pip install -r requirements-notebook.txt
jupyter notebook Inventory_Monitoring.ipynb
```

The notebook downloads the dataset by itself (Git must be installed).
It skips training while `models/best.pt` exists. Delete that file to train again.

On Google Colab: upload `Inventory_Monitoring.ipynb`, `shelf_counter.py`, `stock_rules.py` and `requirements.txt`,
remove the `#` before `!pip install` in the first code cell, and choose a GPU runtime.

## Files

| File | Job |
|---|---|
| `Inventory_Monitoring.ipynb` | Data, EDA, training, evaluation, demo recordings |
| `app.py` | Streamlit dashboard |
| `shelf_counter.py` | Counts products in a photo or video |
| `stock_rules.py` | Formulas of the proposal |
| `database.py` | SQLite database with the 8 tables of the ERD |
| `reports.py` | CSV and PDF report |
| `test_project.py` | Automatic checks (run `pytest`) |
| `models/best.pt` | Trained YOLOv8 model |
| `demo/` | Demo recordings and sample sales list |
| `results/` | Charts and scores from the notebook |

## Deploy on Streamlit Community Cloud

1. Put all files of this folder in the main (top) level of a GitHub repository.
2. On share.streamlit.io click **Create app** and choose the repository, branch `main` and file `app.py`.
3. In **Advanced settings** choose Python 3.12, then deploy.

The online app is a demo: all visitors share one database, and saved audits can be lost when the app restarts.
Run it on your own computer for real daily use.

## Use your own products

1. Take 100 or more photos of each product on your shelf, in different light and from different angles.
2. Draw the boxes in a labelling tool such as Roboflow or labelImg, and export in YOLOv8 format.
3. Train on your export. YOLO prints the folder of the new `best.pt` at the end:

```
from ultralytics import YOLO
YOLO("models/best.pt").train(data="my_products/data.yaml", epochs=60, imgsz=640)
```

4. Copy the new `best.pt` into `models/` and delete `inventory.db`, so the dashboard loads the new product names.

## Limits

- Choose the right camera view (full shelf, part of a shelf, close-up) on the Record shelf page. A wrong choice gives a wrong count.
- The camera sees only the front items. Items hidden behind others are not counted.
- The model knows product groups (soda, water, juice, milk, chips, coffee), not brands or sizes.
- The test recordings are built from real unseen shelf photos. They are not real mart videos.
- A shortage is a reason to recount. It is not proof of theft.

## Sources

- Dataset: [5K Groceries Dataset](https://github.com/aleksandar-aleksandrov/groceries-object-detection-dataset), based on the
  [Freiburg Groceries Dataset](https://github.com/PhilJd/freiburg_groceries_dataset) (Jund et al., 2016). The dataset page does not state a licence, so ask the authors before any commercial use.
- Starting idea: [Smart Retail Shelf Monitoring with YOLOv8](https://github.com/Sara12-2/Smart_Retail_Shelf_Monitoring_with_YOLOv8) by Sara Manzoor (MIT licence).
- Model: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0 licence).
