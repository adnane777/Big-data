# Big Data with Apache Spark: Clinical Trials Analysis and a Game Recommender

Coursework for the **Big Data Tools and Techniques** module of my MSc Data Science at the University of Salford (February–April 2024). Everything runs in PySpark on **Databricks**.

The repo has three notebooks. Two answer the same analysis questions on a clinical trials dataset in two different ways, with **RDDs** and with **DataFrames**. The third builds a **game recommender** with Spark MLlib.

## 1. Clinical trials analysis: RDDs and DataFrames

**Data:** the 2023 clinical trials dataset (483,420 records after cleaning) and a list of pharmaceutical companies.

**Cleaning:** removed the header and trailing delimiters, split the tab-separated rows, and dropped the 2 malformed rows that didn't have 14 fields.

| Question | Result |
|---|---|
| Distinct studies | 481,100 |
| Most common study types | Interventional (371,382), Observational (110,221), Expanded access (928) |
| Top 5 conditions | Healthy (9,731), Breast cancer (7,502), Obesity (6,549), Stroke (4,072), Hypertension (4,020) |
| Top sponsors that aren't pharmaceutical companies | National Cancer Institute (3,410), Assiut University (3,335), Cairo University (3,023) |
| Studies completed each month in 2023 | Highest in June (1,619), lowest in November (909) |

Each answer has a Matplotlib or Seaborn chart. The DataFrame notebook also calculates the duration of each study, and the RDD notebook counts studies by status.

- `Mohammed-Adnan-Englampurath_RDD.ipynb`: `map`, `filter`, `flatMap`, `reduceByKey`, `subtract`, `countByValue`
- `Mohammed-Adnan-Englampurath_Dataframe.ipynb`: a defined schema, `groupBy`, `explode`, joins, `datediff`

**Limitation:** the sponsor question matches company names exactly, so a few pharmaceutical companies (Novartis Pharmaceuticals, for example) still appear in the RDD version's list. Matching on cleaned or partial names would fix that.

## 2. Game recommender with Spark MLlib (ALS)

**Data:** the Steam 200k dataset (200,000 user–game records: purchases, and hours played).

- Gave each game a numeric ID and kept the **play** records (70,489), using hours played as the rating
- Trained an **Alternating Least Squares (ALS)** collaborative-filtering model
- Tuned rank and regularisation with `ParamGridBuilder` and `TrainValidationSplit`. Best model: rank 25, regParam 0.8
- Evaluated with **RMSE** on a held-out test set: **216.6 hours**, down from 223.6 before tuning
- Produced the top 6 game recommendations for every user and a lookup function for a single user
- Tracked runs with MLflow autologging

**What I'd change:** hours played is implicit feedback with a very long tail, which is why the RMSE is so large. ALS's implicit-feedback mode (`implicitPrefs=True`) or a log transform of hours played would suit this data better, together with ranking metrics instead of RMSE.

- `Mohammed-Adnan-Englampurath_ML.ipynb`

## Tech stack

PySpark · Spark SQL and DataFrames · RDDs · MLlib (ALS) · Databricks · MLflow · Matplotlib · Seaborn

## Running it

Import the notebooks into Databricks and upload the source files to `/FileStore/tables/`. The clinical trials and pharma files are zipped, and the notebooks unzip them. The datasets aren't included in this repo.
