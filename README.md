# Mall Customer Segmentation

A modular **unsupervised** machine-learning project that groups mall customers
into distinct segments based on their age, annual income and spending score
using K-Means clustering. The original Jupyter notebook prototype has been
refactored into clean, reusable modules with logging and error handling, a
command-line training pipeline, and an interactive
[Streamlit](https://streamlit.io/) web app.

> Part of the CST2216 Individual Term Project — modularising and deploying ML code.

---

## Project Goal

Segment customers into meaningful groups so the mall can target marketing
effectively. Because this is unsupervised learning, there is no accuracy target;
the number of clusters is chosen using the **Elbow method (WCSS)** and the
**Silhouette score**, both of which support **k = 6** on the three-feature set.

The six discovered segments include high-income/high-spenders ("target
customers"), high-income/low-spenders, low-income/high-spenders, and more.

---

## Project Structure

```
mall-customer-segmentation/
├── app.py                  # Streamlit web app
├── train.py                # Training pipeline entry point
├── requirements.txt        # Python dependencies
├── README.md
├── data/
│   └── mall_customers.csv  # Dataset (200 customers)
├── models/
│   └── segmentation_model.pkl   # Saved model artifact (created by train.py)
├── logs/
│   └── app.log             # Runtime logs (created automatically)
└── src/
    ├── __init__.py
    ├── config.py           # Paths, features, clustering settings
    ├── logger.py           # Centralised logging setup
    ├── data_loader.py      # CSV loading with validation
    ├── preprocessing.py    # Feature selection + standardisation
    ├── model.py            # Train K-Means, profile segments, predict
    └── evaluation.py       # Elbow (WCSS) + Silhouette analysis
```

---

## Setup

1. Clone the repository and enter it:

   ```bash
   git clone <your-repo-url>
   cd mall-customer-segmentation
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

### Train the model

```bash
python train.py                 # k from config (6)
python train.py --auto-k        # choose k automatically via silhouette
python train.py --clusters 5    # override k
```

Training scales the features, runs the Elbow and Silhouette analyses (logged for
each k), fits the final K-Means model, profiles every segment, and saves a
self-contained artifact to `models/segmentation_model.pkl`.

### Run the web app

```bash
streamlit run app.py
```

Enter a customer's age, income and spending score. The app shows their segment,
the segment's profile, and a scatter plot of all customers coloured by segment
with the entered customer highlighted.

---

## How It Works

1. **Load** — `data_loader.py` reads `mall_customers.csv` and validates it.
2. **Preprocess** — `preprocessing.py` standardises the features so the
   distance-based K-Means treats them fairly.
3. **Choose k** — `evaluation.py` computes WCSS (Elbow) and Silhouette scores
   across a range of cluster counts.
4. **Train & profile** — `model.py` fits K-Means and summarises each cluster
   into a human-readable segment label.
5. **Persist** — the scaler, model and profiles are bundled into one artifact.

---

## Deployment (Streamlit Cloud)

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **Create app**, select the repository, the `main` branch, and `app.py`.
4. Deploy. Streamlit Cloud installs `requirements.txt` automatically.

---

## Dependencies

- pandas
- numpy
- scikit-learn
- streamlit
- altair

See `requirements.txt` for versions.
