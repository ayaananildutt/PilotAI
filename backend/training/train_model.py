import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# Adjust paths
# current file: backend/training/train_model.py
# data dir: backend/data/
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DATA_FILE = os.path.join(DATA_DIR, "cumulative.csv")
MODEL_FILE = os.path.join(DATA_DIR, "JWST.pkl")

#______________________________________________________________________________________________
def agent_final_decision(model_prediction, row_data):

    if model_prediction == 1:
        return "ACTION: Queue for secondary verification."

    if model_prediction == 2:

        if row_data['koi_fpflag_co'] == 1:
            return "VETOED: High signal, but possible background interference (Centroid Offset)."
        if row_data['koi_fpflag_ss'] == 1:
            return "VETOED: Signal likely caused by a Binary Star, not a planet."
        return "CONFIRMED: Target is safe and high-value. Proceeding to Ephemeris."
    return "SKIPPED: Target does not meet signal threshold."
#______________________________________________________________________________________________

def train():
    if not os.path.exists(DATA_FILE):
        print(f"Error: Data file not found at {DATA_FILE}")
        return

    print(f"Loading data from {DATA_FILE}...")
    try:
        file = pd.read_csv(DATA_FILE)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return

    dataframe = pd.DataFrame(file)
    df = dataframe.copy()

    cols_to_drop = [col for col in df.columns if col.endswith('_err1') or col.endswith('_err2')]
    cols_to_drop.extend(['rowid', 'kepid', 'koi_tce_delivname', 'koi_tce_plnt_num', 'koi_score', 'koi_pdisposition'])
    
    # Check if columns exist before dropping to avoid errors if run multiple times or on different data
    cols_to_drop = [c for c in cols_to_drop if c in df.columns]

    df_master = df.drop(columns=cols_to_drop).dropna(subset=['koi_prad', 'koi_teq', 'koi_srad'])

    df_master['signal_strength'] = (df_master['koi_prad'] * df_master['koi_teq']) / (df_master['koi_srad'])
    
    try:
        df_master['atmos_feasibility'] = pd.qcut(df_master['signal_strength'], 3, labels=[0, 1, 2])
    except ValueError as e:
        print(f"Error in qcut: {e}. Check if signal_strength has unique values.")
        return

    drop_for_training = ['kepoi_name', 'kepler_name', 'ra', 'dec', 'koi_time0bk', 'koi_disposition', 'signal_strength']
    drop_for_training = [c for c in drop_for_training if c in df_master.columns]
    
    training_df = df_master.drop(columns=drop_for_training)

    X = training_df.drop(columns=['atmos_feasibility'])
    y = training_df['atmos_feasibility']

    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=200,
        max_depth=15,
        class_weight='balanced',
        random_state=42)
    model.fit(X, y)
    
    print(f"Saving model to {MODEL_FILE}...")
    joblib.dump(model, MODEL_FILE)
    print("Training complete.")

if __name__ == "__main__":
    train()
