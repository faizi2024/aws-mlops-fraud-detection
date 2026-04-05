import argparse
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

def train():
    print("Starting training job...")

    # 1. Parse arguments (hyperparameters passed from SageMaker)
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_estimators', type=int, default=100)
    parser.add_argument('--max_depth', type=int, default=10)
    
    # SageMaker specific arguments
    # These environment variables are set automatically by SageMaker
    parser.add_argument('--model-dir', type=str, default=os.environ.get('SM_MODEL_DIR'))
    parser.add_argument('--train', type=str, default=os.environ.get('SM_CHANNEL_TRAINING'))
    
    args, _ = parser.parse_known_args()

    # 2. Load Data
    # SageMaker mounts the S3 bucket to the container at this path
    print(f"Reading data from {args.train}")
    train_file = os.path.join(args.train, "creditcard.csv")
    
    # Assuming the dataset has a 'Class' column (0=Legit, 1=Fraud)
    df = pd.read_csv(train_file)
    X = df.drop('Class', axis=1)
    y = df['Class']

    # 3. Train Model
    print(f"Training with n_estimators={args.n_estimators} and max_depth={args.max_depth}")
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=42
    )
    model.fit(X, y)

    # 4. Save the Model
    # Anything saved to this directory gets uploaded to S3 by SageMaker
    model_path = os.path.join(args.model_dir, "model.joblib")
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")

if __name__ == '__main__':
    train()