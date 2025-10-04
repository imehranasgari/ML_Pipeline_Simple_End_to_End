import pandas as pd
import yaml
import pickle
import mlflow
from sklearn.metrics import accuracy_score
import os
from urllib.parse import urlparse

os.environ["MLFLOW_TRACKING_URI"]="https://dagshub.com/imehranasgari/ML_Pipeline_Simple_End_to_End.mlflow"
os.environ["MLFLOW_TRACKING_USERNAME"]="imehranasgari"
os.environ["MLFLOW_TRACKING_PASSWORD"]="0c70dbe09e5528d9cf15975dd9d5db7cb81a0a3c"

# load parameters from params.yaml
params = yaml.safe_load(open("params.yaml"))["train"]

def evaluate(data_path,model_path):
    data=pd.read_csv(data_path)
    X=data.drop(columns=["Outcome"])
    Y=data["Outcome"]

    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])

    # load model from disk
    model = pickle.load(open(model_path, "rb"))
    prediction = model.predict(X)
    accuracy = accuracy_score(Y,prediction)

    # log metrics to mlflow
    mlflow.log_metric("Accuracy:",accuracy)
    print(f"Model Accuracy {accuracy}")

if __name__=="__main__":
    evaluate(params["data"],params["model"])