import pandas as pd
import yaml
import pickle
import mlflow
from mlflow.models import infer_signature
import os

from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split,GridSearchCV

from urllib.parse import urlparse


os.environ["MLFLOW_TRACKING_URI"]="https://dagshub.com/imehranasgari/ML_Pipeline_Simple_End_to_End.mlflow"
os.environ["MLFLOW_TRACKING_USERNAME"]="imehranasgari"
os.environ["MLFLOW_TRACKING_PASSWORD"]="0c70dbe09e5528d9cf15975dd9d5db7cb81a0a3c"


def hyperparameters (X_train,Y_train,params_grid):
    rf=RandomForestClassifier()
    grid=GridSearchCV(estimator=rf,param_grid=params_grid,verbose=2,cv=4,n_jobs=-1)
    grid.fit(X_train,Y_train)
    return grid

## Load the parameters from params.yaml
params=yaml.safe_load(open("params.yaml"))["train"]


def train(data_path,model_path,random_state,n_estimators,max_depth):
    data=pd.read_csv(data_path)

    X=data.drop(columns=["Outcome"])
    Y=data["Outcome"]
    
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])

    ## start the MLFLOW run
    with mlflow.start_run():
        # #split the dataset into training and test sets
        X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.2,random_state=random_state)
        signature = infer_signature(X_train,Y_train)

        ## Define hyperparameter grid
        params={
            "n_estimators":[100,200],
            "max_depth":[5,10,None],
            "min_samples_leaf":[1,2],
            "min_samples_split":[2,5]
        }

        # Perform hyperparameter tuning
        gridsearch=hyperparameters(X_train,Y_train,params)

        ## get the best model
        best_model=gridsearch.best_estimator_

        ## predict and evaluate the model
        Y_pred=best_model.predict(X_test)
        accuracy_s=accuracy_score(Y_test,Y_pred)
        print(f"accuracy score:{accuracy_s}")

        ## Log additional metrics \
        mlflow.log_metric("accuracy:",accuracy_s)
        mlflow.log_param("n_estimators:",gridsearch.best_params_["n_estimators"])
        mlflow.log_param("max_depth:",gridsearch.best_params_["max_depth"])
        mlflow.log_param("min_samples_leaf:",gridsearch.best_params_["min_samples_leaf"])
        mlflow.log_param("min_samples_split:",gridsearch.best_params_["min_samples_split"])

        # log the confusion_matrix and classification_report
        cm=confusion_matrix(Y_test,Y_pred)
        cr=classification_report(Y_test,Y_pred)
        mlflow.log_text(str(cm),"confusion_matrix.txt")
        mlflow.log_text(str(cr),"classification_report.txt")

        tracking_url_type_store = urlparse(mlflow.get_tracking_uri()).scheme

        if tracking_url_type_store != "file":
            mlflow.sklearn.log_model(sk_model=best_model,artifact_path="model",registered_model_name="best model",input_example=X_test)
        else:
            mlflow.sklearn.log_model(sk_model=best_model,artifact_path="model",signature=signature,input_example=X_test)

        # create directory to save the model
        os.makedirs(os.path.dirname(model_path),exist_ok=True)
        filename=model_path
        pickle.dump(best_model,open(filename,"wb"))

        print(f"model saved to {model_path}")

if __name__=="__main__":
    train(params["data"],params["model"],params["random_state"],params["n_estimators"],params["max_depth"])