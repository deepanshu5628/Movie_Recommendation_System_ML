import logging
import os
import joblib
import pandas as pd
import numpy as np 
import scipy
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity  
import yaml
logger=logging.getLogger("model")
logger.setLevel("DEBUG")

console_logger=logging.StreamHandler()
console_logger.setLevel("DEBUG")

folder_path="logs"
os.makedirs(folder_path,exist_ok=True)
file_logger=logging.FileHandler(os.path.join(folder_path,"model.log"))
file_logger.setLevel("DEBUG")

formatter=logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
console_logger.setFormatter(formatter)
file_logger.setFormatter(formatter)

logger.addHandler(console_logger)
logger.addHandler(file_logger)

def load_yaml(file_path:str):
    try:
        with open(file_path,"r") as file:
            params= yaml.safe_load(file)
            logger.debug('params has been loadded successfylly')
            return params
    except Exception as e:
        logger.error("error in loading yaml file",exc_info=True)
        raise e

def load_data(file_path:str)->pd.DataFrame:
    try:
        df=pd.read_csv(file_path)
        df=df.dropna()
        logger.debug("data loaded successfully")
        return df
    except Exception as e :
        logger.error("error in loading data")
        raise

def perfrom_tokenization(df:pd.DataFrame,istfidf:bool,max_featuress:int):
    """this takes 2 input dataframe , tfidf==True,bew==False"""
    try:
        if istfidf:
            vectorizor=TfidfVectorizer(max_features=max_featuress)
        else:
            vectorizor=CountVectorizer(max_features=max_featuress)
        vectors=vectorizor.fit_transform(df["overview"])
        logger.debug("tfider vectorization technique is applied")
        return vectorizor,vectors
    except Exception as e:
        logger.error("error in the perform_tokenzation",exc_info=True)
        raise

def save_artifact(vectorizor,vectors,file_path)->None:
    """save the vectors and fitted vectorizer to disk"""
    try:
        os.makedirs(file_path,exist_ok=True)
        joblib.dump(vectorizor,os.path.join(file_path,"vectorizor.joblib"))
        joblib.dump(vectors,os.path.join(file_path,"vectors.joblib"))
        logger.debug("vectors and vectorizer saved successfully")
    except Exception as e:
        logger.error("error in the save_artifact")
        raise

def main():
    try:
        logger.info("Feature enginerring started")
        params=load_yaml("params.yaml")["model"]
        df=load_data(params["input_path"])
        vectorizor,vectors=perfrom_tokenization(df,params["isTFIDF"],params["max_features"])
        save_artifact(vectorizor,vectors,params["folder_name"])
        logger.info("Feature enginerring ended")
    except Exception as e:
        logger.critical("error in model.py")

if __name__=="__main__":
    main()