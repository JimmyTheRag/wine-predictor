# Jimmy R Najjar 
# Wine Quality Prediction - Parallel Training Script
# CS 643 - Cloud Computing - Programming Assignment 2

import sys
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml import Pipeline

def main():
    #TODO: make 'master' setting configurable later
    spark = SparkSession.builder \
        .appName("Wine Quality Trainer") \
        .master("yarn") \
        .config("spark.executor.memory", "2g") \
        .config("spark.driver.memory", "2g") \
        .getOrCreate()
    
    print("Spark session started.")
    
    if len(sys.argv) < 3:
        print("Expected: spark-submit wine_model.py <train.csv> <valid.csv>")
        sys.exit(1)
    
    train_path = sys.argv[1]
    valid_path = sys.argv[2]
    
    print(f"Reading train data from: {train_path}")
    print(f"Reading validation data from: {valid_path}")
    
    try:
        print(">> Loading datasets...")

        train_df = spark.read.csv(train_path, header=True, inferSchema=True)
        valid_df = spark.read.csv(valid_path, header=True, inferSchema=True)
        
        print("Columns in training set:")
        train_df.printSchema()
        print("Sample training data:")
        train_df.show(5)
        
        print("Preprocessing data...")
        #Just in case 'quality' is not already an int
        train_df = train_df.withColumn("quality", train_df["quality"].cast("int"))
        valid_df = valid_df.withColumn("quality", valid_df["quality"].cast("int"))
        
        features = [col for col in train_df.columns if col != "quality"]
        assembler = VectorAssembler(inputCols=features, outputCol="features")
        
        print("Training models...")

        #Logistic Regression
        logreg = LogisticRegression(featuresCol="features", labelCol="quality", maxIter=10)
        logreg_pipe = Pipeline(stages=[assembler, logreg])
        lr_model = logreg_pipe.fit(train_df)

        lr_preds = lr_model.transform(valid_df)
        evaluator = MulticlassClassificationEvaluator(labelCol="quality", predictionCol="prediction", metricName="f1")
        logreg_f1 = evaluator.evaluate(lr_preds)
        print(f"[LogReg] F1 score = {logreg_f1:.3f}")
        
        #Random Forest
        forest = RandomForestClassifier(featuresCol="features", labelCol="quality", numTrees=10)
        forest_pipe = Pipeline(stages=[assembler, forest])
        rf_model = forest_pipe.fit(train_df)

        rf_preds = rf_model.transform(valid_df)
        forest_f1 = evaluator.evaluate(rf_preds)
        print(f"[Forest] F1 score = {forest_f1:.3f}")
        
        #Pick best model
        best_model = lr_model if logreg_f1 > forest_f1 else rf_model
        best_model_name = "Logistic Regression" if logreg_f1 > forest_f1 else "Random Forest"
        best_f1 = max(logreg_f1, forest_f1)
        
        print(f">> Best model: {best_model_name} with F1 Score: {best_f1:.3f}")
        
        #Save the best model
        model_path = "wine_quality_model"  #TODO: make this a CLI argument later
        best_model.write().overwrite().save(model_path)
        print(f">> Best model saved to '{model_path}'")
    
    except Exception as e:
        print(f"[ERROR] {e}")
        sys.exit(1)
    finally:
        spark.stop()
        print(">> Spark session stopped.")

if __name__ == "__main__":
    main()
