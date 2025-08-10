# Jimmy R Najjar 
# Wine Quality Prediction - Prediction Application
# CS 643 - Cloud Computing - Programming Assignment 2

import sys
import os
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

def main():
    #Expecting test CSV as an argument
    if len(sys.argv) != 2:
        print("Usage: spark-submit wine_quality_prediction.py <test_file_path>")
        sys.exit(1)
    
    test_path = sys.argv[1]

    if not os.path.exists(test_path):
        print(f"[ERROR] Test file '{test_path}' not found.")
        sys.exit(1)

    print(f">> Using test file: {test_path}")

    #TODO: make model path configurable via CLI or config
    model_path = "wine_quality_model"
    if not os.path.exists(model_path):
        print(f"[ERROR] Model directory '{model_path}' does not exist.")
        print("Please make sure to run the training script first.")
        sys.exit(1)

    #Start Spark session
    spark = SparkSession.builder \
        .appName("Wine Quality Prediction") \
        .config("spark.executor.memory", "2g") \
        .getOrCreate()
    
    print(">> Spark session initialized.")

    try:
        print(f"Loading trained model from: {model_path}")
        model = PipelineModel.load(model_path)

        print(f"Loading test dataset...")
        test_df = spark.read.csv(test_path, header=True, inferSchema=True)

        print("Casting 'quality' column to integer.")
        test_df = test_df.withColumn("quality", test_df["quality"].cast("int"))

        print("Test DataFrame schema:")
        test_df.printSchema()

        print("Sample test data:")
        test_df.show(5)

        print("Running predictions...")
        predictions = model.transform(test_df)

        print("Sample predictions:")
        predictions.select("quality", "prediction").show(10)

        #Evaluate using F1 score
        evaluator = MulticlassClassificationEvaluator(
            labelCol="quality",
            predictionCol="prediction",
            metricName="f1"
        )
        f1_score = evaluator.evaluate(predictions)

        print("=" * 50)
        print(f"F1 Score on Test Set: {f1_score:.3f}")
        print("=" * 50)

    except Exception as e:
        print(f"[EXCEPTION] {e}")
        sys.exit(1)

    finally:
        spark.stop()
        print("Spark session stopped.")

if __name__ == "__main__":
    main()