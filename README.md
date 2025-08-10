Jimmy R Najjar 
CS643 Cloud Computing
August 9th 2025
Programming Assignment 2  - Wine Quality Prediction with Apache Spark

Project Structure

- `wine_quality_training.py`: Script for training the model in parallel on multiple EC2 instances
- `wine_quality_prediction.py`: Script for making predictions on a single EC2 instance
- `Dockerfile`: Docker configuration for containerizing the prediction application

Requirements

- Apache Spark 3.x
- Python 3.7+
- AWS EC2 instances (4 instances for training)
- Docker (for containerized prediction)
- Required Python packages: pyspark, numpy, pandas

Setup 

- Setting up EC2 Instances

1. Launch 4 EC2 instances with Ubuntu 20.04 (or later)
   - Recommended instance type: at least t2.large
   - Use the same security group for all instances
   - Make sure to allow SSH (port 22) and Spark communication ports (7077, 8080, etc.)

2. Install Java on all instances:
   ```bash
   sudo apt update
   sudo apt install -y openjdk-11-jdk
   ```

3. Install Python and required packages on all instances:
   ```bash
   sudo apt install -y python3 python3-pip
   pip3 install pyspark numpy pandas
   ```

4. Download and set up Apache Spark on all instances:
   ```bash
   wget https://downloads.apache.org/spark/spark-3.3.0/spark-3.3.0-bin-hadoop3.tgz
   tar -xvzf spark-3.3.0-bin-hadoop3.tgz
   sudo mv spark-3.3.0-bin-hadoop3 /opt/spark
   ```

5. Set up environment variables on all instances:
   ```bash
   echo 'export SPARK_HOME=/opt/spark' >> ~/.bashrc
   echo 'export PATH=$PATH:$SPARK_HOME/bin:$SPARK_HOME/sbin' >> ~/.bashrc
   echo 'export PYSPARK_PYTHON=python3' >> ~/.bashrc
   source ~/.bashrc
   ```

- Setting up Spark Cluster

1. On the master node, start the Spark master:
   ```bash
   start-master.sh
   ```

2. Note the Spark master URL (e.g., `spark://master-private-ip:7077`)

3. On each worker node, start the Spark worker:
   ```bash
   start-worker.sh spark://master-private-ip:7077
   ```

4. Verify the cluster setup by accessing the Spark Web UI at `http://master-public-ip:8080`


- Preparing the Data

1. Upload the training and validation datasets to the master node:
   ```bash
   scp -i your-key.pem TrainingDataset.csv ubuntu@master-public-ip:~/
   scp -i your-key.pem ValidationDataset.csv ubuntu@master-public-ip:~/
   ```

Running the Application

- Training the Model in Parallel

1. Upload the training script to the master node:
   ```bash
   scp -i your-key.pem wine_quality_training.py ubuntu@master-public-ip:~/
   ```

2. Run the training script on the Spark cluster:
   ```bash
   spark-submit --master spark://master-private-ip:7077 \
                --deploy-mode cluster \
                --num-executors 4 \
                --executor-cores 2 \
                --executor-memory 2G \
                wine_quality_training.py \
                TrainingDataset.csv ValidationDataset.csv
   ```
3. The trained model will be saved to the `wine_quality_model` directory

- Running the Prediction Application (Without Docker)

1. Upload the prediction script and test dataset to the prediction instance:
   ```bash
   scp -i your-key.pem wine_quality_prediction.py ubuntu@prediction-instance-public-ip:~/
   scp -i your-key.pem ValidationDataset.csv ubuntu@prediction-instance-public-ip:~/
   ```

2. Copy the trained model to the prediction instance:
   ```bash
   scp -r -i your-key.pem wine_quality_model ubuntu@prediction-instance-public-ip:~/
   ```

3. Run the prediction script:
   ```bash
   spark-submit --master local[*] wine_quality_prediction.py ValidationDataset.csv
   ```

- Running the Prediction Application (With Docker)

1. Build the Docker image:
   ```bash
   docker build -t wine-predictor .
   ```

2. Run the Docker container:
   ```bash
   docker run -v $(pwd)/wine_quality_model:/app/wine_quality_model \
              -v $(pwd)/ValidationDataset.csv:/data/ValidationDataset.csv \
              wine-predictor /data/ValidationDataset.csv
   ```

- Docker Hub

The Docker image is available on Docker Hub:
```bash
docker pull ragnaros97/wine-predictor
docker run -v /path/to/model:/app/wine_quality_model \
           -v /path/to/test/file.csv:/data/test.csv \
           ragnaros97/wine-predictor /data/test.csv
```

- GitHub Repository

### The complete code is available on GitHub: [https://github.com/JimmyTheRag/wine-predictor]