# Use a base image with Java and Python pre-installed
FROM fokkodriesprong/docker-pyspark

#Set working directory
WORKDIR /app

#Install required Python packages
RUN apt-get update \
 && apt-get install -y python3 python3-pip \
 && rm -rf /var/lib/apt/lists/*

#Copy the prediction script and model
COPY wine_quality_prediction.py /app/
# Note: The model directory will be mounted at runtime

#Set environment variables
ENV PYSPARK_PYTHON=python3
ENV PYSPARK_DRIVER_PYTHON=python3

#Create a directory for input data
RUN mkdir -p /data

#Create an entrypoint script to handle the input file path
RUN echo '#!/bin/bash\n\
if [ "$#" -ne 1 ]; then\n\
    echo "Usage: docker run [options] <image> <test_file_path>"\n\
    exit 1\n\
fi\n\
\n\
TEST_FILE=$1\n\
\n\
#Run the prediction script\n\
spark-submit --master local[*] /app/wine_quality_prediction.py $TEST_FILE\n' > /app/entrypoint.sh

#Make the entrypoint script executable
RUN chmod +x /app/entrypoint.sh

#Set the entrypoint
ENTRYPOINT ["/app/entrypoint.sh"]