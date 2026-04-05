import boto3
import sagemaker
from sagemaker.estimator import Estimator

print("Configuring SageMaker Training Job...")

# 1. Configuration 
account_id = '699938054898'
region = 'eu-north-1'
bucket = 'mlops-fraud-data-12345' # Make sure this is your actual bucket name

image_uri = f'{account_id}.dkr.ecr.{region}.amazonaws.com/fraud_detection:latest'
role = f'arn:aws:iam::{account_id}:role/SageMaker-MLOps-Role'

# 2. Force AWS to use the eu-north-1 region
boto_session = boto3.Session(region_name=region)
sagemaker_session = sagemaker.Session(boto_session=boto_session)

# 3. Define the Estimator 
estimator = Estimator(
    image_uri=image_uri,
    role=role,
    instance_count=1,
    instance_type='ml.m5.large', 
    output_path=f's3://{bucket}/models',
    base_job_name='fraud-detection',
    sagemaker_session=sagemaker_session # <--- Tells SageMaker to stay in Stockholm
)

# 4. Start the Training Job
print("Launching training job in AWS...")
estimator.fit({'training': f's3://{bucket}/data/'})