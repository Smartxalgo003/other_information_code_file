#!/bin/bash

# AWS Deployment Script for Dhan Trading System
# Prerequisites: AWS CLI configured, Docker installed

# Configuration
AWS_REGION="us-east-1"
ECR_REPO_NAME="dhan-trading-system"
ECS_CLUSTER_NAME="dhan-trading-cluster"
ECS_SERVICE_NAME="dhan-trading-service"
TASK_FAMILY="dhan-trading-task"

# Get AWS Account ID
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
if [ $? -ne 0 ]; then
    echo "❌ Failed to get AWS Account ID. Please check your AWS CLI configuration."
    exit 1
fi

ECR_URI="${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPO_NAME}"

echo "🚀 Starting AWS Deployment..."
echo "AWS Account: ${ACCOUNT_ID}"
echo "Region: ${AWS_REGION}"

# 1. Login to ECR
echo "🔑 Logging into ECR..."
aws ecr get-login-password --region ${AWS_REGION} | docker login --username AWS --password-stdin ${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com
if [ $? -ne 0 ]; then
    echo "❌ ECR Login failed."
    exit 1
fi

# 2. Create ECR Repository if it doesn't exist
echo "📦 Checking ECR Repository..."
aws ecr describe-repositories --repository-names ${ECR_REPO_NAME} --region ${AWS_REGION} > /dev/null 2>&1
if [ $? -ne 0 ]; then
    echo "   Creating repository ${ECR_REPO_NAME}..."
    aws ecr create-repository --repository-name ${ECR_REPO_NAME} --region ${AWS_REGION}
fi

# 3. Build and Push Docker Image
echo "🔨 Building Docker image..."
docker build -t ${ECR_REPO_NAME} .
docker tag ${ECR_REPO_NAME}:latest ${ECR_URI}:latest

echo "⬆️  Pushing image to ECR..."
docker push ${ECR_URI}:latest

# 4. Register ECS Task Definition
echo "📝 Registering Task Definition..."
# Note: You should replace the environment variables below with your actual secrets or use AWS Secrets Manager
TASK_DEF=$(cat <<EOF
{
  "family": "${TASK_FAMILY}",
  "networkMode": "awsvpc",
  "requiresCompatibilities": ["FARGATE"],
  "cpu": "1024",
  "memory": "3072",
  "executionRoleArn": "arn:aws:iam::${ACCOUNT_ID}:role/ecsTaskExecutionRole",
  "containerDefinitions": [
    {
      "name": "dhan-trading-container",
      "image": "${ECR_URI}:latest",
      "essential": true,
      "portMappings": [
        {
          "containerPort": 8080,
          "hostPort": 8080
        }
      ],
      "environment": [
        {"name": "DHAN_CLIENT_ID", "value": "${DHAN_CLIENT_ID}"},
        {"name": "DHAN_ACCESS_TOKEN", "value": "${DHAN_ACCESS_TOKEN}"},
        {"name": "GCP_PROJECT_ID", "value": "${GCP_PROJECT_ID}"},
        {"name": "GDRIVE_FOLDER_ID", "value": "${GDRIVE_FOLDER_ID}"}
      ],
      "logConfiguration": {
        "logDriver": "awslogs",
        "options": {
          "awslogs-group": "/ecs/${TASK_FAMILY}",
          "awslogs-region": "${AWS_REGION}",
          "awslogs-stream-prefix": "ecs"
        }
      }
    }
  ]
}
EOF
)

# Register the task definition
echo "$TASK_DEF" > task_def.json
aws ecs register-task-definition --cli-input-json file://task_def.json --region ${AWS_REGION}
rm task_def.json

# 5. Create/Update ECS Service
echo "🚀 Deploying Service..."
aws ecs describe-services --cluster ${ECS_CLUSTER_NAME} --services ${ECS_SERVICE_NAME} --region ${AWS_REGION} | grep "MISSING" > /dev/null 2>&1
if [ $? -eq 0 ]; then
    # Create Service
    aws ecs create-service \
        --cluster ${ECS_CLUSTER_NAME} \
        --service-name ${ECS_SERVICE_NAME} \
        --task-definition ${TASK_FAMILY} \
        --desired-count 1 \
        --launch-type FARGATE \
        --network-configuration "awsvpcConfiguration={subnets=[subnet-xxxxxx],securityGroups=[sg-xxxxxx],assignPublicIp=ENABLED}" \
        --region ${AWS_REGION}
else
    # Update Service
    aws ecs update-service \
        --cluster ${ECS_CLUSTER_NAME} \
        --service ${ECS_SERVICE_NAME} \
        --task-definition ${TASK_FAMILY} \
        --force-new-deployment \
        --region ${AWS_REGION}
fi

echo "✅ Deployment initiated! Check ECS console for status."
