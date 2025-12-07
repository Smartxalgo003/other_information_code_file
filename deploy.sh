#!/bin/bash

# Set variables
PROJECT_ID="your-gcp-project-id"
SERVICE_NAME="dhan-trading-system"
REGION="us-central1"
IMAGE_NAME="gcr.io/$PROJECT_ID/$SERVICE_NAME"

# Build and push Docker image
echo "Building Docker image..."
docker build -t $IMAGE_NAME .
docker push $IMAGE_NAME

# Deploy to Cloud Run
echo "Deploying to Cloud Run..."
gcloud run deploy $SERVICE_NAME \
    --image $IMAGE_NAME \
    --platform managed \
    --region $REGION \
    --allow-unauthenticated \
    --memory 4Gi \
    --cpu 2 \
    --timeout 3600 \
    --concurrency 1 \
    --min-instances 1 \
    --max-instances 10 \
    --set-env-vars="DHAN_CLIENT_ID=$DHAN_CLIENT_ID" \
    --set-env-vars="DHAN_ACCESS_TOKEN=$DHAN_ACCESS_TOKEN" \
    --set-env-vars="GCP_PROJECT_ID=$PROJECT_ID" \
    --set-env-vars="GDRIVE_FOLDER_ID=$GDRIVE_FOLDER_ID" \
    --set-env-vars="MLFLOW_TRACKING_URI=$MLFLOW_TRACKING_URI" \
    --set-env-vars="WANDB_API_KEY=$WANDB_API_KEY"

echo "Deployment complete!"
