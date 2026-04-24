# Recipe: CoCo BraTS Deployment on GCP (GKE)

Run the confidential training pipeline on GCP using GKE with CoCo,
Google Cloud Storage (via S3 interop) for storage, and CoCo KBS.

## Prerequisites

- GCP project with billing enabled
- [gcloud CLI](https://cloud.google.com/sdk/docs/install) (`gcloud`)
- `kubectl`, `mc` (MinIO client), `jq`, `curl`, `envsubst`, `cryptsetup`
- Container images pushed to Artifact Registry, Docker Hub, or GHCR

## 1. Create GKE Cluster with Confidential Nodes

```bash
gcloud auth login
gcloud config set project <your-project-id>

CLUSTER_NAME=depa-coco-gke
REGION=europe-west4
ZONE=${REGION}-a

# Create cluster with confidential nodes (AMD SEV)
gcloud container clusters create $CLUSTER_NAME \
  --zone $ZONE \
  --machine-type n2d-standard-4 \
  --enable-confidential-nodes \
  --num-nodes 1

gcloud container clusters get-credentials $CLUSTER_NAME --zone $ZONE

# Install CoCo operator
kubectl apply -k github.com/confidential-containers/operator/config/default
```

## 2. Set Up GCS with S3-Compatible Access

GCS supports S3 interoperability. Generate HMAC keys:

```bash
gsutil hmac create <your-service-account>@<project>.iam.gserviceaccount.com
# Note the access_id and secret

mc alias set depa https://storage.googleapis.com <ACCESS_ID> <SECRET>
```

## 3. Set Environment Variables

```bash
export SCENARIO=brats
export REPO_ROOT="$(git rev-parse --show-toplevel)"
export CONTAINER_REGISTRY=<region>-docker.pkg.dev/<project>/<repo>

export S3_ENDPOINT=https://storage.googleapis.com
export S3_ALIAS=depa
export S3_BRATS_A_BUCKET=depa-brats-a
export S3_BRATS_B_BUCKET=depa-brats-b
export S3_BRATS_C_BUCKET=depa-brats-c
export S3_BRATS_D_BUCKET=depa-brats-d
export S3_MODEL_BUCKET=depa-model
export S3_OUTPUT_BUCKET=depa-output

export KBS_URL=http://kbs.coco-tenant.svc.cluster.local:8080
export CONTRACT_SERVICE_URL=https://your-contract-service:8000
```

## 4. Run the Pipeline

```bash
cd $REPO_ROOT/scenarios/$SCENARIO/deployment/coco

./1-create-storage.sh
./2-deploy-kbs.sh

kubectl port-forward -n coco-tenant svc/kbs 8080:8080 &
export KBS_URL=http://127.0.0.1:8080

./3-import-keys.sh
./4-encrypt-data.sh
./5-upload-encrypted-data.sh

export CONTRACT_SEQ_NO=17
./deploy.sh -c $CONTRACT_SEQ_NO -p ../../config/pipeline_config.json

kubectl logs depa-training-brats -c depa-training -f
```

## 5. Retrieve Results

```bash
./6-download-decrypt-model.sh
ls $REPO_ROOT/scenarios/$SCENARIO/modeller/output/
```

## Clean-up

```bash
kubectl delete pod depa-training-brats
kubectl delete namespace coco-tenant
gcloud container clusters delete $CLUSTER_NAME --zone $ZONE --quiet
mc rb --force depa/depa-brats-a depa/depa-brats-b depa/depa-brats-c depa/depa-brats-d depa/depa-model depa/depa-output
```
