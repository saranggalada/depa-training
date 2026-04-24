# Recipe: CoCo BraTS Deployment on Azure (AKS)

Run the confidential training pipeline on Azure using AKS with CoCo,
Azure Blob (via S3 gateway) or MinIO, and CoCo KBS -- not Azure Key Vault.

## Prerequisites

- Azure subscription with permissions to create AKS clusters
- [Azure CLI](https://learn.microsoft.com/en-us/cli/azure/install-azure-cli) (`az`)
- `kubectl`, `mc` (MinIO client), `jq`, `curl`, `envsubst`, `cryptsetup`
- Container images pushed to any OCI registry (ACR, Docker Hub, GHCR)

## 1. Create AKS Cluster with CoCo

```bash
az login

RESOURCE_GROUP=depa-coco-rg
LOCATION=australiacentral
CLUSTER_NAME=depa-coco-aks

az group create --name $RESOURCE_GROUP --location $LOCATION

# Create AKS cluster with confidential VM node pool (SEV-SNP)
az aks create \
  --resource-group $RESOURCE_GROUP \
  --name $CLUSTER_NAME \
  --node-vm-size Standard_DC4as_v5 \
  --node-count 1 \
  --generate-ssh-keys

az aks get-credentials --resource-group $RESOURCE_GROUP --name $CLUSTER_NAME

# Install CoCo operator
kubectl apply -k github.com/confidential-containers/operator/config/default
```

## 2. Deploy MinIO on AKS (or use any S3-compatible service)

```bash
kubectl apply -f - <<EOF
apiVersion: apps/v1
kind: Deployment
metadata:
  name: minio
spec:
  selector:
    matchLabels: { app: minio }
  template:
    metadata:
      labels: { app: minio }
    spec:
      containers:
      - name: minio
        image: minio/minio:latest
        args: ["server", "/data"]
        ports:
        - containerPort: 9000
---
apiVersion: v1
kind: Service
metadata:
  name: minio
spec:
  selector: { app: minio }
  ports:
  - port: 9000
    targetPort: 9000
EOF

kubectl port-forward svc/minio 9000:9000 &
mc alias set depa http://localhost:9000 minioadmin minioadmin
```

## 3. Set Environment Variables

```bash
export SCENARIO=brats
export REPO_ROOT="$(git rev-parse --show-toplevel)"
export CONTAINER_REGISTRY=<your-acr>.azurecr.io   # or any registry

export S3_ENDPOINT=http://minio.default.svc.cluster.local:9000
export S3_ALIAS=depa
export S3_BRATS_A_BUCKET=brats-a
export S3_BRATS_B_BUCKET=brats-b
export S3_BRATS_C_BUCKET=brats-c
export S3_BRATS_D_BUCKET=brats-d
export S3_MODEL_BUCKET=model
export S3_OUTPUT_BUCKET=output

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
az group delete --yes --name $RESOURCE_GROUP
```
