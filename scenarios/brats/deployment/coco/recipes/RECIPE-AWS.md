# Recipe: CoCo BraTS Deployment on AWS (EKS)

Run the confidential training pipeline on AWS using EKS with CoCo,
Amazon S3 for storage, and CoCo KBS for key management.

## Prerequisites

- AWS account with permissions for EKS, EC2, S3
- [AWS CLI v2](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html) (`aws`)
- [eksctl](https://eksctl.io/)
- `kubectl`, `mc` (MinIO client), `jq`, `curl`, `envsubst`, `cryptsetup`
- Container images pushed to ECR, Docker Hub, or GHCR

## 1. Create EKS Cluster with SEV-SNP Nodes

```bash
aws configure   # set region, access key, secret key

CLUSTER_NAME=depa-coco-eks
REGION=eu-west-1

# Create cluster with SEV-SNP capable instances
eksctl create cluster \
  --name $CLUSTER_NAME \
  --region $REGION \
  --node-type m6a.xlarge \
  --nodes 1

aws eks update-kubeconfig --name $CLUSTER_NAME --region $REGION

# Install CoCo operator
kubectl apply -k github.com/confidential-containers/operator/config/default
```

## 2. Create S3 Buckets

You can use native AWS S3 directly via the MinIO client:

```bash
mc alias set depa https://s3.$REGION.amazonaws.com $AWS_ACCESS_KEY_ID $AWS_SECRET_ACCESS_KEY
```

## 3. Set Environment Variables

```bash
export SCENARIO=brats
export REPO_ROOT="$(git rev-parse --show-toplevel)"
export CONTAINER_REGISTRY=<your-ecr-uri>   # e.g. 123456789.dkr.ecr.eu-west-1.amazonaws.com

export S3_ENDPOINT=https://s3.$REGION.amazonaws.com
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
eksctl delete cluster --name $CLUSTER_NAME --region $REGION
mc rb --force depa/depa-brats-a depa/depa-brats-b depa/depa-brats-c depa/depa-brats-d depa/depa-model depa/depa-output
```
