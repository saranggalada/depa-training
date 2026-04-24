# Recipe: CoCo BraTS Deployment on Local Machine

Run the full confidential training pipeline on a single machine using
minikube/kind + MinIO + CoCo KBS. No cloud account required.

> Without TEE hardware (AMD SEV-SNP / Intel TDX), CoCo runs in simulation
> mode -- functionally identical but without hardware-rooted attestation.

## Prerequisites

- Docker
- [minikube](https://minikube.sigs.k8s.io/docs/start/) or [kind](https://kind.sigs.k8s.io/)
- [CoCo operator](https://github.com/confidential-containers/operator) installed on the cluster
- [MinIO Client (`mc`)](https://min.io/docs/minio/linux/reference/minio-mc.html)
- `kubectl`, `jq`, `curl`, `envsubst`, `cryptsetup`
- Container images built and pushed to a local registry

## 1. Start Local Kubernetes + MinIO

```bash
# Start minikube (use containerd for CoCo compatibility)
minikube start --container-runtime=containerd --cpus=4 --memory=16g

# Install CoCo operator
kubectl apply -k github.com/confidential-containers/operator/config/default

# Deploy MinIO into the cluster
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

# Port-forward MinIO so mc can reach it from your host
kubectl port-forward svc/minio 9000:9000 &

# Configure mc alias
mc alias set depa http://localhost:9000 minioadmin minioadmin
```

## 2. Set Environment Variables

```bash
export SCENARIO=brats
export REPO_ROOT="$(git rev-parse --show-toplevel)"
export CONTAINER_REGISTRY=localhost:5000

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

## 3. Build and Push Images

```bash
# Start a local registry if not already running
docker run -d -p 5000:5000 --name registry registry:2

cd $REPO_ROOT
docker build -f ci/Dockerfile.train -t $CONTAINER_REGISTRY/depa-training:latest ci/
docker build -f ci/Dockerfile.encfs-coco -t $CONTAINER_REGISTRY/depa-training-encfs-coco:latest .
docker push $CONTAINER_REGISTRY/depa-training:latest
docker push $CONTAINER_REGISTRY/depa-training-encfs-coco:latest
```

## 4. Run the Pipeline

```bash
cd $REPO_ROOT/scenarios/$SCENARIO/deployment/coco

./1-create-storage.sh
./2-deploy-kbs.sh

# Port-forward KBS for key import from host
kubectl port-forward -n coco-tenant svc/kbs 8080:8080 &
export KBS_URL=http://127.0.0.1:8080

./3-import-keys.sh
./4-encrypt-data.sh
./5-upload-encrypted-data.sh

export CONTRACT_SEQ_NO=17
./deploy.sh -c $CONTRACT_SEQ_NO -p ../../config/pipeline_config.json

# Monitor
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
minikube delete   # or: kind delete cluster
```
