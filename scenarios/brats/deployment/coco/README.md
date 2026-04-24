# DEPA Training - CoCo Cloud-Agnostic Deployment (BraTS Scenario)

This directory contains deployment scripts for running the BraTS training scenario using the
[CNCF Confidential Containers (CoCo)](https://github.com/confidential-containers) project,
replacing Azure-specific services with open-source, cloud-agnostic alternatives.

## Architecture Overview

| Component | Azure Deployment | CoCo Deployment |
|-----------|-----------------|-----------------|
| Confidential Compute | Azure Container Instances (Confidential SKU) | Kubernetes + Kata Containers (`kata-cc` runtime) |
| Key Management | Azure Key Vault / Managed HSM | CoCo Key Broker Service (Trustee) |
| Attestation | Azure MAA (Microsoft Azure Attestation) | CoCo Attestation Service (built into Trustee) |
| Object Storage | Azure Blob Storage | Any S3-compatible storage (MinIO, AWS S3, etc.) |
| Container Registry | Azure Container Registry | Any OCI-compliant registry |
| Policy Generation | `az confcom acipolicygen` | Kata agent policy / CoCo policy tooling |

## Quick-Start Recipes

End-to-end copy-paste guides for each deployment target:

| Target | Recipe | TEE Hardware | Storage |
|--------|--------|-------------|---------|
| **Local machine** | [RECIPE-LOCAL.md](recipes/RECIPE-LOCAL.md) | Optional (simulation mode) | MinIO on minikube |
| **Azure (AKS)** | [RECIPE-AZURE.md](recipes/RECIPE-AZURE.md) | SEV-SNP (DCasv5) | MinIO on AKS or Azure Blob |
| **AWS (EKS)** | [RECIPE-AWS.md](recipes/RECIPE-AWS.md) | SEV-SNP (m6a) | Amazon S3 |
| **GCP (GKE)** | [RECIPE-GCP.md](recipes/RECIPE-GCP.md) | AMD SEV (n2d) | GCS via S3 interop |

## Prerequisites

1. **Kubernetes cluster with CoCo operator installed**
   - Provides the `kata-cc` RuntimeClass
   - Install via: https://github.com/confidential-containers/operator
   - Nodes must have TEE-capable hardware (AMD SEV-SNP or Intel TDX)

2. **S3-compatible object storage**
   - MinIO (self-hosted), AWS S3, or any S3-compatible service
   - Install the [MinIO Client (`mc`)](https://min.io/docs/minio/linux/reference/minio-mc.html) locally

3. **CoCo Trustee (KBS)**
   - Deployed by `2-deploy-kbs.sh`, or pre-deployed in your cluster
   - Source: https://github.com/confidential-containers/trustee

4. **`kbs-client` binary**
   - Built from [CoCo guest-components](https://github.com/confidential-containers/guest-components)
   - Place at `external/confidential-containers/bin/kbs-client`

5. **Container images built and pushed**
   - `depa-training:latest` (unchanged from Azure)
   - `depa-training-encfs-coco:latest` (built from `ci/Dockerfile.encfs-coco`)

6. **Tools**: `kubectl`, `jq`, `curl`, `envsubst`, `cryptsetup`

## Environment Variables

```bash
export SCENARIO=brats
export REPO_ROOT="$(git rev-parse --show-toplevel)"
export CONTAINER_REGISTRY=<your-registry>          # e.g. ghcr.io/myorg

# S3 Storage
export S3_ENDPOINT=http://minio.example.com:9000    # S3-compatible endpoint
export S3_ALIAS=depa                                 # mc alias name
export S3_BRATS_A_BUCKET=bratsabucket
export S3_BRATS_B_BUCKET=bratsbbucket
export S3_BRATS_C_BUCKET=bratscbucket
export S3_BRATS_D_BUCKET=bratsdbucket
export S3_MODEL_BUCKET=modelbucket
export S3_OUTPUT_BUCKET=outputbucket

# KBS
export KBS_URL=http://kbs.coco-tenant.svc.cluster.local:8080

# Contract Service
export CONTRACT_SERVICE_URL=https://your-contract-service:8000
```

## End-to-End Deployment Steps

The flow mirrors the Azure deployment, with each script replacing its Azure counterpart:

### 1. Create Storage Buckets

```bash
cd scenarios/$SCENARIO/deployment/coco
./1-create-storage.sh
```

Creates S3 buckets for each data partition, the base model, and training output.

### 2. Deploy the Key Broker Service

```bash
./2-deploy-kbs.sh
```

Deploys CoCo Trustee (KBS + Attestation Service) into the Kubernetes cluster.
The KBS stores encryption keys and only releases them to attested TEE workloads.

### 3. Import Encryption Keys

```bash
./3-import-keys.sh
```

Generates (or imports existing) symmetric encryption keys and provisions them into KBS
via its REST API. Keys are stored at paths like `kbs:///default/keys/BRATSAFilesystemEncryptionKey`.

### 4. Encrypt Data

```bash
./4-encrypt-data.sh
```

Creates LUKS2-encrypted filesystem images from the preprocessed data.
This step is identical to the Azure deployment (LUKS is cloud-agnostic).

### 5. Upload Encrypted Data

```bash
./5-upload-encrypted-data.sh
```

Uploads encrypted `.img` files to S3 buckets.

### 6. Deploy the Confidential Training Pod

```bash
export CONTRACT_SEQ_NO=17
./deploy.sh -c $CONTRACT_SEQ_NO -p ../../config/pipeline_config.json
```

This script:
- Fetches contract service parameters
- Generates the encrypted filesystem configuration (S3 URLs + KBS resource URIs)
- Renders the Kubernetes Pod manifest from `pod-template.yaml`
- Deploys a Pod with `runtimeClassName: kata-cc` containing:
  - `depa-training`: the training container (waits for pipeline config, runs `pytrain`)
  - `encrypted-storage-sidecar`: downloads encrypted images from S3, retrieves keys from KBS via attestation, LUKS-mounts them, then writes pipeline config

Monitor training:

```bash
kubectl logs depa-training-brats -c depa-training -f
```

### 7. Download and Decrypt the Trained Model

```bash
./6-download-decrypt-model.sh
```

Downloads the output image from S3 and decrypts it locally using the output key.

## How It Works (Runtime Flow)

1. Kubernetes schedules the Pod on a TEE-capable node with the `kata-cc` runtime
2. The encrypted-storage-sidecar starts inside the confidential VM:
   a. Retrieves and validates the contract from the contract service
   b. Combines filesystem config + pipeline config and checks OPA policy
   c. Downloads encrypted `.img` files from S3
   d. Contacts KBS with TEE attestation evidence to obtain decryption keys
   e. LUKS-opens each image and mounts it at `/mnt/remote/*`
   f. Writes `pipeline_config.json` to the shared volume
3. The training container detects `pipeline_config.json` and runs `pytrain`
4. Training output is written to the mounted (read-write) output filesystem
5. After the pod completes, the encrypted output can be downloaded and decrypted

## Contract Schema

The CoCo contract (`contract/contract-coco.json`) uses `key.type: "kbs"` instead of `"azure"`:

```json
{
  "key": {
    "type": "kbs",
    "properties": {
      "kid": "BRATSAFilesystemEncryptionKey",
      "resource_uri": "kbs:///default/keys/BRATSAFilesystemEncryptionKey"
    }
  }
}
```

## Differences from Azure Deployment

| Aspect | Azure | CoCo |
|--------|-------|------|
| `3-import-keys.sh` | Uses `importkey` Go tool with MAA claims | Uses `curl` to KBS REST API |
| `deploy.sh` | ARM template + `az deployment group create` | K8s Pod manifest + `kubectl apply` |
| Encrypted FS config | `azure_filesystems` with AKV endpoints | `filesystems` with KBS resource URIs |
| Sidecar binary | `remotefs` + `azmount` + SNP report | `kbs-client` + `curl`/`mc` + `cryptsetup` |
| Attestation | Azure MAA (SNP report -> MAA token -> AKV) | CoCo KBS (SNP/TDX evidence -> KBS key release) |
| Policy (OPA) | `input.azure_filesystems`, `akv.endpoint` | `input.filesystems`, `kbs.resource_uri` |
