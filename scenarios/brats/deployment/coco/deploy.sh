#!/bin/bash

set -e

while getopts ":c:p:" options; do
    case $options in
        c)contract=$OPTARG;;
        p)pipelineConfiguration=$OPTARG;;
    esac
done

if [[ -z "${contract}" ]]; then
  echo "No contract specified"
  exit 1
fi

if [[ -z "${pipelineConfiguration}" ]]; then
  echo "No pipeline configuration specified"
  exit 1
fi

KBS_URL=${KBS_URL:-"http://kbs.coco-tenant.svc.cluster.local:8080"}
S3_ALIAS=${S3_ALIAS:-"depa"}
S3_ENDPOINT=${S3_ENDPOINT:-"http://minio.default.svc.cluster.local:9000"}
COCO_NAMESPACE=${COCO_NAMESPACE:-"default"}
KBS_REPOSITORY=${KBS_REPOSITORY:-"default"}
KBS_KEY_TYPE=${KBS_KEY_TYPE:-"keys"}

echo "Obtaining contract service parameters..."

CONTRACT_SERVICE_URL=${CONTRACT_SERVICE_URL:-"https://localhost:8000"}
export CONTRACT_SERVICE_PARAMETERS=$(curl -k -f $CONTRACT_SERVICE_URL/parameters | base64 --wrap=0)

export CONTRACTS=$contract
export PIPELINE_CONFIGURATION=$(cat $pipelineConfiguration | base64 --wrap=0)

generate_encrypted_filesystem_information() {
  local base_url="${S3_ENDPOINT}"

  BRATS_A_URL="${base_url}/${S3_BRATS_A_BUCKET}/data.img"
  BRATS_B_URL="${base_url}/${S3_BRATS_B_BUCKET}/data.img"
  BRATS_C_URL="${base_url}/${S3_BRATS_C_BUCKET}/data.img"
  BRATS_D_URL="${base_url}/${S3_BRATS_D_BUCKET}/data.img"
  MODEL_URL="${base_url}/${S3_MODEL_BUCKET}/data.img"
  OUTPUT_URL="${base_url}/${S3_OUTPUT_BUCKET}/data.img"

  local kbs_base="kbs:///${KBS_REPOSITORY}/${KBS_KEY_TYPE}"

  TMP=$(jq . encrypted-filesystem-config-template.json)

  TMP=$(echo $TMP | \
    jq --arg url "$BRATS_A_URL" '.filesystems[0].storage_url = $url' | \
    jq '.filesystems[0].mount_point = "/mnt/remote/brats_A"' | \
    jq '.filesystems[0].key.kid = "BRATSAFilesystemEncryptionKey"' | \
    jq --arg uri "${kbs_base}/BRATSAFilesystemEncryptionKey" '.filesystems[0].key.kbs.resource_uri = $uri')

  TMP=$(echo $TMP | \
    jq --arg url "$BRATS_B_URL" '.filesystems[1].storage_url = $url' | \
    jq '.filesystems[1].mount_point = "/mnt/remote/brats_B"' | \
    jq '.filesystems[1].key.kid = "BRATSBFilesystemEncryptionKey"' | \
    jq --arg uri "${kbs_base}/BRATSBFilesystemEncryptionKey" '.filesystems[1].key.kbs.resource_uri = $uri')

  TMP=$(echo $TMP | \
    jq --arg url "$BRATS_C_URL" '.filesystems[2].storage_url = $url' | \
    jq '.filesystems[2].mount_point = "/mnt/remote/brats_C"' | \
    jq '.filesystems[2].key.kid = "BRATSCFilesystemEncryptionKey"' | \
    jq --arg uri "${kbs_base}/BRATSCFilesystemEncryptionKey" '.filesystems[2].key.kbs.resource_uri = $uri')

  TMP=$(echo $TMP | \
    jq --arg url "$BRATS_D_URL" '.filesystems[3].storage_url = $url' | \
    jq '.filesystems[3].mount_point = "/mnt/remote/brats_D"' | \
    jq '.filesystems[3].key.kid = "BRATSDFilesystemEncryptionKey"' | \
    jq --arg uri "${kbs_base}/BRATSDFilesystemEncryptionKey" '.filesystems[3].key.kbs.resource_uri = $uri')

  TMP=$(echo $TMP | \
    jq --arg url "$MODEL_URL" '.filesystems[4].storage_url = $url' | \
    jq '.filesystems[4].mount_point = "/mnt/remote/model"' | \
    jq '.filesystems[4].key.kid = "ModelFilesystemEncryptionKey"' | \
    jq --arg uri "${kbs_base}/ModelFilesystemEncryptionKey" '.filesystems[4].key.kbs.resource_uri = $uri')

  TMP=$(echo $TMP | \
    jq --arg url "$OUTPUT_URL" '.filesystems[5].storage_url = $url' | \
    jq '.filesystems[5].mount_point = "/mnt/remote/output"' | \
    jq '.filesystems[5].key.kid = "OutputFilesystemEncryptionKey"' | \
    jq --arg uri "${kbs_base}/OutputFilesystemEncryptionKey" '.filesystems[5].key.kbs.resource_uri = $uri')

  ENCRYPTED_FILESYSTEM_INFORMATION=$(echo $TMP | base64 --wrap=0)
}

echo "Generating encrypted file system information..."
generate_encrypted_filesystem_information
export ENCRYPTED_FILESYSTEM_INFORMATION

echo "Generating Kubernetes Pod manifest..."

export KBS_URL
export CONTAINER_REGISTRY
export CONTRACT_SERVICE_URL
export CONTRACT_SERVICE_PARAMETERS
export CONTRACTS
export PIPELINE_CONFIGURATION

envsubst < pod-template.yaml > /tmp/depa-training-pod.yaml

echo "Deploying training clean room to Kubernetes..."

kubectl delete pod "depa-training-${SCENARIO}" -n "$COCO_NAMESPACE" --ignore-not-found=true 2>/dev/null
kubectl apply -n "$COCO_NAMESPACE" -f /tmp/depa-training-pod.yaml

echo "Deployment complete."
echo ""
echo "Monitor logs with:"
echo "  kubectl logs -n $COCO_NAMESPACE depa-training-${SCENARIO} -c depa-training -f"
