#!/bin/sh

set -e

if [[ -z "${Contracts}" ]]; then
  echo "Contract not specified"
  exit 1
fi

if [[ -z "${ContractServiceParameters}" ]]; then
  echo "Contract service parameters not specified"
  exit 1
fi

if [[ -z "${ContractService}" ]]; then
  echo "Contract service not specified"
  exit 1
fi

if [[ -z "${EncfsSideCarArgs}" ]]; then
  EncfsSideCarArgs=$1
fi

if [[ -z "${PipelineConfiguration}" ]]; then
  echo "Pipeline configuration not specified"
  exit 1
fi

echo EncfsSideCarArgs = $EncfsSideCarArgs

echo "Saving contract service parameters"
TRUST_STORE=/tmp/trust_store
mkdir -p $TRUST_STORE
echo $ContractServiceParameters | base64 -d > $TRUST_STORE/scitt.json

echo "Retrieving contract..."
scitt retrieve-contracts /tmp/contracts \
    --url ${ContractService} \
    --service-trust-store $TRUST_STORE \
    --from $Contracts \
    --development

ContractPayload="/tmp/contracts/2.$Contracts.json"
if [ ! -f $ContractPayload ]; then
  echo "Contract does not exist"
  exit 1
fi

echo $EncfsSideCarArgs | base64 -d > ./encfs.json
echo $PipelineConfiguration | base64 -d > ./pipeline_config.json
jq -s '.[0] * .[1]' ./encfs.json ./pipeline_config.json > config.json

echo "Checking contract..."
cat $ContractPayload

echo "Configuration..."
cat ./config.json

echo "Policy..."
cat ./policy.rego

./opa eval --fail -i ./config.json -d $ContractPayload -d ./policy.rego 'data.policy.allowed'

echo "Policy checked, mounting encrypted storage..."

KBS_URL=${KBS_URL:-"http://127.0.0.1:8080"}
FILESYSTEMS=$(cat ./encfs.json | jq -c '.filesystems[]')
DEVICE_INDEX=0

for fs in $FILESYSTEMS; do
  STORAGE_URL=$(echo $fs | jq -r '.storage_url')
  MOUNT_POINT=$(echo $fs | jq -r '.mount_point')
  READ_WRITE=$(echo $fs | jq -r '.read_write')
  KBS_RESOURCE=$(echo $fs | jq -r '.key.kbs.resource_uri')

  echo "Processing filesystem: $MOUNT_POINT"

  IMG_FILE="/tmp/encfs_${DEVICE_INDEX}.img"
  echo "Downloading encrypted image from $STORAGE_URL ..."

  if echo "$STORAGE_URL" | grep -q "^s3://"; then
    mc cp "$STORAGE_URL" "$IMG_FILE"
  elif echo "$STORAGE_URL" | grep -q "^http"; then
    curl -sSfL -o "$IMG_FILE" "$STORAGE_URL"
  else
    echo "Unsupported storage URL scheme: $STORAGE_URL"
    exit 1
  fi

  echo "Retrieving decryption key from KBS ($KBS_RESOURCE) ..."
  KEY_FILE="/tmp/encfs_key_${DEVICE_INDEX}.bin"
  kbs-client --url "$KBS_URL" get-resource --path "$KBS_RESOURCE" > "$KEY_FILE"

  DEVICE_NAME="cryptdevice${DEVICE_INDEX}"
  DEVICE_PATH="/dev/mapper/$DEVICE_NAME"

  echo "Opening LUKS device $DEVICE_NAME ..."
  cryptsetup luksOpen "$IMG_FILE" "$DEVICE_NAME" \
    --key-file "$KEY_FILE" \
    --integrity-no-journal --persistent

  mkdir -p "$MOUNT_POINT"

  if [ "$READ_WRITE" = "true" ]; then
    mount -t ext4 "$DEVICE_PATH" "$MOUNT_POINT"
  else
    mount -t ext4 "$DEVICE_PATH" "$MOUNT_POINT" -o ro
  fi

  echo "Mounted $MOUNT_POINT (read_write=$READ_WRITE)"

  rm -f "$KEY_FILE"
  DEVICE_INDEX=$((DEVICE_INDEX + 1))
done

echo "All filesystems mounted successfully."

echo "Writing training pipeline configuration..."

mkdir -p /mnt/remote/config
echo $PipelineConfiguration | base64 -d > /mnt/remote/config/pipeline_config.json

# Wait forever
while true; do sleep 1; done
