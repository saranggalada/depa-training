#!/bin/bash

set -e

# Import encryption keys into the CoCo Key Broker Service (KBS).
# Replaces the Azure importkey flow -- KBS accepts raw secrets via REST API.

KBS_URL=${KBS_URL:-"http://127.0.0.1:8080"}
KBS_REPOSITORY=${KBS_REPOSITORY:-"default"}
KBS_KEY_TYPE=${KBS_KEY_TYPE:-"keys"}

DATADIR=$REPO_ROOT/scenarios/$SCENARIO/data
MODELDIR=$REPO_ROOT/scenarios/$SCENARIO/modeller

import_key_to_kbs() {
  local key_id=$1
  local key_file=$2

  if [ ! -f "$key_file" ]; then
    echo "Generating key material for $key_id..."
    dd if=/dev/random of="$key_file" count=1 bs=32 2>/dev/null
    truncate -s 32 "$key_file"
  fi

  echo "Importing $key_id into KBS at ${KBS_URL}..."
  local resource_path="${KBS_REPOSITORY}/${KBS_KEY_TYPE}/${key_id}"

  curl -sSf -X POST \
    "${KBS_URL}/kbs/v0/resource/${resource_path}" \
    -H "Content-Type: application/octet-stream" \
    --data-binary "@${key_file}"

  echo "  -> Imported as kbs:///${resource_path}"
}

import_key_to_kbs "BRATSAFilesystemEncryptionKey" "$DATADIR/brats_A_key.bin"
import_key_to_kbs "BRATSBFilesystemEncryptionKey" "$DATADIR/brats_B_key.bin"
import_key_to_kbs "BRATSCFilesystemEncryptionKey" "$DATADIR/brats_C_key.bin"
import_key_to_kbs "BRATSDFilesystemEncryptionKey" "$DATADIR/brats_D_key.bin"
import_key_to_kbs "ModelFilesystemEncryptionKey"   "$MODELDIR/model_key.bin"
import_key_to_kbs "OutputFilesystemEncryptionKey"  "$MODELDIR/output_key.bin"

echo ""
echo "All keys imported into KBS."
