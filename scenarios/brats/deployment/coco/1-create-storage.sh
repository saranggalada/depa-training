#!/bin/bash

set -e

# Create S3 buckets for encrypted data storage using MinIO client (mc).
# Requires: S3_ENDPOINT, S3_ALIAS (mc alias), and bucket name env vars.

S3_ALIAS=${S3_ALIAS:-"depa"}

echo "Checking S3 alias '$S3_ALIAS' is configured..."
if ! mc alias list "$S3_ALIAS" > /dev/null 2>&1; then
  echo "MinIO alias '$S3_ALIAS' not found. Configure it first:"
  echo "  mc alias set $S3_ALIAS \$S3_ENDPOINT \$S3_ACCESS_KEY \$S3_SECRET_KEY"
  exit 1
fi

create_bucket_if_missing() {
  local bucket=$1
  if mc ls "${S3_ALIAS}/${bucket}" > /dev/null 2>&1; then
    echo "Bucket '${bucket}' already exists. Skipping."
  else
    echo "Creating bucket '${bucket}'..."
    mc mb "${S3_ALIAS}/${bucket}"
  fi
}

create_bucket_if_missing "$S3_BRATS_A_BUCKET"
create_bucket_if_missing "$S3_BRATS_B_BUCKET"
create_bucket_if_missing "$S3_BRATS_C_BUCKET"
create_bucket_if_missing "$S3_BRATS_D_BUCKET"
create_bucket_if_missing "$S3_MODEL_BUCKET"
create_bucket_if_missing "$S3_OUTPUT_BUCKET"

echo "All storage buckets are ready."
