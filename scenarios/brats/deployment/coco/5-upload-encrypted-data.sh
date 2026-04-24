#!/bin/bash

set -e

# Upload encrypted images to S3-compatible storage using MinIO client (mc).

S3_ALIAS=${S3_ALIAS:-"depa"}
DATADIR=$REPO_ROOT/scenarios/$SCENARIO/data
MODELDIR=$REPO_ROOT/scenarios/$SCENARIO/modeller

mc cp "$DATADIR/brats_A.img" "${S3_ALIAS}/${S3_BRATS_A_BUCKET}/data.img"
mc cp "$DATADIR/brats_B.img" "${S3_ALIAS}/${S3_BRATS_B_BUCKET}/data.img"
mc cp "$DATADIR/brats_C.img" "${S3_ALIAS}/${S3_BRATS_C_BUCKET}/data.img"
mc cp "$DATADIR/brats_D.img" "${S3_ALIAS}/${S3_BRATS_D_BUCKET}/data.img"
mc cp "$MODELDIR/model.img"  "${S3_ALIAS}/${S3_MODEL_BUCKET}/data.img"
mc cp "$MODELDIR/output.img" "${S3_ALIAS}/${S3_OUTPUT_BUCKET}/data.img"

echo "All encrypted images uploaded."
