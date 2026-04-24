#!/bin/bash

set -e

# Download the trained model output and decrypt it locally.

S3_ALIAS=${S3_ALIAS:-"depa"}
MODELDIR=$REPO_ROOT/scenarios/$SCENARIO/modeller

sudo rm -rf $MODELDIR/output
mkdir -p $MODELDIR/output

echo "Downloading output image from S3..."
mc cp "${S3_ALIAS}/${S3_OUTPUT_BUCKET}/data.img" "$MODELDIR/output.img"

encryptedImage=$MODELDIR/output.img
keyFilePath=$MODELDIR/output_key.bin

echo "Decrypting $encryptedImage with key $keyFilePath"
deviceName=cryptdevice1
deviceNamePath="/dev/mapper/$deviceName"

sudo cryptsetup luksOpen "$encryptedImage" "$deviceName" \
    --key-file "$keyFilePath" \
    --integrity-no-journal --persistent

mountPoint=$(mktemp -d)
sudo mount -t ext4 "$deviceNamePath" "$mountPoint" -o loop

cp -r $mountPoint/* $MODELDIR/output/

echo "Closing device..."

sudo umount "$mountPoint"
sleep 2
sudo cryptsetup luksClose "$deviceName"

echo "Model output decrypted to $MODELDIR/output/"
