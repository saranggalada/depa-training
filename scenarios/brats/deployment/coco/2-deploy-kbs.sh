#!/bin/bash

set -e

# Deploy the CoCo Trustee (KBS + Attestation Service) on Kubernetes.
# This script deploys the Key Broker Service which replaces Azure Key Vault + MAA.
# Prerequisites: kubectl configured, a CoCo-enabled K8s cluster.

KBS_NAMESPACE=${KBS_NAMESPACE:-"coco-tenant"}
KBS_IMAGE=${KBS_IMAGE:-"ghcr.io/confidential-containers/staged-images/kbs:latest"}

echo "Deploying CoCo Key Broker Service (Trustee) to namespace '$KBS_NAMESPACE'..."

kubectl create namespace "$KBS_NAMESPACE" --dry-run=client -o yaml | kubectl apply -f -

cat <<EOF | kubectl apply -n "$KBS_NAMESPACE" -f -
apiVersion: apps/v1
kind: Deployment
metadata:
  name: kbs
  labels:
    app: kbs
spec:
  replicas: 1
  selector:
    matchLabels:
      app: kbs
  template:
    metadata:
      labels:
        app: kbs
    spec:
      containers:
      - name: kbs
        image: ${KBS_IMAGE}
        ports:
        - containerPort: 8080
        volumeMounts:
        - name: kbs-config
          mountPath: /opt/confidential-containers/kbs/config
        - name: kbs-repository
          mountPath: /opt/confidential-containers/kbs/repository
        - name: attestation-policy
          mountPath: /opt/confidential-containers/kbs/attestation-policy
      volumes:
      - name: kbs-config
        configMap:
          name: kbs-config
      - name: kbs-repository
        emptyDir: {}
      - name: attestation-policy
        configMap:
          name: kbs-attestation-policy
---
apiVersion: v1
kind: Service
metadata:
  name: kbs
spec:
  selector:
    app: kbs
  ports:
  - port: 8080
    targetPort: 8080
  type: ClusterIP
EOF

echo "Creating default KBS configuration..."

cat <<EOF | kubectl apply -n "$KBS_NAMESPACE" -f -
apiVersion: v1
kind: ConfigMap
metadata:
  name: kbs-config
data:
  kbs-config.toml: |
    [http_server]
    sockets = ["0.0.0.0:8080"]

    [admin]
    auth_public_key = "/opt/confidential-containers/kbs/config/admin-key.pub"

    [attestation_token]
    attestation_token_type = "CoCo"

    [as_config]
    work_dir = "/opt/confidential-containers/kbs/as-work-dir"
    policy_engine = "opa"

    [repository]
    type = "LocalFs"
    dir_path = "/opt/confidential-containers/kbs/repository"
EOF

echo "Creating default attestation policy..."

cat <<'POLICY_EOF' > /tmp/kbs-attestation-policy.rego
package policy

import rego.v1

default allow = false

# Allow attestation when TEE evidence passes verification.
# Customize this policy to bind key release to specific measurements.
allow if {
    input.tcb.platform_tee_type != ""
}
POLICY_EOF

kubectl create configmap kbs-attestation-policy \
  --from-file=default.rego=/tmp/kbs-attestation-policy.rego \
  -n "$KBS_NAMESPACE" \
  --dry-run=client -o yaml | kubectl apply -f -

rm -f /tmp/kbs-attestation-policy.rego

echo "Waiting for KBS pod to be ready..."
kubectl rollout status deployment/kbs -n "$KBS_NAMESPACE" --timeout=120s

export KBS_URL="http://kbs.${KBS_NAMESPACE}.svc.cluster.local:8080"
echo "KBS deployed at: $KBS_URL"
echo ""
echo "To access KBS from outside the cluster, set up port-forwarding:"
echo "  kubectl port-forward -n $KBS_NAMESPACE svc/kbs 8080:8080"
