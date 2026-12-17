# RHOAI 3.6 Post-Upgrade Runbook

Operational fixes needed after the Red Hat OpenShift AI 3.5.6 → 3.6.0
upgrade (applied automatically through the `stable-3.x` channel with
Automatic approval). Work through this after every operator upgrade;
individual items may be fixed upstream in later releases — verify each
symptom before applying its fix.

## Verify module convergence

```bash
oc get datasciencecluster default-dsc -o json |
  jq -r '.status.conditions[] | "\(.type)=\(.status) \(.message)"'
```

Every `*Ready` condition for a Managed component must be `True`. The
repo manifest (`platform/base/dsc-patch.yaml`) uses DSC API v3; an Argo
CD sync that fails its DataScienceCluster task with an admission
webhook error means the deployed manifest still uses v2 fields that
were removed from the schema.

## Workbenches: duplicate Service port names

Symptom: `WorkbenchesReady=False` with `Service ... is invalid:
spec.ports[N].name: Duplicate value` for `nbc-metrics` or `metrics`.
The 3.6 module renames ports and cannot merge onto the 3.5-era
Services. Delete both; the operator recreates them from its own
manifests:

```bash
oc delete svc notebook-controller-service odh-notebook-controller-service \
  -n redhat-ods-applications
```

## Data / AI Gateway: operator OOMKills

Symptom: `DataReady=False` with a stale module status, or a
crash-looping `ai-gateway-controller` (exit 137, ~30s lifetimes). The
3.6 memory defaults are too small for manifest rendering. Bump limits;
the customization persists because these deployments do not carry the
`opendatahub.io/managed: true` annotation (see the RHOAI docs on
customizing component deployment resources):

```bash
oc patch deploy opendatahub-feast-operator -n redhat-ods-applications \
  -p '{"spec":{"template":{"spec":{"containers":[{"name":"manager","resources":{"requests":{"memory":"256Mi"},"limits":{"memory":"1Gi"}}}]}}}}'
oc patch deploy ai-gateway-controller -n redhat-ods-applications \
  -p '{"spec":{"template":{"spec":{"containers":[{"name":"manager","resources":{"requests":{"memory":"128Mi"},"limits":{"memory":"1Gi"}}}]}}}}'
```

## MaaS: maas-api SASL auth failures

Symptom: `ModelsAsAServiceReady=False`; maas-api crash-loops with
`failed SASL auth ... password authentication failed for user "maas"`.

`maas-api` loads its connection URL at runtime from the `maas-db-config`
Secret in `redhat-ai-gateway-infra` (key `DB_CONNECTION_URL`). That
secret, the `maas-db-credentials` Secret in `physical-ai`, and the
password inside the `maas-db` StatefulSet's PostgreSQL must all match.
Align the database to the current secret:

```bash
PW=$(oc get secret maas-db-credentials -n physical-ai \
  -o jsonpath='{.data.POSTGRESQL_PASSWORD}' | base64 -d)
oc exec -n physical-ai maas-db-0 -- bash -c \
  "psql -U maas -d maas -c \"ALTER USER maas WITH PASSWORD '$PW';\""
```

Then rewrite `DB_CONNECTION_URL` in `maas-db-config` with the same
password (format:
`postgresql://maas:<password>@maas-db.physical-ai.svc:5432/maas?sslmode=disable`)
and restart the `maas-api` deployment. Note: whenever
`preflight.sh --generate-secrets` rotates `maas-db-credentials`, the
`maas-db-config` Secret must be updated in the same change or maas-api
breaks again.

## aiHub: platform version stuck at the previous release

Symptom: `AIHubReady=True` but `status.components.aiHub.releases` still
reports the old platform version. The 3.6 aihub controller reads its
platform version from the pre-rename ConfigMap `odh-modelregistry-config`,
while the operator writes `odh-aihub-config`; without a version source
the controller skips its upgrade handshake. Refresh the alias from the
operator-owned ConfigMap after every operator upgrade, and drop this
workaround once the rename is fixed upstream:

```bash
oc get cm odh-aihub-config -n redhat-ods-applications -o json |
  jq '.metadata = {"name":"odh-modelregistry-config","namespace":"redhat-ods-applications"}' |
  oc apply -f -
```

## EvalHub: WebSocket sidecar regression

The stock 3.6 EvalHub sidecar (build 1.0.3) breaks OpenPI/MessagePack
WebSocket model proxies: the upstream handshake succeeds (`101`) but
Go's ReverseProxy rejects the bodyless upgrade (`101 switching
protocols response with non-writable body`). The rebuilt
`quay.io/redhat-et/odh-eval-hub-rhel9:1.0.3-openpi.1` image — a
sidecar-only overlay on the stock 3.6 image, built from the
robotics-evals repo and porting eval-hub PR #1361 — fixes it. Pin the
CSV env by name (the index shifts between CSV versions):

```bash
IDX=$(oc get csv rhods-operator.3.6.0 -n redhat-ods-operator -o json |
  jq '[.spec.install.spec.deployments[0].spec.template.spec.containers[0].env
       | to_entries[] | select(.value.name == "RELATED_IMAGE_ODH_EVAL_HUB_IMAGE") | .key][0]')
oc patch csv rhods-operator.3.6.0 -n redhat-ods-operator --type=json \
  -p "[{\"op\":\"replace\",\"path\":\"/spec/install/spec/deployments/0/spec/template/spec/containers/0/env/$IDX/value\",\"value\":\"quay.io/redhat-et/odh-eval-hub-rhel9@sha256:c6cc5d48e7f42f8e9ec6cc28f776120bc47c997e2b4c302fd30f94c1ad52f5e8\"}]"
```

The pin is live-only and is silently reverted whenever OLM replaces the
CSV. Verify with the LIBERO connectivity probe: on-demand deploy
`platform/base/models/pi05`, submit a `libero_object_connectivity_probe`
evaluation against
`http://pi05-libero-predictor.physical-ai-models.svc.cluster.local/v1/realtime/robot/openpi`,
and expect `connectivity_probe_passed=1` plus a clean
`Response from model proxy ... status: 101` in the job's sidecar log.

## Blocked rollouts: zombie pods

Pods stuck in `ContainerStatusUnknown` (lost kubelet/node) block
rollouts of 1-replica deployments because `maxUnavailable` rounds to 0.
Force-delete them and let the deployment controller recreate:

```bash
oc delete pod <pod> -n <namespace> --force --grace-period=0
```
