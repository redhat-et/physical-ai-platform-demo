# Physical AI Platform Demo

A proof-of-concept platform extending Red Hat OpenShift AI (RHOAI) to
physical AI, focusing on video analytics and robotics use cases.

> [!WARNING]
> This project is experimental and under active development. Expect breaking
> changes.

Deploys the RHOAI Models-as-a-Service (MaaS) stack with Red Hat
Connectivity Link, providing a model catalog where users request an
endpoint and KServe handles scale-to-zero / scale-from-zero on demand.
Models are served through vLLM-Omni or partner runtimes.

## Quickstart

See [platform/prerequisites.md](platform/prerequisites.md) for operator and
cluster requirements. Run `./platform/preflight.sh` to validate. Use
`--generate-secrets` to create required database secrets with random passwords:

```bash
./platform/preflight.sh                # check prerequisites
./platform/preflight.sh --generate-secrets  # create database secrets if missing
```

### GitOps (recommended)

Apply the ArgoCD Application for your chosen profile — see
[argocd/README.md](argocd/README.md) for details:

```bash
oc apply -f argocd/application-dev-gpu.yaml
oc apply -f argocd/permissions.yaml
```

### Manual

```bash
oc apply -k platform/overlays/dev        # no GPU, mock models
oc apply -k platform/overlays/dev-gpu    # with GPU, real model serving
oc apply -k platform/overlays/demo       # full demo environment
```

## Environment Profiles

| Profile   | GPU | Models                         | Use Case                    |
|-----------|-----|--------------------------------|-----------------------------|
| dev       | No  | Mock servers / external proxy  | Development, CI, testing    |
| dev-gpu   | Yes | Real model serving (vLLM)      | Development with inference  |
| demo      | Yes | Full model set                 | Demonstrations, workshops   |

The architecture is identical across profiles. The difference is what model
backends are registered (mock vs. real) and resource allocation. Any cluster
meeting the prerequisites can run any profile.

## Repository Layout

```text
physical-ai-platform-demo/
├── platform/                  # deployable manifests
│   ├── prerequisites.md       # what must be installed first
│   ├── preflight.sh           # validates prerequisites
│   ├── base/                  # shared kustomize base
│   │   ├── namespace.yaml     # physical-ai, physical-ai-models, models-as-a-service
│   │   ├── dsc-patch.yaml     # DataScienceCluster (enables KServe + MaaS)
│   │   ├── maas/              # MaaS gateway, tenant, PostgreSQL
│   │   └── models/            # model catalog (each model = subdirectory)
│   │       ├── mocklm/        # mock LM (OpenAI-compatible, no GPU)
│   │       ├── cosmos3-nano/  # NVIDIA Cosmos 3 Nano world model
│   │       ├── dreamzero/     # DreamZero robot policy model
│   │       └── pi05/          # Pi0.5 robot policy model
│   └── overlays/              # per-environment overlays
│       ├── dev/               # minimal, no GPU
│       ├── dev-gpu/           # GPU-enabled development
│       └── demo/              # full demo with all models
├── argocd/                    # ArgoCD Application CRs and RBAC
├── hack/                      # operational scripts (e.g. scale-up-model.sh)
├── docs/                      # guides (e.g. adding-models.md)
└── notes/                     # gitignored: local snapshots, research
```

To add models to the catalog, see [docs/adding-models.md](docs/adding-models.md).

## Agent Access (Claude Code / platform agent)

Claude Code and the platform agent read the cluster through the read-only `pai-agent` ServiceAccount
(`view` in `physical-ai`, `physical-ai-models` and `models-as-a-service`; node/namespace listing;
cluster monitoring; no Secrets, no write verbs). Writes go only through `pai-mcp-server`, which uses
a separate SA. See [docs/agent-identities.md](docs/agent-identities.md).

1. As an admin, create a kubeconfig that contains only the
   agent's token:

   ```bash
   SERVER=$(oc whoami --show-server)
   TOKEN=$(oc create token pai-agent -n physical-ai --duration=12h)
   KUBECONFIG=$HOME/.kube/pai-config oc login --server="$SERVER" --token="$TOKEN"
   chmod 600 ~/.kube/pai-config
   ```

2. Start Claude Code pointed at it. The variable applies to that one process, so your shell and other
   sessions are unaffected:

   ```bash
   KUBECONFIG=$HOME/.kube/pai-config claude
   ```

   Verify inside the session:

   ```bash
   oc whoami                                       # system:serviceaccount:physical-ai:pai-agent
   oc get pods -n physical-ai-models               # works
   oc auth can-i delete pods -n physical-ai-models # no
   ```

Notes:

- Don't `export KUBECONFIG` in your shell; a stale export makes later `oc login` calls overwrite the file.
- The token expires after the `--duration`; re-run step 1 to refresh it.
- This scopes Claude Code's `oc` calls, not your machine: your own `~/.kube/config` still exists.
- The built-in `view` role only covers CRDs that aggregate into it. If a `get` on a platform CRD is
  denied, add a read Role to `platform/base/pai-agent/`.

### MCP access (writes)

Changes go through `pai-mcp-server`, which sits behind `mcp-gateway` and a Keycloak JWT check
(`platform/base/mcp-gateway/`). The token must include the `mcp` scope. Add the server to Claude Code
with your Keycloak access token in the `Authorization` header:

```bash
GW=$(oc get gateway mcp-gateway -n physical-ai -o jsonpath='{.status.addresses[0].value}')
TOKEN=<keycloak-access-token>   # insert your token here

claude mcp add --transport http pai-mcp-server "http://$GW/pai/mcp" \
  --header "Authorization: Bearer $TOKEN"
```

Tokens expire; re-run the command with a fresh one (`claude mcp remove pai-mcp-server -s local` first).
The gateway listener is plain HTTP today, so the token is sent unencrypted; add TLS before using this
beyond a test cluster.

Fallback without the gateway: `oc port-forward svc/pai-mcp-server 18081:8081 -n physical-ai`
(admin login, separate terminal), then add `http://localhost:18081/mcp` with no header.

## Development

### Prerequisites

- [uv](https://docs.astral.sh/uv/) — runs Python tools (yamllint) without a venv
- [kustomize](https://kubectl.docs.kubernetes.io/installation/kustomize/) — builds overlay manifests
- [kubeconform](https://github.com/yannh/kubeconform) — validates manifests against K8s schemas

On macOS: `brew install uv kustomize kubeconform`

### Validation

Run all checks (YAML lint, kustomize build, kubeconform):

```bash
make validate
```

Or run individual targets:

```bash
make lint              # YAML syntax and style
make kustomize-build   # build all overlays
make kubeconform       # schema validation
```

CI runs `make validate` on every PR that touches `platform/`.

### Scaling Models

Some shared endpoints use KEDA scale-to-zero. To bring DreamZero up from zero:

```bash
./hack/scale-up-model.sh dreamzero     # scale up DreamZero
```

The script triggers the KEDA interceptor proxy and monitors the pod
until it is ready. Those endpoints scale back to zero after 1 hour of inactivity.
The [π0.5 LIBERO baseline](platform/base/models/pi05/) keeps one L4 replica;
OpenPI and LeRobot π0.5 are on-demand alternatives.

### Updating the Platform Agent's System Prompt

The agent's system prompt lives in `platform/base/agent/configmap.yaml`
(`AGENT_SYSTEM_PROMPT`). Env vars from a ConfigMap are only read when a
container starts, so editing the file alone doesn't affect the running
pod. After editing the prompt, push it live without rebuilding the image:

```bash
./hack/update-system-prompt.sh
```

This applies your local `configmap.yaml` to the cluster and restarts the
`platform-agent` deployment. Commit and push the change afterward so
ArgoCD's self-heal doesn't revert it.

## Removing the Platform

```bash
oc delete -k platform/overlays/dev  # same overlay used to deploy
```
