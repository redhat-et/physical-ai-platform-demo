# DreamZero Model Deployment

DreamZero is a vision-language-action model for robotics tasks from GEAR-Dreams.

## Model Details

- **Model:** GEAR-Dreams/DreamZero-DROID
- **Type:** Multimodal diffusion model for robot control
- **Size:** 39GB (10 model shards)
- **GPU:** the upstream preset uses one GPU; this repository's manifest requests two
- **Framework:** vLLM Omni

## Deployment

DreamZero is on-demand only. The GPU overlays install the shared runtime.
If it is absent, ask a cluster administrator to apply
`platform/base/model-serving/vllm-omni/`, which also updates the generic
dashboard template in `redhat-ods-applications`. After any old GitOps predictor
has been pruned, apply the model and wait for readiness:

```bash
oc apply -k platform/base/models/dreamzero
oc wait -n physical-ai-models --for=condition=Ready isvc/dreamzero --timeout=30m
```

Verify KServe stages the pinned checkpoint and run the WebSocket test below
before using it from a robot. Release both GPUs with
`oc delete -k platform/base/models/dreamzero`.

The InferenceService uses:
- **Runtime:** vllm-omni-runtime
- **GPU:** 2 GPUs with tensor parallelism
- **Memory:** 32-64 GiB
- **Storage:** KServe stages the pinned checkpoint in each new pod

## Testing

With the predictor ready, forward the KServe Service's `http` port:

```bash
oc port-forward -n physical-ai-models svc/dreamzero-predictor 8000:http
```

In a second terminal, get the client from the matching vLLM-Omni release
and download its test assets:

```bash
git clone --depth 1 --branch v0.34.0 https://github.com/vllm-project/vllm-omni.git ~/dreamzero-test
cd ~/dreamzero-test
uvx --from huggingface-hub hf download YangshenDeng/vllm-omni-dreamzero-assets \
  --repo-type dataset --local-dir assets/
uv run --no-project --python 3.11 --with openpi-client --with opencv-python \
  --with websockets --with typing-extensions \
  python examples/online_serving/dreamzero/openpi_client.py \
  --host 127.0.0.1 --port 8000 --video-dir assets/
```

## Connect the Robotics Playground

The GPU overlays use a mock policy with the ROS 2 simulator, so the playground
does not depend on DreamZero at startup. To use DreamZero, deploy it first and
wait for the smoke test above to pass. Then set `policy.type` to `openpi`,
`policy.default_model` to `dreamzero-v1`, and add `policy.models.dreamzero-v1`
with the following settings in your playground configuration:

```yaml
name: DreamZero
endpoint: ws://dreamzero-predictor.physical-ai-models.svc.cluster.local/v1/realtime/robot/openpi
action_horizon: 4
```

## API Endpoint

Once deployed, the model is available at:
- **Internal:** `http://dreamzero-predictor.physical-ai-models.svc.cluster.local`
- **External (via port-forward):** `http://localhost:8000`

### API Routes

- `/v1/realtime/robot/openpi` - OpenPI protocol WebSocket endpoint
- `/openapi.json` - OpenAPI schema
- `/docs` - Interactive API documentation
- `/metrics` - Prometheus metrics

## Resource Usage

- **GPU Memory:** ~43 GiB
- **System Memory:** 32-64 GiB
- **Checkpoint size:** about 39 GB; allow extra space for staging overhead

## Multi-GPU Configuration

The demo manifests use the two-GPU configuration below. For four GPUs, adjust the resource requests and runtime args together.

### 2 GPUs (Tensor Parallelism)
The [InferenceService](inferenceservice.yaml) requests two GPUs and passes this override to the [shared ServingRuntime](../../model-serving/vllm-omni/servingruntime.yaml):
```yaml
- '--stage-overrides={"0":{"devices":"0,1","parallel_config":{"tensor_parallel_size":2}}}'
```

### 4 GPUs (TP=2 + CFG=2)
Request 4 GPUs and update args:
```yaml
- '--stage-overrides={"0":{"devices":"0,1,2,3","parallel_config":{"tensor_parallel_size":2,"cfg_parallel_size":2}}}'
```

## Troubleshooting

### Model Not Loading

Check pod logs:
```bash
oc logs -n physical-ai-models -l serving.kserve.io/inferenceservice=dreamzero -c kserve-container
```

### Download Issues

The model downloads on first startup. If it fails:
1. Check internet connectivity from the pod
2. Verify HF_HUB_OFFLINE is not set
3. Increase timeout settings

### Client Errors

If you get `TypeError: can't convert np.ndarray of type numpy.object_`:
- This is a known client data format issue
- Use the official vLLM example clients from the vLLM repository
- Ensure video frames are in the correct numpy dtype (uint8, not object)

## References

- [DreamZero Model Card](https://huggingface.co/GEAR-Dreams/DreamZero-DROID)
- [vLLM Omni Documentation](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/online_serving/dreamzero/)
- [OpenPI Protocol](https://github.com/physical-intelligence/openpi)
