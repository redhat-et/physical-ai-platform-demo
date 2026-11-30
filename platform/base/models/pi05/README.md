# π0.5 on vLLM-Omni (on demand)

The GPU overlays install the shared Omni runtime and presets, not a π0.5
predictor. If the runtime is absent, ask a cluster administrator to apply
`platform/base/model-serving/vllm-omni/` first. That bundle also updates the
generic dashboard template in `redhat-ods-applications`.

After any earlier GitOps predictor has been pruned, deploy LIBERO:

```bash
oc apply -k platform/base/models/pi05
oc wait -n physical-ai-models --for=condition=Ready isvc/pi05-libero --timeout=20m
```

The example runs one NVIDIA L4 replica and selects a pinned
`lerobot/pi05_libero_base` checkpoint. The project’s `huggingface-token`
Secret must grant access to `google/paligemma-3b-pt-224` for tokenization.
Delete the predictor with `oc delete -k platform/base/models/pi05`.

## Deploy from the RHOAI dashboard

In `physical-ai-models`, select the generic **vLLM Omni NVIDIA GPU ServingRuntime
for KServe** (v0.34.0), specify the versioned checkpoint URI and a one-GPU
hardware profile, and add this flag:

```text
--deploy-config=/etc/vllm-omni/deploy.d/pi05-libero.yaml
```

Another project needs its own copy of the [preset and preparation ConfigMaps](../../model-serving/vllm-omni/deploy-configs/)
and the tokenizer secret. The older **vLLM-Omni π0.5** template remains available
until the generic dashboard path has passed the LIBERO and DreamZero tests.

| Preset | Contract | Status |
| --- | --- | --- |
| [`pi05-libero.yaml`](../../model-serving/vllm-omni/deploy-configs/pi05-libero.yaml) | Two cameras, 8-value state, 10×7 action chunk | The launcher stages compatible metadata without modifying the original checkpoint. |
| [`pi05-droid.yaml`](../../model-serving/vllm-omni/deploy-configs/pi05-droid.yaml) | Three cameras, 32-value state, draft 15×32 action chunk | Requires a compatible export with matching state and action quantile stats; the current `lerobot/pi05_droid` upload fails validation. Not compatible with the native DROID client’s 15×8 output as-is. |

With no flag, Omni selects its native defaults. You can pass another mounted
deploy YAML through the same flag; only the two platform presets run the
trusted checkpoint validation or preparation code.

For LIBERO, connect to `ws://pi05-libero-predictor.physical-ai-models.svc.cluster.local/v1/realtime/robot/openpi`.
Send `observation.images.image`, `observation.images.image2`, and an 8-value
state. This checkpoint ships no normalization stats, so inputs and outputs
stay in model space. A finite 10×7 response verifies the wire contract, not
equivalence with native LeRobot inference.

[OpenPI](../pi05-openpi/) and [LeRobot](../pi05-lerobot/) have separate opt-in runtimes.
