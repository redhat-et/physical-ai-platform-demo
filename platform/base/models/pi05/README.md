# π0.5 on vLLM-Omni

The `demo` and `dev-gpu` overlays select the LIBERO profile through this
directory's Kustomization. It uses the shared `vllm-omni-runtime` and starts
one replica on an NVIDIA L4 with a 1 GiB `/dev/shm` mount. KServe downloads
the pinned Hugging Face checkpoint. The `huggingface-token` Secret must grant
access to `google/paligemma-3b-pt-224` for tokenization.

| Profile | Artifact | Status |
| --- | --- | --- |
| [LIBERO](profiles/libero.json) | `hf://lerobot/pi05_libero_base:5fcf06fc42b6717e22ab885fd381a096574b12c7` | GitOps baseline; this checkpoint and contract passed an L4 smoke test. |
| [DROID](profiles/droid.json) | `hf://lerobot/pi05_droid:72824c0a93f00ce5bb8bedb7feb58953ba1da364` | Profile not validated. No InferenceService selects it. |

## Select a profile at deployment time

For an on-demand KServe deployment in `physical-ai-models`, choose the project
runtime template **vLLM-Omni π0.5**. It mounts the `pi05-omni-profiles`
ConfigMap and the shared-memory volume. Set the checkpoint URI and select a
hardware profile with one GPU and the node taint toleration. Under **Add custom
runtime environment variables**, set `PI05_PROFILE` to `libero` (the default)
or `droid`. A different project needs its own copy of the runtime template,
profile ConfigMap, and `huggingface-token` Secret. The template has not been
tested through the RHOAI wizard.

To override client settings, set `PI05_PROFILE_OVERRIDE` to JSON, for example:

```json
{"image_key_map":{"wrist":"observation.images.image2"}}
```

Allowed keys are `image_key_map` (client key to checkpoint key), `action_space`,
`n_external_cameras`, `needs_wrist_camera`, and `needs_stereo_camera`. For an
API deployment, you can also set this environment variable from a ConfigMap
key via `valueFrom.configMapKeyRef`. The script checks the checkpoint dimensions
against the profile and derives the serving dimensions from the checkpoint.
It rejects arbitrary config keys and does not run code from an override.
Do not pass `--deploy-config` alongside `PI05_PROFILE`.

From inside the cluster, connect to
`ws://pi05-libero-predictor.physical-ai-models.svc.cluster.local/v1/realtime/robot/openpi`.
Send the camera keys `observation.images.image` and `observation.images.image2`
and an 8-value state. The profile resizes 256×256 inputs to 224×224 and returns
a 10×7 action chunk. The checkpoint lacks normalization statistics, so inputs
and outputs stay in model space. This endpoint is not in the playground's
static policy list.

The DROID draft follows the pinned artifact's three camera fields, 32-value
state and 15×32 action chunk. The artifact declares quantile normalization
but does not ship the processor state file with statistics, so the launcher
rejects that artifact with the `droid` profile. Validate the
input and action normalization, camera mapping, and action semantics before
enabling the profile. Do not assume compatibility with the legacy OpenPI
DROID client.

[OpenPI](../pi05-openpi/) and [LeRobot](../pi05-lerobot/) remain available as
standalone deployments for comparison.
