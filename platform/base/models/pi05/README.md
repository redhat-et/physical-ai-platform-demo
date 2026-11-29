# π0.5 on vLLM-Omni

The `demo` and `dev-gpu` overlays select the LIBERO profile through this
directory's Kustomization. It uses the shared `vllm-omni-runtime` and starts
one replica on an NVIDIA L4 with a 1 GiB `/dev/shm` mount. KServe downloads
the pinned Hugging Face checkpoint. The `huggingface-token` Secret must grant
access to `google/paligemma-3b-pt-224` for tokenization.

| Profile | Artifact | Status |
| --- | --- | --- |
| [LIBERO](profiles/libero/) | `hf://lerobot/pi05_libero_base:5fcf06fc42b6717e22ab885fd381a096574b12c7` | GitOps baseline; passed an L4 WebSocket smoke test. |
| [DROID](profiles/droid/pi05-droid-deploy.yaml) | `hf://lerobot/pi05_droid:72824c0a93f00ce5bb8bedb7feb58953ba1da364` | Draft config only. No InferenceService or overlay includes it. |

From inside the cluster, connect to
`ws://pi05-libero-predictor.physical-ai-models.svc.cluster.local/v1/realtime/robot/openpi`.
Send the camera keys `observation.images.image` and `observation.images.image2`
and an 8-value state. The profile resizes 256×256 inputs to 224×224 and returns
a 10×7 action chunk. The checkpoint lacks normalization statistics, so inputs
and outputs stay in model space. This endpoint is not in the playground's
static policy list.

The DROID draft follows the pinned artifact's three camera fields, 32-value
state and 15×32 action chunk. The artifact declares quantile normalization
but does not ship the processor state file with statistics. Validate the
input and action normalization, camera mapping, and action semantics before
enabling the profile. Do not reuse LIBERO's metadata preparation script or
assume compatibility with the legacy OpenPI DROID client.

[OpenPI](../pi05-openpi/) and [LeRobot](../pi05-lerobot/) remain available as
standalone deployments for comparison.
