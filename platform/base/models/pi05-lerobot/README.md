# π0.5 on LeRobot (on demand)

This comparison endpoint uses the shared `lerobot-pi05-runtime` and the
`execbat/pi05-robot-finetuned` checkpoint. KServe stages the pinned Hugging
Face revision, including the saved preprocessing and postprocessing state,
at `/mnt/models`. Triton and TorchInductor caches live in the pod.

The `dev-gpu` and `demo` overlays install `lerobot-pi05-runtime` but leave the
`pi05-checkpoint` InferenceService on demand. If the runtime is absent, install
it with `oc apply -k platform/base/model-serving/lerobot`. If Argo CD still
manages an older `pi05-checkpoint` InferenceService, retire that deployment
before applying the model by hand.

From the repository root, start one L40S replica:

```bash
oc apply -k platform/base/models/pi05-lerobot
```

From inside the cluster, connect to the `pi05-checkpoint-predictor` Service
at the root WebSocket path (`/`). Release the GPU with
`oc delete -k platform/base/models/pi05-lerobot` when finished. New pods
download the checkpoint again.
