# π0.5 on LeRobot (on demand)

This comparison endpoint uses the shared `lerobot-pi05-runtime` and the
`execbat/pi05-robot-finetuned` checkpoint. KServe stages the pinned Hugging
Face revision, including the saved preprocessing and postprocessing state,
at `/mnt/models`. Triton and TorchInductor caches live in the pod.

The default overlays do not deploy this endpoint. After retiring any
GitOps-managed `pi05-checkpoint` deployment with the same name, start one
L40S replica from the repository root:

```bash
oc create -k platform/base/models/pi05-lerobot
```

From inside the cluster, connect to the `pi05-checkpoint-predictor` Service
at the root WebSocket path (`/`). Release the GPU with
`oc delete -k platform/base/models/pi05-lerobot` when finished. New pods
download the checkpoint again.
