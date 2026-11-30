# π0.5 on OpenPI (on demand)

The `dev-gpu` and `demo` overlays install `openpi-runtime` but leave the `pi05`
InferenceService and its checkpoint resources on demand. If the runtime is
absent, install it with `oc apply -k platform/base/model-serving/openpi`.
If Argo CD still manages an older `pi05` InferenceService, retire that
deployment before applying the model by hand.

From the repository root, stage the pinned
`lerobot/pi05_base` weights and DROID normalization stats. Wait for the Job
to finish before starting the predictor with the `pi05_droid` policy:

```bash
model=platform/base/models/pi05-openpi
oc apply -f "$model/pvc.yaml" &&
  oc apply -f "$model/model-download-job.yaml" &&
  oc wait -n physical-ai-models --for=condition=Complete job/download-pi05-model --timeout=20m &&
  oc apply -k "$model"
```

The Job adds `assets/droid/norm_stats.json` from GCS to the checkpoint PVC.
The runtime reads the assembled artifact at `/mnt/models`. Use the root
WebSocket path (`/`) on the `pi05-predictor` Service. Release the GPU with
`oc delete -k platform/base/models/pi05-openpi`. Keep the Job and checkpoint
PVC to reuse the weights. The pod-local compilation cache is rebuilt on a new
pod; the old `pi05-triton-cache` claim is no longer used.
