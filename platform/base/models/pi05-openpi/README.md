# π0.5 on OpenPI (on demand)

This comparison endpoint uses `openpi-runtime` and its `pi05_droid` policy
config. The default overlays do not deploy this endpoint. Allow the old
GitOps deployment to be retired before using the same InferenceService name.

From the repository root, stage the pinned `lerobot/pi05_base` weights and
DROID normalization stats, then start one replica:

```bash
model=platform/base/models/pi05-openpi
oc apply -f "$model/pvc.yaml" -f "$model/triton-cache-pvc.yaml"
oc apply -f "$model/model-download-job.yaml"
oc wait -n physical-ai-models --for=condition=Complete job/download-pi05-model --timeout=20m
oc create -f "$model/inferenceservice.yaml"
```

The Job adds `assets/droid/norm_stats.json` from GCS to the checkpoint PVC.
The runtime reads the assembled artifact at `/mnt/models`. Use the root
WebSocket path (`/`) on the `pi05-predictor` Service. Release the GPU with
`oc delete -n physical-ai-models isvc/pi05`. Leave the PVCs in place if you
want to reuse the weights and compilation cache next time.
