# Qwen3-Omni Model Deployment

Qwen3-Omni is a multimodal model that accepts text, audio, images, and video.
This example uses `Qwen/Qwen3-Omni-30B-A3B-Instruct`.

## Deployment

The `qwen3-omni-validation` overlay extends `dev-gpu` with a MaaS registration
and KEDA HTTP scaler. Use it on a test cluster before promoting the model to
the default GPU overlays. Retire any manual deployment with the same name
before testing. KServe stages a pinned checkpoint in each new L40S pod.

Send a real MaaS request from zero predictor replicas and verify it returns
within the client timeout and the predictor returns to zero after the idle
window. Repeat on an uncached node. The direct checks below require a warm pod.

An uncached start can outlast the MaaS proxy's 900-second read timeout:
checkpoint staging happens before stage initialization. The KEDA interceptor
and client can time out sooner. If the first request times out, wait for the
predictor to be ready and retry, but record the cold start as failed. Keep the
model in the validation overlay until the first request succeeds from zero
within the agreed timeout. A successful warm retry is not a pass.

## Testing

From inside the cluster, check the model and make a text-only request:

```bash
curl http://qwen3-omni-predictor.physical-ai-models.svc.cluster.local/v1/models

curl http://qwen3-omni-predictor.physical-ai-models.svc.cluster.local/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-omni","messages":[{"role":"user","content":"Hello!"}],"modalities":["text"],"stream":true}'
```
