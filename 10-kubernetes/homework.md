# Machine Learning Zoomcamp 2026 — Homework 10: Kubernetes

## Answers

| Question | Answer |
|---|---|
| Q1 | `0.770` |
| Q2 | kind `v0.33.0`; kubectl `v1.36.1` |
| Q3 | Pod |
| Q4 | ClusterIP |
| Q5 | `kind load docker-image` |
| Q6 | `9696` |
| Q7 | `app: subscription` |
| Q8 | `3` |
| Q9 | See the reflection below. |

## Verified implementation results

- Built Docker image: `zoomcamp-model:2026-hw10` (approximately 957 MB).
- Standalone Docker prediction: `{'conversion_probability': 0.769799, 'conversion': True}`.
- Created kind cluster: `mlzoomcamp-2026`; Kubernetes node reached `Ready` on v1.37.0.
- Deployment rollout succeeded; Pod reached `1/1 Running`, with 0 restarts.
- Service ClusterIP: `10.96.173.255`; endpoint: `10.244.0.5:9696`.
- Port-forward test on localhost:9697 returned the same prediction as standalone Docker.

## HPA observation

The HPA was applied with minReplicas=1 and maxReplicas=3. CPU metrics showed `<unknown>/20%` because the cluster did not have the Metrics Server API (`pods.metrics.k8s.io`) available. The HPA resource was configured, but dynamic CPU-based scaling was not verified.

## Q9 — Practical idea learned

One practical idea I learned from this module is how to deploy a machine learning model using Kubernetes instead of running it only as a standalone Docker container. I learned how to create a Kubernetes Deployment, expose it through a Service, and configure a Horizontal Pod Autoscaler to define scaling limits. This helped me understand how Kubernetes makes machine learning applications easier to manage, access, and scale in a containerized environment.

## Learning in Public

Add the URL of the Learning in Public post after publishing: `[Add post URL]`.

See [homework10.ipynb](homework10.ipynb) for the step-by-step lab notes and commands.
