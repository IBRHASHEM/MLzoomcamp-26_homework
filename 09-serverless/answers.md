# Machine Learning Zoomcamp 2026 — Module 9: Serverless

## Homework answers

| Question | Answer |
|---|---|
| Q1. ONNX output node | `output` |
| Q2. Model input image size | `200 × 200` |
| Q3. Preprocessed sample value | `-1.056` |
| Q4. Local ONNX inference probability | `0.728` |
| Q5. Docker base image | `public.ecr.aws/lambda/python:3.13` |
| Q6. Container inference probability | `0.727697` (approximately `0.728`) |

## Verification notes

- Q1: ONNX output metadata reported the output name as `output`, with shape `['s77', 1]` and type `tensor(float)`.
- Q2: The model input shape is `['s77', 3, 200, 200]`; therefore, the image dimensions are 200 × 200.
- Q3: The value `-1.056` was produced by the preprocessing implementation used during this homework run. Confirm the preprocessing steps against the exact course notebook instructions if they differ.
- Q4: Local ONNX inference returned a straight-hair probability of `0.728`.
- Q5: The Dockerfile uses the digest-pinned AWS Lambda Python 3.13 base image: `public.ecr.aws/lambda/python:3.13@sha256:0fc65c4c9bace18ce7cb5b670119b847140a9c1c45f2b24d06ce4e35bef0a9be`.
- Q6: The Dockerized Lambda Runtime Interface Emulator returned `straight_probability = 0.727697` and `straight = true`. This was tested locally with Docker; it was not deployed to AWS.

