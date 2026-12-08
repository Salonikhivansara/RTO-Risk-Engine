
# Docker Setup – RTO Risk Engine

## Docker Image

Image Name: rto-risk-engine

## Docker Container

Container Name: rto-api

## Build Docker Image

```bash
docker build -t rto-risk-engine .
```

## Run Docker Container

```bash
docker run -d -p 8000:8000 --name rto-api rto-risk-engine
```

## Check Running Container

```bash
docker ps
```

## Open API Documentation

http://localhost:8000/docs

## Test Prediction

POST /score

Sample Result:

- RTO Risk: 71.46%
- Recommended Action: BLOCK COD

## Docker Logs

```bash
docker logs rto-api
```

## Status

Docker image built successfully.
Container running successfully.
FastAPI prediction tested successfully.


## Docker Image Verification

Image: rto-risk-engine:latest

Image ID: b6395ed68512

Disk Usage: 718 MB

Status: Successfully built and in use.
