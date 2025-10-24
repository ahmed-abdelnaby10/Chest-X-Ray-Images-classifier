# API Documentation

## Health

GET /health

## Predict

POST /predict (multipart/form-data; field `file`)

## Predict Batch

POST /predict/batch (multipart/form-data; field `files` multiple)

Auth: Optional header `x-api-key: <API_KEY>`
Rate limiting: per-minute token bucket (IP-based)

## Choose model

in Query params set model=<\model name>
