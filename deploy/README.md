# AWS Deployment Guide

Two options: **EC2 with Docker Compose** (simple, GPU) or **ECS Fargate** (managed, no GPU — CPU inference).

## Option A: EC2 with GPU (Recommended)

Best for: GPU inference, simplest setup, full control.

### 1. Launch EC2 Instance

- **AMI**: Deep Learning AMI GPU PyTorch (Ubuntu) — pre-installed NVIDIA drivers + Docker
- **Instance type**: `g4dn.xlarge` (1x T4 GPU, 4 vCPU, 16GB RAM) — ~$0.526/hr
- **Storage**: 50GB gp3
- **Security group**: Open ports 80, 443, 22

### 2. Connect and Clone

```bash
ssh -i your-key.pem ubuntu@<ec2-ip>

git clone https://github.com/<your-username>/Lung-Phribosis.git
cd Lung-Phribosis
```

### 3. Add Model Weights

Weights are gitignored. Transfer them:

```bash
# From your local machine:
scp -i your-key.pem backend/weights/best.pth ubuntu@<ec2-ip>:~/Lung-Phribosis/backend/weights/
scp -i your-key.pem backend/weights/train_config.json ubuntu@<ec2-ip>:~/Lung-Phribosis/backend/weights/
```

### 4. Configure Environment

```bash
cp .env.example .env
nano .env
```

Set:
```
LUNG_FIBROSIS_APP_ENV=production
LUNG_FIBROSIS_API_KEY=<generate-with: python3 -c "import secrets; print(secrets.token_urlsafe(32))">
LUNG_FIBROSIS_FRONTEND_ORIGINS=http://<ec2-ip>:3000
LUNG_FIBROSIS_TRUSTED_HOSTS=<ec2-ip>,localhost
LUNG_FIBROSIS_ALLOW_DOCS=false
LUNG_FIBROSIS_LOG_LEVEL=WARNING
NEXT_PUBLIC_API_URL=http://<ec2-ip>:8000
NEXT_PUBLIC_SITE_URL=http://<ec2-ip>:3000
```

### 5. Deploy

```bash
docker compose up -d --build
```

Verify:
```bash
curl http://localhost:8000/health/ready
```

### 6. (Optional) Add HTTPS with Caddy

```bash
sudo apt install caddy
```

Create `/etc/caddy/Caddyfile`:
```
yourdomain.com {
    reverse_proxy localhost:3000
}

api.yourdomain.com {
    reverse_proxy localhost:8000
}
```

```bash
sudo systemctl restart caddy
```

Update `.env`:
```
LUNG_FIBROSIS_FRONTEND_ORIGINS=https://yourdomain.com
LUNG_FIBROSIS_TRUSTED_HOSTS=yourdomain.com,api.yourdomain.com
NEXT_PUBLIC_API_URL=https://api.yourdomain.com
NEXT_PUBLIC_SITE_URL=https://yourdomain.com
```

Rebuild frontend (NEXT_PUBLIC_ vars are baked at build time):
```bash
docker compose up -d --build frontend
```

---

## Option B: ECS Fargate (CPU-only)

Best for: managed infrastructure, auto-scaling, no GPU needed.

> Note: Fargate has no GPU support. Inference runs on CPU (~500ms/image vs ~50ms on GPU). Fine for low traffic.

### 1. Push Images to ECR

```bash
aws ecr create-repository --repository-name lung-fibrosis-backend
aws ecr create-repository --repository-name lung-fibrosis-frontend

# Login
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <account-id>.dkr.ecr.us-east-1.amazonaws.com

# Build and push
docker build -t lung-fibrosis-backend ./backend
docker tag lung-fibrosis-backend:latest <account-id>.dkr.ecr.us-east-1.amazonaws.com/lung-fibrosis-backend:latest
docker push <account-id>.dkr.ecr.us-east-1.amazonaws.com/lung-fibrosis-backend:latest

docker build -t lung-fibrosis-frontend ./frontend \
  --build-arg NEXT_PUBLIC_API_URL=https://api.yourdomain.com \
  --build-arg NEXT_PUBLIC_SITE_URL=https://yourdomain.com
docker tag lung-fibrosis-frontend:latest <account-id>.dkr.ecr.us-east-1.amazonaws.com/lung-fibrosis-frontend:latest
docker push <account-id>.dkr.ecr.us-east-1.amazonaws.com/lung-fibrosis-frontend:latest
```

### 2. Create ECS Task Definition

Use `deploy/ecs-task-definition.json` as a starting point. Update:
- ECR image URIs
- Environment variables
- Secrets ARNs (for API key via AWS Secrets Manager)

### 3. Create ECS Service

```bash
aws ecs create-cluster --cluster-name lung-fibrosis

aws ecs create-service \
  --cluster lung-fibrosis \
  --service-name backend \
  --task-definition lung-fibrosis-backend \
  --desired-count 1 \
  --launch-type FARGATE \
  --network-configuration "awsvpcConfiguration={subnets=[subnet-xxx],securityGroups=[sg-xxx],assignPublicIp=ENABLED}"
```

### 4. Add ALB + HTTPS

Create an Application Load Balancer with:
- HTTP (80) → redirect to HTTPS
- HTTPS (443) → target group on port 8000 (backend) or 3000 (frontend)
- ACM certificate for your domain

---

## Cost Estimates

| Setup | Instance | Monthly Cost |
|---|---|---|
| EC2 g4dn.xlarge (on-demand) | 1x T4 GPU | ~$380/mo |
| EC2 g4dn.xlarge (spot) | 1x T4 GPU | ~$115/mo |
| EC2 g4dn.xlarge (reserved 1yr) | 1x T4 GPU | ~$230/mo |
| ECS Fargate (2 vCPU, 4GB) | CPU only | ~$70/mo |
