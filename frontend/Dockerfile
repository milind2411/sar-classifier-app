# ─────────────────────────────────────────────────────────────────────────────
# SAR Vision Frontend — Production Multi-Stage Dockerfile (Phase 23)
# ─────────────────────────────────────────────────────────────────────────────
#
# Stage 1 (builder): Install npm dependencies and produce a Vite production
#   build under /app/dist.  The VITE_API_BASE_URL is intentionally left as
#   a relative '/api' so the built bundle works behind any domain — the Nginx
#   proxy rewrites /api → http://backend:8000/api at runtime.
#
# Stage 2 (runtime): Copy only the static dist/ folder into an Alpine Nginx
#   image.  No Node.js runtime ships in the production image.
#
# Build args (optional overrides):
#   NODE_VERSION    Node.js image tag  (default: 20-alpine)
#   NGINX_VERSION   Nginx image tag    (default: 1.27-alpine)

ARG NODE_VERSION=20-alpine
ARG NGINX_VERSION=1.27-alpine

# ── Stage 1: Build ────────────────────────────────────────────────────────────
FROM node:${NODE_VERSION} AS builder

WORKDIR /app

# Install dependencies first (cached layer unless package*.json changes)
COPY package.json package-lock.json ./
RUN npm ci --prefer-offline

# Copy source and build
COPY . .
RUN npm run build

# ── Stage 2: Production Nginx Server ─────────────────────────────────────────
FROM nginx:${NGINX_VERSION} AS runtime

# Remove the default Nginx welcome page and config
RUN rm -rf /usr/share/nginx/html/* && rm /etc/nginx/conf.d/default.conf

# Copy the Vite build output
COPY --from=builder /app/dist /usr/share/nginx/html

# Copy our custom Nginx config (reverse-proxy /api → backend service)
COPY nginx.conf /etc/nginx/conf.d/sar-vision.conf

# Nginx listens on 80 (non-root friendly; Nginx master runs as root by default
# in the official Alpine image but the workers drop privileges automatically)
EXPOSE 80

# Run Nginx in the foreground (required for Docker)
CMD ["nginx", "-g", "daemon off;"]
