# Quran Studio AI Alignment Engine

Python API foundation for Quran Studio AI.

## Current capabilities

- Secure Bearer API authentication
- Health endpoint
- Media-format validation
- Multipart upload validation
- Detection-settings validation
- Alignment-job creation
- Job-status retrieval
- Job cancellation

## Not implemented yet

- FFmpeg audio extraction
- Arabic speech recognition
- Full verified Quran corpus
- Surah and Ayah matching
- Word-level alignment
- Persistent jobs
- Caption-result generation

The service deliberately returns `not_ready` until the model and verified Quran
corpus are connected.

## Hosting: Cloudflare Containers

The FastAPI app runs unchanged inside the Docker image (`Dockerfile`). A small
Worker (`src/index.ts`) sits in front of it on Cloudflare and starts the
container on demand; it sleeps after 15 minutes without requests.

- Production: `main` is deployed by Workers Builds with `npx wrangler deploy`.
- Pull requests: Workers Builds creates a Worker Preview with its own URL and
  its own container (`npx wrangler preview`), posted as a PR comment.
- Requires the Cloudflare **Workers Paid** plan (Containers are not on Free).

Secrets (set in the dashboard under the Worker's Settings, separately for
Production and Previews, or with `npx wrangler secret put`):

- `ALIGNMENT_API_KEY` – Bearer key clients must send. The Worker refuses
  requests with `503` if it is missing.
- `QF_CLIENT_ID`, `QF_CLIENT_SECRET` – optional Quran Foundation API access.

Local development: `npm install`, then `npx wrangler dev` (needs Docker).