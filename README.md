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

## Hosting: Google Cloud Run

The FastAPI app runs unchanged from the `Dockerfile`. The image bakes in the
speech model `OdyAsh/faster-whisper-base-ar-quran` so a cold start doesn't
re-download it from Hugging Face.

Deployment: every push to `main` triggers a Cloud Build build, which builds
the image and rolls out a new revision of the Cloud Run service. The service
settings below stay on the service between deploys; change them in the Cloud
Run console (Edit & deploy new revision), not in this repository.

| Setting | Value | Why |
| --- | --- | --- |
| Region | `europe-west1` | Tier 1 pricing |
| Memory / CPU | 2 GiB / 1 vCPU | Faster-Whisper model plus uploads |
| Min / max instances | 0 / 1 | Scale to zero; jobs are held in memory, so only one instance may run |
| Billing | Instance-based (CPU always allocated) | Jobs keep running after the `202` response |
| Request timeout | 300 s | Uploads only; alignment runs in the background |
| Authentication | Allow unauthenticated | The app checks its own Bearer key |

Secrets come from Secret Manager and are exposed as environment variables:

- `ALIGNMENT_API_KEY` (required): the Bearer key clients must send.
- `QF_CLIENT_ID`, `QF_CLIENT_SECRET` (optional): Quran Foundation API access.

Costs: with instance-based billing an instance is billed for as long as it is
up, including up to about 15 idle minutes before it scales to zero. Light use
stays inside Cloud Run's monthly free tier. Artifact Registry keeps only the
two newest images (its free tier is 0.5 GB). A budget alert on the billing
account emails when spending passes £1.

Local development:

```bash
docker build -t quran-studio-alignment-engine .
docker run --rm -p 8080:8080 -e PORT=8080 -e ALIGNMENT_API_KEY=local-dev-key quran-studio-alignment-engine
```
