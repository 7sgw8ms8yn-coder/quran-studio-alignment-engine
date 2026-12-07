# Quran Studio AI Alignment Engine

FastAPI service that recognises a Quran recitation in an audio or video file
and aligns it to the verified Quran text, down to word timings. Speech
recognition uses Faster-Whisper with the Quran-tuned model
`OdyAsh/faster-whisper-base-ar-quran`.

## API

Every endpoint except `/` and `/health` needs `Authorization: Bearer <key>`,
where the key is `ALIGNMENT_API_KEY`. If that setting is missing, those
endpoints answer `503` rather than accepting any key.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Status, whether the Quran corpus and speech model are loaded |
| `POST /quran/align-audio` | Upload a recitation (`file`); returns `202` and a job ID, processing continues in the background |
| `GET /jobs/{job_id}` | Job status and progress |
| `GET /jobs/{job_id}/result` | Progress, or the alignment result once completed |
| `POST /jobs/{job_id}/cancel` | Cancel a job |
| `POST /quran/align-audio-sync` | Align in the same request (short files) |
| `GET /quran/{surah}/{ayah}`, `GET /quran/search` | Look up the verified text |
| `GET /speech/model-status` | Speech model name, device, and whether it has loaded |
| `POST /jobs` | Upload with detection settings (`file`, `settings`) |

Accepted formats: mp3, wav, m4a, aac, ogg, flac, mp4, mov, mkv, webm, avi, m4v.
Interactive documentation is served at `/docs`.

The speech model loads on the first transcription request, so `/health`
reports `not_ready` with `model_loaded: false` until then.

Jobs are kept in memory: they are lost when the process restarts, and every
request must reach the same process. Run a single instance.

## Settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `ALIGNMENT_API_KEY` | none (required) | Bearer key clients send |
| `WHISPER_MODEL_NAME` | `OdyAsh/faster-whisper-base-ar-quran` | Faster-Whisper model to load |
| `MAXIMUM_UPLOAD_MB` | `50` | Largest accepted upload |
| `TEMPORARY_DIRECTORY` | `/tmp/quran-studio` | Working files |
| `QF_CLIENT_ID`, `QF_CLIENT_SECRET`, `QF_ENV` | unset | Quran Foundation API access for `quran_foundation_service`; not used by any endpoint yet |

The Docker image downloads `WHISPER_MODEL_NAME` at build time (override with
`--build-arg WHISPER_MODEL_NAME=...`), so a starting container never downloads
the model.

## Hosting: Cloudflare Containers

A small Worker (`src/index.ts`) sits in front of one container built from the
`Dockerfile`. The container starts on the first request and sleeps after 15
minutes without requests; `max_instances` is 1 because jobs are held in memory.

- URL: `https://quran-studio-alignment-engine.prohfile.workers.dev`
- Requires the Cloudflare Workers Paid plan (Containers are not on Free).
- Deploys: Workers Builds deploys every push to `main`. Preview builds are off,
  so pull requests start no containers.
- Build settings (Worker → Settings → Build): build command `npm install`,
  deploy command `npx wrangler deploy`, build variable
  `SKIP_DEPENDENCY_INSTALL=1`. Without that variable the build machine tries
  to install `requirements.txt` outside Docker and stalls.

Secrets, under the Worker's Settings → Variables and Secrets:

- `ALIGNMENT_API_KEY` (required). The Worker answers `503` while it is missing.
- `QF_CLIENT_ID`, `QF_CLIENT_SECRET` (optional).

The container receives these when it starts. Changing a secret redeploys the
Worker, and the Worker then restarts a running container that was started with
different settings, which drops any jobs in progress.

## Local development

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest
```

Run the API in Docker:

```bash
docker build -t quran-studio-alignment-engine .
docker run --rm -p 8000:8000 -e ALIGNMENT_API_KEY=local-dev-key quran-studio-alignment-engine
```

Run it behind the Worker as on Cloudflare: `npm install`, then
`npx wrangler dev` (needs Docker).
