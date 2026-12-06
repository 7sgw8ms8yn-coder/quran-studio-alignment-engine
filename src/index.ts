import { Container, getContainer } from "@cloudflare/containers";

interface Env {
  ALIGNMENT_ENGINE: DurableObjectNamespace<AlignmentEngine>;
  ALIGNMENT_API_KEY?: string;
  MAXIMUM_UPLOAD_MB?: string;
  ENVIRONMENT?: string;
  QF_CLIENT_ID?: string;
  QF_CLIENT_SECRET?: string;
  QF_ENV?: string;
}

/**
 * Runs the existing FastAPI app (see Dockerfile) on Cloudflare Containers.
 * The container sleeps after a period with no requests and wakes on the next one.
 */
export class AlignmentEngine extends Container<Env> {
  defaultPort = 8000;
  sleepAfter = "15m";

  constructor(ctx: DurableObjectState<{}>, env: Env) {
    super(ctx, env);
    this.envVars = {
      PORT: "8000",
      ALIGNMENT_API_KEY: env.ALIGNMENT_API_KEY ?? "",
      MAXIMUM_UPLOAD_MB: env.MAXIMUM_UPLOAD_MB ?? "50",
      ENVIRONMENT: env.ENVIRONMENT ?? "production",
    };
    // Optional Quran Foundation API credentials, only passed when set.
    for (const name of ["QF_CLIENT_ID", "QF_CLIENT_SECRET", "QF_ENV"] as const) {
      const value = env[name];
      if (value) this.envVars[name] = value;
    }
  }
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    if (!env.ALIGNMENT_API_KEY) {
      return Response.json(
        { detail: "Service is not configured: ALIGNMENT_API_KEY secret is missing." },
        { status: 503 },
      );
    }
    // Single named instance so job status lookups reach the container that ran the job.
    return getContainer(env.ALIGNMENT_ENGINE, "main").fetch(request);
  },
} satisfies ExportedHandler<Env>;
