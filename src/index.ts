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

// Storage key for a hash of the settings the running container was started with.
const STARTED_WITH = "startedWithSettings";

/**
 * Runs the existing FastAPI app (see Dockerfile) on Cloudflare Containers.
 * The container sleeps after a period with no requests and wakes on the next one.
 */
export class AlignmentEngine extends Container<Env> {
  defaultPort = 8000;
  sleepAfter = "15m";

  private settingsChecked = false;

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

  override async onStart(): Promise<void> {
    await this.ctx.storage.put(STARTED_WITH, await this.settingsHash());
  }

  /**
   * Settings reach the container only when it starts, so a secret changed in the
   * dashboard would otherwise be ignored until the container next went to sleep.
   * Restart a container that was started with different settings. This runs once
   * per Durable Object instance, which Cloudflare recreates after every deploy,
   * including a secret change. Restarting drops in-memory jobs.
   */
  async restartIfSettingsChanged(): Promise<void> {
    if (this.settingsChecked) return;
    this.settingsChecked = true;

    const startedWith = await this.ctx.storage.get<string>(STARTED_WITH);
    const current = await this.settingsHash();
    if (startedWith === current) return;

    if (this.ctx.container?.running) {
      await this.destroy();
    }
  }

  private async settingsHash(): Promise<string> {
    const settings = JSON.stringify(Object.entries(this.envVars ?? {}).sort());
    const digest = await crypto.subtle.digest(
      "SHA-256",
      new TextEncoder().encode(settings),
    );
    return [...new Uint8Array(digest)]
      .map((byte) => byte.toString(16).padStart(2, "0"))
      .join("");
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
    const engine = getContainer(env.ALIGNMENT_ENGINE, "main");
    await engine.restartIfSettingsChanged();
    return engine.fetch(request);
  },
} satisfies ExportedHandler<Env>;
