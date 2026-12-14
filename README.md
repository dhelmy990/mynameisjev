# mynameisjev

Use the Intelligence Module API to run registered decisions against text, MP3 recordings and images. OpenJev selects from named choices. Qwen returns structured data or free-form text.

The service runs on Linux with a local CPU inference worker. A single [llama.cpp b9670](https://github.com/ggml-org/llama.cpp/releases/tag/b9670) server hosts Qwen3.5-4B Q4_K_M and its vision projector. [OpenJev](https://github.com/jev-skills/openjev-multimodal) handles choice probabilities; [whisper.cpp](https://github.com/ggml-org/whisper.cpp) transcribes MP3s.

For `captain_kostas` field classification v1, the worker reads the category guide first and reuses that model checkpoint across findings. Changing the guide or running another decision makes the next field request warm it again. Each finding is scored separately; previous answers are not reused.

**Client setup:** use the HTTP endpoints directly, or install the CLI with `uv tool install git+https://github.com/dhelmy990/mynameisjev.git`. Ask the operator for the HTTPS base URL and set `INTELLIGENCE_URL`. For local testing the default URL is `http://127.0.0.1:8787`. See [operator setup](#operator-setup) to host the service.

If you already have an application key, start with [Discover registered suites](#discover-registered-suites). Configure questions only when onboarding an application or publishing a new version.

## Register an application

1. Ask the operator for `INTELLIGENCE_URL` and a single-use invitation for your application name. Load the invitation into `INTELLIGENCE_INVITE` through your secret manager.
2. Run `intelligence app register workforce` in a private session, replacing `workforce` with the approved name. HTTP clients can send `POST /v1/registrations` with the invitation as the bearer credential and `{"name":"workforce"}` as JSON.
3. Save the returned key as `INTELLIGENCE_API_KEY` in the application's secret store. The service displays it once. Clear `INTELLIGENCE_INVITE`.

Send `Authorization: Bearer <application-key>` on subsequent requests over HTTPS. The key selects the application and limits access to its configuration, inputs and jobs. Keep credentials out of repositories, agent transcripts and logs.

## Discover registered suites

```bash
intelligence suite list --json
intelligence suite show attendance --version 1 --json
```

Use `GET /v1/suites` to list names and versions. Fetch `GET /v1/suites/{name}/versions/{version}` and inspect `response_schema` for the required answer keys, types, nullable fields and choice IDs. Pin that version in your client and validate `result` against its schema.

## Configure instructions before publishing

The service applies instructions in this order for each question:

| Order | Field | Example |
| --- | --- | --- |
| 1 | `app_context` | Use local time and a 24-hour clock across the workforce application. |
| 2 | `suite_context` (optional) | For attendance, treat a shift crossing midnight as one shift. |
| 3 | `child_context` | Extract the first shift's start time. Return `null` if unavailable. |

Keep the source Markdown in your application's private configuration directory. The following commands run from that directory. Each `--file` reads a local file and uploads its text. The service stores the text in the application's private database records. You can run jobs from another machine without copying the files there.

```bash
intelligence app set-context workforce --file workforce.md
intelligence suite-context create attendance-rules --file attendance.md
intelligence child-context create shift-start --file shift-start.md
intelligence child-context create shift-end --file shift-end.md
intelligence child-context create overtime --file overtime.md
```

HTTP clients send `{"instructions":"..."}` to `PUT /v1/context`, `PUT /v1/suite-contexts/{name}` or `PUT /v1/child-contexts/{name}`. Use `shift-end.md` to define how to find the final shift's end and `overtime.md` to specify what counts as an explicit overtime report.

## Register a decision suite

Save this definition as `attendance.json`. Each key under `questions` becomes an answer key. Bind each question to its `child_context` here. Omit `suite_context` for suites that need only application and question instructions.

```json
{
  "suite_context": "attendance-rules",
  "questions": {
    "first_start": {
      "child_context": "shift-start",
      "model": "llm",
      "schema": {"type": ["string", "null"], "pattern": "^([01][0-9]|2[0-3]):[0-5][0-9]$"}
    },
    "last_end": {
      "child_context": "shift-end",
      "model": "llm",
      "schema": {"type": ["string", "null"], "pattern": "^([01][0-9]|2[0-3]):[0-5][0-9]$"}
    },
    "overtime": {
      "child_context": "overtime",
      "model": "jev",
      "choices": {"yes": "Explicitly reported", "no": "Explicitly denied", "unknown": "Not stated"}
    }
  }
}
```

```bash
intelligence suite create attendance --file attendance.json
intelligence suite show attendance --version 1 --json
```

HTTP clients send the definition to `POST /v1/suites/attendance/versions`. Save the version returned by the service. Publishing freezes all three instruction layers, choices and output schemas. Publish a new version to apply changes.

## Run all questions against one input

```bash
intelligence decide --suite attendance --version 1 \
  --audio shift.mp3 --image timesheet.jpg --image roster.png --wait --json
```

Authenticate every job submission, status check and result fetch with the application key. Each new job needs either fresh input (text, MP3 or both, optionally with images) or an existing `input_id` owned by the same application.

For uploads, send a JSON `request` part, one optional `audio` part and one `images` part per image. The following examples read the authorization header from standard input:

```bash
printf 'Authorization: Bearer %s\n' "$INTELLIGENCE_API_KEY" |
curl --fail-with-body "$INTELLIGENCE_URL/v1/jobs" --header @- \
  -F 'request={"decision_suite":"attendance","version":1,"text":"Monday attendance"};type=application/json' \
  -F 'audio=@shift.mp3;type=audio/mpeg' \
  -F 'images=@timesheet.jpg;type=image/jpeg' \
  -F 'images=@roster.png;type=image/png'
```

Example `202 Accepted` response:

```json
{"job_id":"job_93ac21","input_id":"inp_a82df1","status":"queued"}
```

Use the returned `job_id` to check progress and retrieve the result:

```bash
printf 'Authorization: Bearer %s\n' "$INTELLIGENCE_API_KEY" |
curl --fail-with-body "$INTELLIGENCE_URL/v1/jobs/job_93ac21" --header @-
```

`POST /v1/jobs` returns `202` with a `job_id` and `input_id`. Poll `GET /v1/jobs/{job_id}` until `completed`, `failed` or `cancelled`. The CLI's `--wait` does this and prints the completed job's `result`:

```json
{
  "decision_suite": "attendance",
  "version": 1,
  "answers": {
    "first_start": "07:43",
    "last_end": "16:12",
    "overtime": {
      "choice": "unknown",
      "probabilities": {"yes": 0.04, "no": 0.06, "unknown": 0.90}
    }
  }
}
```

Each question receives the same text, transcript and images. The service transcribes the recording once. A failed question sets the job to `failed` with its question key and error code. Treat `null` and `unknown` as valid answers when the schema allows them.

## Reuse inputs and run individual decisions

Save the `input_id` from a job or create an input with `POST /v1/inputs`. For example:

```bash
intelligence input create --audio shift.mp3 --image roster.png --wait --json
```

To run a different registered suite against the same transcript and images, send the saved `input_id`. This example assumes `payroll` version 1 belongs to the same application:

```bash
printf 'Authorization: Bearer %s\n' "$INTELLIGENCE_API_KEY" |
curl --fail-with-body "$INTELLIGENCE_URL/v1/jobs" --header @- \
  --json '{"decision_suite":"payroll","version":1,"input_id":"inp_a82df1"}'
```

For a fresh text-only job, replace `input_id` with `text` in the JSON body.

For a standalone decision, first register a named question with `POST /v1/decisions/{name}/versions`. For example, publish `{"child_context":"overtime","model":"jev"}` under `overtime-check`. Use the returned version in the job:

```json
{
  "decision": "overtime-check",
  "version": 1,
  "input_id": "inp_a82df1",
  "choices": {"yes": "Explicitly reported", "no": "Explicitly denied", "unknown": "Not stated"}
}
```

Standalone OpenJev jobs supply 2–255 choices. Standalone Qwen decisions use `model: "llm"` at registration with an optional `schema` for structured results. Omit the schema for free-form text. All jobs use the instructions bound at publication. Runtime context overrides are rejected.

## Handle errors

| Status | Action |
| --- | --- |
| `401` | Check the credential and ask the operator about key rotation. |
| `404` | Check the application, resource ID and pinned version. |
| `413` | Reduce the uploaded media size. |
| `422` | Check the request fields, choices and media format. |
| `429` | Wait for the interval in `Retry-After` before resubmitting. |

Record the request ID and job ID when reporting errors to the operator. Keep private inputs and results out of support messages.

## Operator setup

Use an unprivileged Linux account with Git, [uv](https://docs.astral.sh/uv/), Python 3.11+, CMake, a C++ compiler, Make, curl, tar, sha256sum and FFmpeg. The setup script builds the inference tools and downloads about 3.6 GB of checksum-verified models. Allow additional space for compilation.

```bash
git clone https://github.com/dhelmy990/mynameisjev.git
cd mynameisjev
uv sync --frozen --no-dev
source .venv/bin/activate
bash scripts/setup-models.sh
intelligence doctor
intelligence serve --profile default
```

Run `intelligence app create workforce` on the server to provision an application directly. For agent-led onboarding, run `intelligence app invite workforce` and pass the single-use invitation privately to the agent. Invitations expire after 15 minutes. Save new keys immediately. Set `INTELLIGENCE_URL` only when acting as a client; leave it unset for local administration.

For remote administration set `INTELLIGENCE_ADMIN_KEY` to a high-entropy secret of at least 32 ASCII characters on the server and the administrator's machine. Start with `intelligence serve --remote-admin` and expose the loopback gateway through an HTTPS reverse proxy. Preserve `Content-Length` on submissions. Give subscribing agents only their own invitations or app keys.

```bash
intelligence app list --json
intelligence app show workforce
intelligence app rotate-key workforce
intelligence app disable workforce
intelligence app enable workforce
intelligence queue status
intelligence logs --app workforce --since 24h --json
```

Rotation invalidates the old key immediately. Disabling pauses pending work. `intelligence app revoke workforce` permanently revokes the key and cancels unfinished jobs.

### Data and limits

Set `INTELLIGENCE_DATA_DIR` to an owner-only directory outside your checkout (mode `0700`). The default is `$XDG_DATA_HOME/intelligence` or `~/.local/share/intelligence`. Registered text and job records live in `intelligence.sqlite3`; uploaded media lives in `inputs/`. After transcription, the service deletes the original MP3. Inputs and results default to 24 hours of retention. Configure these independently with `INTELLIGENCE_INPUT_TTL_SECONDS` and `INTELLIGENCE_RESULT_TTL_SECONDS`.

The service appends request, job and retrieval metadata to `logs/audit.jsonl`. **Audit records remain until the operator removes or archives them.** The `--since` option filters displayed records. Use the UTC timestamp, application name and job ID to correlate submission, completion and retrieval.

Finish the request body within 60 seconds. HTTP `408` indicates an upload timeout. The gateway accepts two simultaneous submissions; retry `429` responses after the indicated delay.

Each upload accepts one MP3 up to 10 minutes and four PNG, JPEG or WebP images up to 12 megapixels each. Each file is limited to 10 MiB. A suite supports 64 questions, with 16 KiB per instruction and 512 KiB for the expanded publication. Model context limits still apply. Each application can have 16 outstanding jobs, with 64 across the service. Cancel a job with `intelligence job cancel JOB_ID` or `DELETE /v1/jobs/{job_id}`.

### CPU tuning

Stop the service first. Place a recording of “The number is seven” at `benchmark.mp3` inside the data directory. Run `intelligence benchmark --json` on the Latitude 3420. The benchmark compares CPU thread and batch settings on text, MP3 with an image, and a mixed decision suite. If the measured settings qualify, start with `intelligence serve --profile latitude-3420`. Otherwise keep `--profile default`. Both profiles use the same model and API.

## Deploy a release remotely

On the configured server, production follows the latest stable GitHub release published by `dhelmy990`. Regular pushes, drafts and prereleases leave the running service alone. From any network, push your tested commit and publish a new `vMAJOR.MINOR.PATCH` release on the [Releases page](https://github.com/dhelmy990/mynameisjev/releases/new), targeting `development`. Or, from the repository with the owner’s GitHub CLI login:

```bash
git push origin development
gh release create v0.1.1 --target "$(git rev-parse HEAD)" --generate-notes
```

Choose a new version number each time. GitHub Actions tests the exact release commit. The server checks GitHub approximately every five minutes, stages a separate Python environment with `uv.lock`, waits for an idle queue, and restarts the API. Expect a short interruption while the models load. The updater checks the local `/v1/me` authentication challenge. Failed startup restores the previous environment; publish a new release to retry.

The server retains its existing models, binaries, application database and audit log. Deploy backward-compatible database changes only: automatic rollback switches application code, not database contents. The updater and systemd units are host-managed; changing them requires separate operator review. No GitHub runner or deployment key is installed on the server.

On the host, inspect the last deployment or trigger a check immediately:

```bash
cat ~/.local/share/intelligence/deployment.json
journalctl --user -u intelligence-update.service -n 30
systemctl --user start intelligence-update.service
```

To roll back remotely after a successful deployment, publish a **new** stable release targeting a known-good commit that contains the release workflow. Keep the prior release tag unchanged.
