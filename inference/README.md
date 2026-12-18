# CatAI inference service (Vercel + Backblaze B2)

This folder is a separately deployable Vercel Python project. Set the Vercel
project **Root Directory** to \`inference\` in the CatAI repository. It uses
NumPy for inference rather than shipping the training-only PyTorch dependency
inside the serverless function.

## Runtime environment variables

Configure these in the inference Vercel project (Production and Preview as
appropriate):

- \`CATAI_API_SECRET\`: long random bearer secret shared only with Banana Data Center.
- \`B2_ENDPOINT_URL\`: Backblaze S3-compatible endpoint. The runtime accepts
  either the bare hostname \`s3.us-east-005.backblazeb2.com\` or the full URL
  \`https://s3.us-east-005.backblazeb2.com\`; do not include bucket/object paths.
- \`B2_REGION\`: region matching the B2 endpoint, e.g. \`us-east-005\`.
- \`B2_KEY_ID\`: restricted Backblaze application key ID with read access to the model bucket.
- \`B2_APPLICATION_KEY\`: matching restricted application key.
- \`B2_BUCKET_NAME\`: private bucket holding CatAI checkpoints.
- \`CATAI_MODEL_KEY\` (optional): active manifest key, default
  \`ai/models/current.json\`.
- \`CATAI_MODEL_IDLE_SECONDS\` (optional): local model cache idle timeout,
  default 60 seconds (minimum 15).

Do not expose any of these values to browser code. The bucket should stay
private and the runtime key should have read-only access.

## Publish secrets in GitHub Actions

Add the following Actions secrets to the CatAI repository before dispatching
the full training workflow:

- \`B2_KEY_ID\`
- \`B2_APPLICATION_KEY\`
- \`B2_BUCKET_NAME\`
- \`B2_ENDPOINT_URL\`
- \`B2_REGION\`

The workflow exports both the original training checkpoint
(\`ai/models/catai-sft.pt\`, optimizer state included for future fine-tuning)
and a compact inference bundle. It uploads the inference bundle under a
commit-specific key, verifies byte count and SHA-256, and only then updates
\`ai/models/current.json\` to point to the new revision.

## Request contract

POST to \`/api/generate\` with a private bearer token:

\`\`\`json
{
  "messages": [
    {"role": "system", "content": "You are CatAI, an honest and helpful assistant."},
    {"role": "user", "content": "Hello"}
  ],
  "max_new_tokens": 160,
  "temperature": 0.8,
  "top_k": 40,
  "stream": true
}
\`\`\`

When \`stream: true\` is included, the endpoint returns Server-Sent Events:
\`delta\` events contain incremental text, \`done\` carries the final result and model
metadata, and \`error\` describes a generation failure. The regular JSON response
remains available when streaming is not requested. The runtime accepts \`file\`
messages for uploaded text and code content.

Streaming uses adaptive text flushes: it sends the first visible text promptly,
then batches small token groups while flushing at punctuation and natural line
breaks. This reduces tiny network writes without waiting for the full response.

The response contains \`text\`, \`model_revision\`, \`tokens_in\`,
\`tokens_out\`, \`context_limit\`, and \`metrics\` with tokenization, prefill,
model-load time, first-token latency, decode time, throughput, and stream flush counts. The endpoint
does not save conversations;
Banana Data Center owns the authenticated conversation history in Upstash.

## Chunked logical context

The inference service accepts up to 10,000 messages in a request body of at
most 4 MiB, with each message capped at 1,000,000 characters. The runtime keeps
a **200,000-token logical history budget** and divides historical message
content into 1,024-token storage chunks. It ranks 256-token excerpts against
the latest user message, then assembles the most relevant excerpts in their
original chronological order.

This is retrieval-augmented context, not a 200,000-token transformer attention
window. The model still receives no more than the `max_seq_len` stored in its
checkpoint (currently commonly 1,024 tokens). System instructions and the
latest message take priority; older history is selected by lexical relevance
with a small recency preference. If history exceeds 200,000 tokens, the oldest
content is trimmed first. The `contextUsage.logicalContext` object reports
the logical token count, truncation state, storage chunks, selected chunks,
and retrieved tokens. The existing `contextUsage.limit` continues to report
the actual checkpoint inference window.

The endpoint is stateless and does not archive history itself. The caller
must send the conversation history it wants searched on each request; Banana
Data Center remains responsible for durable conversation storage.

## Generation performance

The NumPy runtime uses preallocated per-layer key/value buffers, top-K-only
sampling, incremental decoding, and rank-priority BPE merges. Model loading and
cache lifecycle are protected by a short lock; independent requests can run
in parallel against the immutable loaded weights. Active generations prevent
idle eviction until they finish. Prompt fitting retains the system prompt and
newest whole messages before truncating the newest message as a last resort.

Conversation-prefix KV caching is intentionally not enabled yet: the inference
request contract currently has no authenticated conversation identifier, and
sharing cached conversation state without that identity would be unsafe.

## Local cache behavior

The active manifest is read only when a model needs to be loaded. The selected
bundle downloads into the function's temporary directory, is SHA-256 verified,
and is loaded into process memory. After 60 seconds of inactivity, a best-effort
timer clears the in-memory arrays and unlinks the local model file. A request
also checks for an expired cache before loading. Vercel may freeze or recycle a
function without running cleanup hooks; temporary storage is never authoritative,
and a future cold start downloads the active model again.

## Important scope

The checkpoint's active attention window remains whatever `max_seq_len` was
recorded during training (for example, 1,024 tokens). The 200k feature is a
logical conversation-history capacity implemented with chunking and retrieval;
it does not extend the transformer's positional range or make it attend to all
200k tokens simultaneously. A genuinely larger active window still requires
model architecture, positional-encoding, memory, and training changes.
