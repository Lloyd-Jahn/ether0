# Harbor parity runner (original-benchmark side)

This directory adds the **original-benchmark side** of the parity experiment for the
Harbor adapter of ether0-benchmark
([harbor-index/adapters PR #13](https://github.com/harbor-index/adapters/pull/13),
`src/ether0-benchmark`). It runs the same CLI agent the Harbor side runs, on the same
problems, and scores the answers with **this repository's own reward code**
(`ether0.model_prompts.extract_answer_loose` +
`ether0.rewards.EVAL_FUNCTIONS[fxn](yhat, y=answer_info, test=True)`), exactly as in
ether0's published baseline.

The branch is based on commit `b77e0d8eb06f62c8528da72bff22d4c7fee11371`, the commit the
Harbor verifier pins.

## What is held identical to the Harbor side

| Aspect | Setting |
|--------|---------|
| Problems | `futurehouse/ether0-benchmark` test split @ `c7d5e59960087f360bc32a5006bb994324b38c35`, the 250 problems graded by `str_eval`, `product_eval`, `formula_eval`, `functional_group_eval` |
| Prompt | `LOOSE_XML_ANSWER_USER_PROMPT` + problem + the adapter's output-file sentence. `check_instructions.py` verifies the prompts are byte-identical to every generated Harbor `instruction.md` |
| Container | One fresh container per problem from `environment/Dockerfile` (identical to the adapter's task Dockerfile: `python:3.11-slim` with RDKit 2025.3.2 pre-installed). Agent runs use `environment/Dockerfile.codex`, which is that image plus Codex preinstalled with Harbor's own install steps. Both sides run Codex 0.166.0 from this image (on the Harbor side, Harbor's Codex agent also runs its standard install step in each trial, which reinstalls the same pinned version). Two differences from Harbor's runtime install do not affect the agent: apt uses `--no-install-recommends`, which skips e.g. `dbus`, whose post-install fails under rootless runtimes; and an optional `APT_MIRROR` is used only during the build, after which the original apt sources are restored |
| Network | As the adapter's `[agent] network_mode = "allowlist"`: during the agent run only the model endpoint is reachable. Each problem's container shares the network namespace of Harbor's own egress-control sidecar (the image Harbor builds for Docker/Podman allowlists); setup runs with open egress, then the sidecar's allowlist is set to the model host right before the agent runs |
| Agent | `codex exec --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check --model <model> --json --enable unified_exec -c model_reasoning_effort=<effort> -c web_search=disabled -- <prompt>` (Harbor adds `-c web_search=disabled` when the agent network is restricted), with `$CODEX_HOME/config.toml` = `openai_base_url` and `auth.json` = `OPENAI_API_KEY`, as Harbor's Codex agent configures it |
| Timeout | 1800 s agent timeout (the adapter's `[agent].timeout_sec`) |
| Scoring | `/app/answer.txt` scored with ether0's reward functions (`test=True`); a missing answer scores 0, and an exception during scoring leaves no reward (an infrastructure failure), as in the adapter's verifier |

## Results

All 250 problems, 3 runs per side, codex@0.166.0 + gpt-5-mini (reasoning effort medium), agent network
restricted to the model endpoint and Codex web search disabled on both sides; accuracy (%), mean ±
sample SEM:

| Side | Run 1 | Run 2 | Run 3 | Mean ± SEM |
|------|-------|-------|-------|------------|
| Original (this runner) | 34.0 | 32.4 | 28.8 | 31.73 ± 1.54 |
| Harbor adapter | 34.8 | 31.2 | 33.6 | 33.20 ± 1.06 |

These runs supersede an earlier set that ran with open agent network access and web search on both
sides (original 39.07 ± 0.74, Harbor 39.73 ± 0.27).

## Reproduce

```bash
# 1. Environment: this repository's locked dependencies
uv sync

# 2. Images (docker or podman)
docker build -t ether0-parity-env:latest harbor_parity/environment
docker build --build-arg BASE_IMAGE=ether0-parity-env:latest --build-arg CODEX_VERSION=0.166.0 \
  -f harbor_parity/environment/Dockerfile.codex -t ether0-parity-codex:0.166.0 harbor_parity/environment
# (optional) add --build-arg APT_MIRROR=https://<debian-mirror> if deb.debian.org is unreliable

# Harbor's egress-control sidecar (the agent-phase allowlist), built from the installed Harbor package
docker build -t harbor-egress-sidecar \
  "$(python -c 'import harbor, os; print(os.path.join(os.path.dirname(harbor.__file__), "environments/docker/harbor-docker-egress-control-sidecar"))')"

# 3. Credentials (OpenAI-compatible endpoint used for the parity runs)
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=...   # e.g. https://app.ppapi.ai/v1

# 4. One full run (repeat with run-2, run-3, ...)
cd harbor_parity
uv run python run_parity.py --run-name original-run-1 --runtime docker \
  --image ether0-parity-codex:0.166.0 --egress-image harbor-egress-sidecar --agent-network allowlist \
  --model gpt-5-mini --codex-version 0.166.0 \
  --reasoning-effort medium --n-concurrent 6 --results-dir results

# Optional: confirm prompts match a generated Harbor dataset
uv run python check_instructions.py /path/to/harbor/datasets/ether0-benchmark
```

Each run writes `results/<run-name>/<problem-id>/{instruction.md,codex.jsonl,answer.txt,result.json}`
and `results/<run-name>/summary.json`, which holds the accuracy over scored problems, the
infrastructure-failure count and the token totals. Infrastructure failures (no reward)
are rerun rather than counted as zeros. If the containers reach the internet through an HTTP
proxy, add the model host to `NO_PROXY` (`--container-env NO_PROXY=...`): during the agent run
the sidecar allows direct connections to the allowlisted host only.

### Harbor side (for comparison)

```bash
# In harbor-index/adapters, generate the tasks; --docker-image points at the same codex image
cd src/ether0-benchmark
uv run ether0-benchmark --output-dir ../../datasets/ether0-benchmark --docker-image ether0-parity-codex:0.166.0
cd ../..
harbor run -p datasets/ether0-benchmark -a codex --ak version=0.166.0 --ak reasoning_effort=medium \
  -m openai/gpt-5-mini -n 6
```
