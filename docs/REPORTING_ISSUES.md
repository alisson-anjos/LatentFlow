# Reporting a problem

> Back to [Documentation Index](./INDEX.md)

Pick the form that matches what you see. They ask for different things.

| What you see | Form | What matters most |
| :--- | :--- | :--- |
| A run fails, stops, runs out of memory or gives wrong results | **Workflow or training problem** | Issue Report + workflow file |
| Something overlaps, is cut off, does not respond or is not translated | **Interface or layout problem** | Screenshot or recording + browser and screen size |
| Something you would like LatentFlow to do | **Feature or model request** | The task, and references with licenses |

Not sure? If it happens without pressing Run, it is probably an interface problem.

## Getting the Issue Report

1. Reproduce the failure.
2. Open **Live Telemetry** (the bottom panel).
3. In **Engine Console**, press **Copy Issue Report**.
4. Paste it into the issue.

It contains the LatentFlow version, the engine, the progress and peak memory of the run, GPU, RAM and CPU, and the
console log. Do this before starting another run, which clears the console. For an older run, reopen it from the
run history first.

## Getting the workflow file

Press **Export Workflow JSON** in the top bar and drag the file into the issue. It holds the nodes, their settings
and their connections.

## Before you post

Logs and workflow files can contain folder names (which may include your user name), dataset captions and prompts.
Read them and remove what you do not want public. Never paste access tokens or passwords.

## Reviews and housekeeping (maintainers)

- **CodeRabbit** reviews pull requests once its GitHub app is installed on the repository; the rules are in `.coderabbit.yaml`.
- **On demand review:** add the `ai-review` label to a pull request. It needs the `ANTHROPIC_API_KEY` repository secret and is billed to that key.
- **Stale support:** issues labelled `question` are marked after 30 days without activity and closed 7 days later. Bugs and requests never expire.
