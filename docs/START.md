# Starting the build

This page is for Tuna, the owner of the study. It covers the steps you take yourself, outside Claude Code, and the prompts you paste into Claude Code. Claude Code reads `CLAUDE.md` on its own, and `docs/SPEC.md` and `docs/PLAN.md` hold everything else.

The build follows `docs/PLAN.md`: about 30 minutes of setup, then seven working days of Claude Code work. You are needed at five checkpoints (section 3), at roughly one per day.

## 1. Before the first session

Allow about an hour. The commands are for Windows PowerShell. Open a new terminal after each install so that the PATH picks it up.

1. **Install the tools.**
   - Git for Windows: `winget install --id Git.Git -e`. Claude Code also uses its Git Bash as its shell.
   - uv, which installs Python 3.12 and every package from `uv.lock`: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`.
   - GitHub CLI, optional, which lets Claude Code watch CI: `winget install --id GitHub.cli -e`, then `gh auth login`.
   - Claude Code: `irm https://claude.ai/install.ps1 | iex`, then `claude --version` in a new terminal. It needs a Claude Pro, Max, Team or Enterprise plan, or a Console account, and asks you to log in on first start.
   - IB Gateway, stable channel, from Interactive Brokers, for the price download (SPEC 3.1, amendment A1). Log in with your IBKR account; under Configure, Settings, API, keep Read-Only API checked and the socket port at 4001 (live login) or 4002 (paper login). The account needs market data permission for the eleven ETFs.
2. **Set your git identity**, once: `git config --global user.name "Your Name"` and `git config --global user.email "you@example.com"`.
3. **Create an empty GitHub repository** called `regime-beta`, with no README, licence or `.gitignore`, because the scaffold has its own. Keep it private until v1.0.0 if you prefer.
4. **Unzip** `regime-beta.zip` into a working folder such as `C:\Users\<you>\code\regime-beta`. Avoid a folder that OneDrive or another sync tool watches: the virtual environment and the data are large, and sync tools lock files.
5. **Check the network.** Your machine must reach the Kenneth French Data Library (`mba.tuck.dartmouth.edu`) and Interactive Brokers through a logged-in IB Gateway. A VPN or firewall that blocks either makes `fetch` fail on Day 1.
6. **Make the remaining design calls now.** Until the pre-registration tag, changing a decision costs nothing. After it, the change needs a written amendment. These are the calls most worth a second look:
   - `min_regimes = 3`: RQ1 and RQ3 use at least three regimes, because BIC never found three in simulation (SPEC 8.1, 8.13). Setting it to 1 returns to BIC's choice everywhere.
   - HC3 errors and one regression per sector for the composition-break tests (SPEC 8.9).
   - The data-vintage lock: after the first download the data cannot be refreshed without an amendment (SPEC 3.5, 9.9).
   - The fixed choices of SPEC 8.11:
     - the smallest change of interest, 0.10;
     - the primary sectors XLU, XLP and XLV;
     - the test period from 2025-01-02;
     - the end date 2026-08-31;
     - the seven robustness and ablation runs of SPEC 9.7.

   If you want a change, tell Claude Code in the first session, before checkpoint 1.

## 2. The first session

Open PowerShell in the project folder and run `claude`. Paste the kickoff prompt of section 5.

Claude Code asks before it edits files or runs commands. Approve as it goes. Once you trust the flow, `Shift+Tab` switches the permission mode. It will ask you for the URL of your GitHub repository.

## 3. Your checkpoints

Claude Code stops at each of these and waits for your explicit "go" (PLAN.md, Checkpoints):

| # | When | What you check | Then |
|---|---|---|---|
| 1 | End of Day 0, before the pre-registration tag | CI is green on GitHub; you are content with the design calls of step 6 | say go: it runs `prereg --init`, commits `prereg.lock`, tags `prereg-v7` and pushes both |
| 2 | Day 1, before the first real download | the tag `prereg-v7` is visible on GitHub | say go |
| 3 | Day 1, after the download, before the data vintage is recorded | the QA report: no FAIL; last date 2026-08-31; lag-0 alignment correlation above 0.9; daily standard deviations between 0.7 and 3% | say go: it records the vintage in `prereg.lock` and commits; then back up `data/raw/` (section 4) |
| 4 | Day 5, after the first real fit | the smoke expectations of PLAN Day 5; the selection table; BIC's K and the analysis model (status "raised" is expected) | say go, or ask |
| 5 | Day 7, before the v1.0.0 tag | the README results, the figures and the limitations; two runs with identical checksums | say go |

Claude Code also stops whenever a locked decision looks wrong to it. It then proposes an amendment, saying what would change, why, and whether any result has been seen. Agree only if the reason would have convinced you before you saw any results.

## 4. What only you can do

- **Own the pre-registration.** The tag and the data-vintage commit are your commitments. After the tag, nobody changes SPEC sections 1 to 8 or a config value without an amendment in SPEC section 15. After checkpoint 3, nobody runs `fetch --refresh`; the code refuses it, so do not work around it.
- **Back up `data/raw/`** after checkpoint 3, to a private place such as a personal cloud folder. Git never sees these files, because market data from Interactive Brokers may not be redistributed, and the locked vintage cannot be downloaded again. If they are lost, the study can only be rebuilt from a new vintage, under an amendment.
- **Keep the machine awake** during long runs. A full `regime-beta all` takes up to 30 minutes; the seven robustness runs take a few hours together.
- **Read the results the way the design analysis says** (SPEC 8.13):
  - BIC's number of regimes is a lower bound;
  - "inconclusive" is the expected class for changes below about 0.15, so read the exclusion bound;
  - for RQ3, the comparison with the model without regimes is the one that speaks to regimes.
- **Decide what to publish**: the repository's visibility, the README narrative, the stretch tasks of PLAN (X0 to X4), and any write-up.

## 5. The kickoff prompt

Paste this into the first session:

```
You are building regime-beta, a pre-registered research project, from the scaffold in this folder. CLAUDE.md, docs/SPEC.md (version 7) and docs/PLAN.md (version 7) are the complete brief. Read all three in full before you change anything; SPEC.md is long, so read it in parts until you have seen every line.

How to work:
- Follow docs/PLAN.md in order, task by task, from Day 0. For numerical code, write the listed tests first. A task is done when its "Done when" line holds; tick its box in the same commit.
- One commit per task, with the task id in the message (for example "D4: build_panel and data_id (T11)"). Before every commit, uv run ruff check ., uv run ruff format --check . and uv run pytest must all pass.
- SPEC.md is the source of truth. SPEC sections 1 to 8 and every config except configs/smoke.toml are a pre-registration: never change them, never loosen a test or a tolerance to make it pass, and never run regime-beta fetch --refresh once the data vintage is recorded. If something there looks wrong, stop, explain it to me and propose an amendment as SPEC 9.9 describes; change nothing until I agree.
- Ask before adding a dependency. Never commit data/. Keep console output ASCII; this machine runs Windows.
- A failing statistical test or a surprising number is a finding: find out why and tell me; never tune it away.
- Long commands (a full fit, regime-beta all, the robustness runs) take up to 30 minutes: run them in the background and follow their logs.
- Stop and wait for my explicit "go" at the five checkpoints listed at the top of docs/PLAN.md, and give me a short report at the end of each PLAN day: tasks done, tests passing, anything that worried you, what comes next.

Start with Day 0. This folder is not a git repository yet. Do S0.1 and S0.2 (git init on a branch called main, commit the scaffold unchanged, uv sync, uv run pytest, uv run ruff check .), then ask me for the URL of the empty GitHub repository I created, add it as origin, push, and check that CI passes (S0.3). Then stop at checkpoint 1 and wait.
```

## 6. Later sessions

A session fills up over a long day. Start each new day with a fresh session (`claude`, or `/clear` in a running one) and paste:

```
Continue building regime-beta. Read CLAUDE.md, then git log --oneline -20 and the next unticked task in docs/PLAN.md, and the SPEC sections it cites. Carry on from that task with the same rules as before: tests first for numerical code, one commit per task with ruff and pytest clean, no change to SPEC sections 1 to 8 or to a config without an amendment I agreed to, no fetch --refresh once the data vintage is recorded, and a stop for my "go" at every checkpoint listed at the top of docs/PLAN.md.
```

`claude -c` instead continues the most recent conversation in the folder, which suits a short break better than a new day.
