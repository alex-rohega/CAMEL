# CAMEL — Live LoL Win-Probability Discord Bot

**CAMEL** monitors **`HaterNoobIntAcc#4040`** and **`goy manager#torah`** on **League of Legends (LAN / `la1`)**, predicts live-game win probabilities as soon as either player enters a match, merges alerts into a single embed when both appear in the same lobby (teammates or head-to-head), and follows up post-game with actual outcomes and calibration tracking in SQLite.

## Features

- **Automatic Live-Game Alerts**: Polls Riot `Spectator-V5` and sends a rich Discord embed with win probability, key driving factors, and full 5v5 rosters.
- **Shared Lobby Merging**: Automatically detects `same_team` (duo/teammates) and `head_to_head` (opponents) lobbies so CAMEL posts one unified alert instead of two duplicates.
- **Calibrated Logistic Prediction Model**: Evaluates all 10 players and all 10 champions — continuous Rank/MMR (Iron through Challenger LP), Empirical Bayes shrunk season winrate, difficulty- and role/autofill-adjusted champion mastery, recent form (winrate, streaks, KDA), detected teammate duo synergy & enemy rematches, team champion composition balance (AD/AP mix, frontline, engage, DPS), cross-team counter-draft matchups (armor/MR stacking, tank-shred, dive vs peel, engage vs poke, plus empirical patch champion/matchup stats), and Summoner's Rift Blue-side prior.
- **Post-Game Verification & Accuracy Tracking**: Polls `Match-V5` after games finish, replies to the original Discord prediction with the actual result + KDA, excludes `< 5 min` remakes, and tracks overall hit rate and Brier score in SQLite.
- **Slash Commands**:
  - `/predict [player]` — On-demand live prediction for tracked players or any `Name#Tag` on the configured platform.
  - `/status` — Live game status and ranked standing for tracked players.
  - `/accuracy` — CAMEL hit rate, average Brier score, streak, and per-player breakdown.
  - `/history [limit]` — Recent predictions with outcomes.

## Quick Setup

### 1. Create a Discord Bot & Invite It
1. Go to the [Discord Developer Portal](https://discord.com/developers/applications) and create an application named **CAMEL**.
2. Open **Bot**, click **Reset Token**, and copy your `DISCORD_TOKEN`.
3. Under **OAuth2 -> URL Generator**, select scopes **`bot`** and **`applications.commands`**.
4. Select bot permissions: **Send Messages**, **Embed Links**, **Read Message History**, and **View Channel**.
5. Open the generated URL to invite CAMEL to your Discord server.
6. Right-click your target alert channel in Discord (with Developer Mode enabled) and click **Copy Channel ID** for `DISCORD_CHANNEL_ID`.

### 2. Get a Riot Games API Key
1. Sign in at the [Riot Developer Portal](https://developer.riotgames.com/).
2. Generate/copy your `RIOT_API_KEY`.
   > **Note:** Riot Personal/Development keys expire every **24 hours**. When a key expires, CAMEL will post a one-time notice in Discord; update `RIOT_API_KEY` in `.env` and restart.

### 3. Install & Configure
```bash
uv venv
uv pip install -e ".[dev]"
cp .env.example .env
```
Edit `.env` and fill in `DISCORD_TOKEN`, `DISCORD_CHANNEL_ID`, and `RIOT_API_KEY`. (`RIOT_PLATFORM=la1` and `TRACKED_PLAYERS=HaterNoobIntAcc#4040,goy manager#torah` are preconfigured.)

### 4. Verify & Run
Run the built-in diagnostic check (validates `.env`, Riot key, Data Dragon, and both tracked Riot IDs without starting Discord):
```bash
.venv/bin/python -m camel --check
```

Start the bot:
```bash
.venv/bin/python -m camel
```

Run tests:
```bash
.venv/bin/pytest -v
```
