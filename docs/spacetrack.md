# Optional Space-Track Lookup

Deployment and ephemeris fitting run 100% offline. If you also want to pull current catalog TLEs from Space-Track.org for comparison or bootstrapping, install the `[spacetrack]` extra:

=== "uv"

    ```bash
    uv sync --extra spacetrack
    uv run tle-tailor spacetrack --norad-id 25544
    ```

=== "pip"

    ```bash
    pip install 'tle-tailor[spacetrack]'
    tle-tailor spacetrack --norad-id 25544
    ```

By default, `tle-tailor spacetrack` asks for your username and a **hidden password** directly in the terminal, keeps them in memory for that lookup only, checksum-validates the response, and prints the two TLE lines without saving credentials to disk or reading shell history.

## Automated & non-interactive lookups

For scripts or workflows that already manage credentials via environment variables (`SPACETRACK_USER` / `SPACETRACK_PWD`) or a private `.env` file:

```bash
uv run tle-tailor spacetrack --norad-id 25544 --non-interactive
```

To save credentials cleanly into a locked-down (`0600` on POSIX) `.env` file, run:

```bash
# Prompts once and writes .env with owner-only permissions
uv run tle-tailor-login

# Verify local setup without hitting the network
uv run tle-tailor-login --check
```

Set `TLE_TAILOR_ENV_FILE` (or pass `--env-file PATH`) if you keep your `.env` outside the project root.

## Python helpers

From Python or notebooks (`tle_tailor.spacetrack_auth`):

- `prompt_spacetrack_client()` — prompts interactively in memory (ignores `.env` and environment variables).
- `get_spacetrack_client(env_file=None, *, prompt=True)` — reads `SPACETRACK_USER` / `SPACETRACK_PWD` from the environment or `.env`, prompting only if missing and `prompt=True`.
- `clear_spacetrack_session()` — discards the cached in-memory client.

!!! warning "Keep credentials private"
    Never commit `.env` files, paste passwords into notebooks, or print `SpaceTrackClient` objects in shared logs.
