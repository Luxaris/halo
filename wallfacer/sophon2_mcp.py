"""mcp_env's episode server on sophon2.Episode2, so a Panel X row runs its firstlook plan (any other row runs as
Episode does). Same arguments as `python -m wallfacer.mcp_env`; started by wallfacer.sophon2_run."""

from __future__ import annotations

from wallfacer import mcp_env
from wallfacer.sophon2 import Episode2

mcp_env.Episode = Episode2  # EpisodeServer builds its episode through this module global

if __name__ == "__main__":
    mcp_env.main()
