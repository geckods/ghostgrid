#!/bin/bash
# Assetto Corsa straight from our own copy, with its own prefix, as the user whose Steam is logged in. No launcher, no clicks, nothing of the installed game is written.
# cfg/race.ini in the prefix says what runs. run.sh stop: ends only this copy. run.env beside this file (written by scripts/ac_film.py from local.json): W our folder, S Steam's, PROTON, SCREEN.
. "$(dirname "$0")/run.env"
[ "$1" = stop ] && { pkill -u "$(id -u)" -f "$(sed 's#[.]#[.]#g; s#/#[/\\\\]#g' <<<"$W/copy/acs.exe")"; exit 0; }
export HOME=$(getent passwd "$(id -u)" | cut -d: -f6) XDG_RUNTIME_DIR=/run/user/$(id -u) DISPLAY=${DISPLAY:-$SCREEN} STEAM_COMPAT_DATA_PATH=$W/run/prefix_c STEAM_COMPAT_CLIENT_INSTALL_PATH=$S STEAM_COMPAT_INSTALL_PATH=$W/copy \
  STEAM_COMPAT_APP_ID=244210 SteamAppId=244210 SteamGameId=244210 WINEDLLOVERRIDES="dwrite=n,b" DXVK_STATE_CACHE_PATH=$W/run STEAM_COMPAT_MOUNTS=$W DISABLE_VK_LAYER_VALVE_steam_fossilize_1=1
cd "$W/copy" && exec "$S/steamapps/common/SteamLinuxRuntime_sniper/_v2-entry-point" --verb=waitforexitandrun -- "$S/$PROTON" waitforexitandrun "$W/copy/acs.exe" > "$W/run/logs/run.log" 2>&1
