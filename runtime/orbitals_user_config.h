/* Orbitals PC Recomp, based on SwitchRecomp by MZ Labs. AGPL-3.0, see LICENSE.txt and NOTICE.txt. */
/* The Unreal user config layer the runtime writes for Orbitals (Orbitals/Saved/Config/Switch2/Game.ini), served over the RomFS. */
#ifndef ORBITALS_USER_CONFIG_H
#define ORBITALS_USER_CONFIG_H
#define ORBITALS_USER_GAME_INI "Orbitals/Saved/Config/Switch2/Game.ini"   /* its RomFS path */
void orbitals_user_config_ini(const char* key, const char* value);
/* the overlay root holding the generated Game.ini, NULL when nothing needs it; call once, after the ini is read. served: the host
   file an earlier overlay serves at ORBITALS_USER_GAME_INI (or NULL), whose text goes first so it keeps applying */
const char* orbitals_user_config_overlay(const char* served);
/* whether the RomFS served that Game.ini */
void orbitals_user_config_mounted(int mounted);
#endif
