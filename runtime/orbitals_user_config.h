/* Orbitals PC Recomp, based on SwitchRecomp by MZ Labs. AGPL-3.0, see LICENSE.txt and NOTICE.txt. */
/* The Unreal user config layer the runtime writes for Orbitals (Orbitals/Saved/Config/Switch2/Game.ini), served over the RomFS. */
#ifndef ORBITALS_USER_CONFIG_H
#define ORBITALS_USER_CONFIG_H
void orbitals_user_config_ini(const char* key, const char* value);
/* the overlay root holding the generated Game.ini, NULL when nothing needs it; call once, after the ini is read */
const char* orbitals_user_config_overlay(void);
/* whether the RomFS served that Game.ini */
void orbitals_user_config_mounted(int mounted);
#endif
