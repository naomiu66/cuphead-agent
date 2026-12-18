using CupheadRLPlugin.Input.InputBridge;
using HarmonyLib;

// All gameplay input in Cuphead goes through Rewired.Player (int action ids == (int)CupheadButton):
//   LevelPlayerMotor / LevelPlayerWeaponManager -> player.input.actions.GetButton*(id)
//   PlayerInput.GetAxisInt/GetAxis              -> actions.GetAxis(0 / 1)
//   CupheadInput.AnyPlayerInput.GetButton*       -> Rewired.Player.GetButton*(id)
// so patching Rewired.Player covers both in-level control and menus.

[HarmonyPatch(typeof(Rewired.Player), nameof(Rewired.Player.GetButton), new[] { typeof(int) })]
static class RewiredGetButtonPatch
{
    static bool Prefix(int actionId, ref bool __result)
        => !InputBridge.TryGetButton(actionId, InputBridge.ButtonQuery.Held, out __result);
}

[HarmonyPatch(typeof(Rewired.Player), nameof(Rewired.Player.GetButtonDown), new[] { typeof(int) })]
static class RewiredGetButtonDownPatch
{
    static bool Prefix(int actionId, ref bool __result)
        => !InputBridge.TryGetButton(actionId, InputBridge.ButtonQuery.Pressed, out __result);
}

[HarmonyPatch(typeof(Rewired.Player), nameof(Rewired.Player.GetButtonUp), new[] { typeof(int) })]
static class RewiredGetButtonUpPatch
{
    static bool Prefix(int actionId, ref bool __result)
        => !InputBridge.TryGetButton(actionId, InputBridge.ButtonQuery.Released, out __result);
}

[HarmonyPatch(typeof(Rewired.Player), nameof(Rewired.Player.GetAxis), new[] { typeof(int) })]
static class RewiredGetAxisPatch
{
    static bool Prefix(int actionId, ref float __result)
        => !InputBridge.TryGetAxis(actionId, out __result);
}

// These two query Rewired controllers directly instead of actions, so they need their own patches.
[HarmonyPatch(typeof(CupheadInput.AnyPlayerInput), nameof(CupheadInput.AnyPlayerInput.GetAnyButtonDown))]
static class GetAnyButtonDownPatch
{
    static bool Prefix(ref bool __result)
        => !InputBridge.TryGetAnyButton(InputBridge.ButtonQuery.Pressed, out __result);
}

[HarmonyPatch(typeof(CupheadInput.AnyPlayerInput), nameof(CupheadInput.AnyPlayerInput.GetAnyButtonHeld))]
static class GetAnyButtonHeldPatch
{
    static bool Prefix(ref bool __result)
        => !InputBridge.TryGetAnyButton(InputBridge.ButtonQuery.Held, out __result);
}

// Level win/lose calls PlayerData.SaveCurrentFile(), which writes the real save slot (and Steam Cloud).
// While an agent is attached, thousands of training deaths must not touch the player's save,
// and several game instances must not write it concurrently.
[HarmonyPatch(typeof(PlayerData), "Save", new[] { typeof(int) })]
static class PlayerDataSavePatch
{
    static bool Prefix() => !InputBridge.Active;
}
