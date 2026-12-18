using UnityEngine;

namespace CupheadRLPlugin.Input.InputBridge
{
    // Virtual controller fed by the RL client. When Active, it replaces the real keyboard/gamepad:
    // Patch.cs redirects Rewired.Player button/axis queries here.
    public static class InputBridge
    {
        // Bits of the "buttons" field in the wire command.
        public const ushort Jump = 1, Shoot = 2, Dash = 4, Lock = 8, Ex = 16, Switch = 32;
        private const ushort AllButtons = Jump | Shoot | Dash | Lock | Ex | Switch;
        private const int ButtonCount = 6;

        public static bool Active;

        private static int _h, _v;
        private static ushort _held, _pressedEdge, _releasedEdge;
        private static readonly int[] PressedFrames = { -1, -1, -1, -1, -1, -1 };
        private static readonly int[] ReleasedFrames = { -1, -1, -1, -1, -1, -1 };

        private static bool _hasPending;
        private static int _pendingH, _pendingV;
        private static ushort _pendingButtons;
        private static int _pendingFrame;

        public enum ButtonQuery { Held, Pressed, Released }

        // Rewired action id (== (int)CupheadButton) -> wire bit.
        private static ushort MaskForAction(int actionId)
        {
            switch ((CupheadButton)actionId)
            {
                case CupheadButton.Jump: return Jump;
                case CupheadButton.Shoot: return Shoot;
                case CupheadButton.Dash: return Dash;
                case CupheadButton.Lock: return Lock;
                case CupheadButton.Super: return Ex;
                case CupheadButton.SwitchWeapon: return Switch;
                default: return 0;
            }
        }

        // Queue a new controller state. It becomes visible from the next frame on: the frame in which the
        // command arrives runs with timeScale 0, and game scripts may already have run in it.
        public static void Queue(sbyte h, sbyte v, ushort buttons)
        {
            _pendingH = Mathf.Clamp(h, -1, 1);
            _pendingV = Mathf.Clamp(v, -1, 1);
            _pendingButtons = (ushort)(buttons & AllButtons);
            _pendingFrame = Time.frameCount;
            _hasPending = true;
        }

        private static void Commit()
        {
            if (!_hasPending || Time.frameCount <= _pendingFrame) return;
            _hasPending = false;

            var prev = _held;
            _h = _pendingH;
            _v = _pendingV;
            _held = _pendingButtons;
            _pressedEdge = (ushort)(_held & ~prev);
            _releasedEdge = (ushort)(~_held & prev);
            ResetFrames(PressedFrames);
            ResetFrames(ReleasedFrames);
        }

        // Called once per frame by the plugin so a command is committed even if nothing queries input.
        public static void Tick()
        {
            if (Active) Commit();
        }

        public static bool TryGetButton(int actionId, ButtonQuery query, out bool value)
        {
            value = false;
            if (!Active) return false;
            Commit();

            // Every other action (pause, menus, ...) reads as "not pressed" while the agent is in control.
            var mask = MaskForAction(actionId);
            if (mask == 0) return true;

            switch (query)
            {
                case ButtonQuery.Held: value = (_held & mask) != 0; break;
                case ButtonQuery.Pressed: value = ReadEdge(_pressedEdge, mask, PressedFrames); break;
                case ButtonQuery.Released: value = ReadEdge(_releasedEdge, mask, ReleasedFrames); break;
            }
            return true;
        }

        public static bool TryGetAnyButton(ButtonQuery query, out bool value)
        {
            value = false;
            if (!Active) return false;
            Commit();

            switch (query)
            {
                case ButtonQuery.Held: value = _held != 0; break;
                case ButtonQuery.Pressed: value = ReadAnyEdge(_pressedEdge, PressedFrames); break;
                case ButtonQuery.Released: value = ReadAnyEdge(_releasedEdge, ReleasedFrames); break;
            }
            return true;
        }

        public static bool TryGetAxis(int actionId, out float value)
        {
            value = 0f;
            if (!Active) return false;
            Commit();

            if (actionId == (int)CupheadButton.MoveHorizontal) value = _h;
            else if (actionId == (int)CupheadButton.MoveVertical) value = _v;
            return true;
        }

        public static void ReleaseAll()
        {
            _h = _v = 0;
            _held = _pressedEdge = _releasedEdge = 0;
            _hasPending = false;
            ResetFrames(PressedFrames);
            ResetFrames(ReleasedFrames);
        }

        // A "down"/"up" edge is reported during exactly one frame: the first frame anything asks for it.
        // Several scripts (and both Rewired players) may query it within that frame and all see true.
        private static bool ReadEdge(ushort edges, ushort mask, int[] observedFrames)
        {
            if ((edges & mask) == 0) return false;
            int bit = BitIndex(mask);
            int frame = Time.frameCount;
            if (observedFrames[bit] < 0) observedFrames[bit] = frame;
            return observedFrames[bit] == frame;
        }

        private static bool ReadAnyEdge(ushort edges, int[] observedFrames)
        {
            bool any = false;
            int frame = Time.frameCount;
            for (int bit = 0; bit < ButtonCount; bit++)
            {
                if ((edges & (1 << bit)) == 0) continue;
                if (observedFrames[bit] < 0) observedFrames[bit] = frame;
                any |= observedFrames[bit] == frame;
            }
            return any;
        }

        private static int BitIndex(ushort mask)
        {
            int bit = 0;
            while (mask > 1) { mask >>= 1; bit++; }
            return bit;
        }

        private static void ResetFrames(int[] frames)
        {
            for (int i = 0; i < frames.Length; i++) frames[i] = -1;
        }
    }
}
