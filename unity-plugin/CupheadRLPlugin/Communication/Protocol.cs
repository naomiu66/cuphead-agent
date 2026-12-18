using System.IO;
using CupheadRLPlugin.Models.GameState;

namespace CupheadRLPlugin.Communication.Protocol
{
    // Wire protocol between the plugin (server) and the Python client.
    // Everything is little-endian. Keep in sync with python-agent/src/env/protocol.py.
    //
    // Server -> client, once on connect (HELLO, 12 bytes):
    //   char[4] magic "CHRL" | u16 version | u16 image width | u16 image height | u16 channels (3 RGB, 1 gray)
    //
    // Client -> server (COMMAND, 6 bytes):
    //   u8 type (0 = step, 1 = reset) | u8 frames | i8 h | i8 v | u16 buttons
    //
    // Server -> client, one per command (OBSERVATION):
    //   u32 payload length | payload
    //   payload = state header (see WriteState)
    //           + u16 entity count + count * ENTITY (see WriteEntities), sorted nearest-first
    //           + width*height*channels bytes (RGB or luminance), rows top-to-bottom
    public struct ActionCommand
    {
        public const int Size = 6;
        public const byte Step = 0, Reset = 1;
        public byte Type;
        public byte Frames;
        public sbyte H;
        public sbyte V;
        public ushort Buttons;

        public static ActionCommand Parse(byte[] buf)
        {
            return new ActionCommand
            {
                Type = buf[0],
                Frames = buf[1],
                H = (sbyte)buf[2],
                V = (sbyte)buf[3],
                Buttons = (ushort)(buf[4] | (buf[5] << 8))
            };
        }
    }

    public static class Protocol
    {
        public const ushort Version = 3;
        public static readonly byte[] Magic = { (byte)'C', (byte)'H', (byte)'R', (byte)'L' };

        public static byte[] Hello(int width, int height, int channels)
        {
            using (var ms = new MemoryStream())
            {
                var w = new BinaryWriter(ms);
                w.Write(Magic);
                w.Write(Version);
                w.Write((ushort)width);
                w.Write((ushort)height);
                w.Write((ushort)channels);
                w.Flush();
                return ms.ToArray();
            }
        }

        public static byte[] Observation(GameState state)
        {
            using (var ms = new MemoryStream(state.imageState.Pixels.Length + 128))
            {
                var w = new BinaryWriter(ms);
                w.Write(0u); // length placeholder
                WriteState(w, state);
                WriteEntities(w, state);
                w.Write(state.imageState.Pixels);
                w.Flush();

                var data = ms.ToArray();
                var payloadLength = (uint)(data.Length - 4);
                data[0] = (byte)payloadLength;
                data[1] = (byte)(payloadLength >> 8);
                data[2] = (byte)(payloadLength >> 16);
                data[3] = (byte)(payloadLength >> 24);
                return data;
            }
        }

        // ENTITY, Python struct format: "<B??xffffff" (28 bytes)
        private static void WriteEntities(BinaryWriter w, GameState s)
        {
            var items = s.entitiesState.Items;
            int count = System.Math.Min(items.Count, ushort.MaxValue);
            w.Write((ushort)count);
            for (int i = 0; i < count; i++)
            {
                var e = items[i];
                w.Write(e.Kind);        // B  0 enemy body, 1 enemy projectile/hazard
                w.Write(e.Parryable);   // ?
                w.Write(e.Harmful);     // ?  collider enabled
                w.Write((byte)0);       // x  padding
                w.Write(e.CenterX);     // f  world units
                w.Write(e.CenterY);     // f
                w.Write(e.HalfWidth);   // f
                w.Write(e.HalfHeight);  // f
                w.Write(e.VelocityX);   // f  world units / s
                w.Write(e.VelocityY);   // f
            }
        }

        // Python struct format: "<qiii????ff??????iiiiiffff" (74 bytes)
        private static void WriteState(BinaryWriter w, GameState s)
        {
            var p = s.playerState;
            var l = s.levelState;

            w.Write(s.Id);            // q  observation id (0 right after reset)
            w.Write(s.Frame);         // i  game frames simulated since reset

            w.Write(p.HP);            // i
            w.Write(p.HPMax);         // i
            w.Write(p.Dead);          // ?

            w.Write(l.Started);       // ?  "Ready? Wallop!" finished
            w.Write(l.Ending);        // ?  level is ending (win or lose)
            w.Write(l.Won);           // ?

            w.Write(p.PosX);          // f
            w.Write(p.PosY);          // f

            w.Write(p.Hit);           // ?
            w.Write(p.Dashing);       // ?
            w.Write(p.Grounded);      // ?
            w.Write(p.Ducking);       // ?
            w.Write(p.Locked);        // ?  aim-lock held
            w.Write(p.Parrying);      // ?

            w.Write(p.DashDirection); // i
            w.Write(p.LookDirectionX);// i
            w.Write(p.LookDirectionY);// i
            w.Write(p.MoveDirectionX);// i
            w.Write(p.MoveDirectionY);// i

            w.Write(p.SuperMeter);    // f
            w.Write(p.SuperMeterMax); // f

            w.Write(l.BossHP);        // f  remaining boss health (all phases)
            w.Write(l.BossHPMax);     // f
        }
    }
}
