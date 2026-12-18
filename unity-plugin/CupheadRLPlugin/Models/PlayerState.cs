namespace CupheadRLPlugin.Models.PlayerState
{
    public class PlayerState
    {
        public int HP { get; set; }
        public int HPMax { get; set; }
        public bool Dead { get; set; }
        public float PosX { get; set; }
        public float PosY { get; set; }
        public bool Hit { get; set; }
        public bool Dashing { get; set; }
        public int DashDirection { get; set; }
        public bool Grounded { get; set; }
        public bool Ducking { get; set; }
        public bool Locked { get; set; }
        public bool Parrying { get; set; }
        public int LookDirectionX { get; set; }
        public int LookDirectionY { get; set; }
        public int MoveDirectionX { get; set; }
        public int MoveDirectionY { get; set; }
        public float SuperMeter { get; set; }
        public float SuperMeterMax { get; set; }
    }
}
