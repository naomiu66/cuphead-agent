namespace CupheadRLPlugin.Models.LevelState
{
    public class LevelState
    {
        public bool Started { get; set; }
        public bool Ending { get; set; }
        public bool Won { get; set; }
        public float BossHP { get; set; }
        public float BossHPMax { get; set; }

        public void Clear()
        {
            Started = Ending = Won = false;
            BossHP = BossHPMax = 0f;
        }
    }
}
