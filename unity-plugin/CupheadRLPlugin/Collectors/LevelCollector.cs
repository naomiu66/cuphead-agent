using CupheadRLPlugin.Models.LevelState;

namespace CupheadRLPlugin.Collectors.LevelCollector
{
    public class LevelCollector
    {
        public bool Ready => Level.Current != null;

        // True once the intro ("Ready? Wallop!") is over and the player can act.
        public bool Started => Level.Current != null && Level.Current.Started;

        public void Collect(LevelState state)
        {
            var level = Level.Current;
            if (level == null)
            {
                state.Clear();
                return;
            }

            state.Started = level.Started;
            state.Ending = level.Ending;
            state.Won = Level.Won;

            var timeline = level.timeline;
            if (timeline != null)
            {
                state.BossHPMax = timeline.health;
                state.BossHP = timeline.health - timeline.damage;
            }
            else
            {
                state.BossHPMax = state.BossHP = 0f;
            }
        }
    }
}
